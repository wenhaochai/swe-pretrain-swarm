"""Zero-stall per-rank streaming pipeline for `<data>/extra/` backed by `groupb_data_engine.py`.

Design invariants (`README.md §1.2` + `N7` collective-safe):
- Runtime target profiling + parallel DDP discovery of all matching subsets across all 3 families
  (`native_oh`, `bash_json_twin`, `oh_norm_twin`) with ZERO hardcoded subset names or repo lists.
- Per-rank independent streaming + `groupb_data_engine.normalize_extra_session` + `CopyTikTok`
  + `ToolArgsTokenTagger(demote_empty_args=True, empty_arg_cat=20)` daemon threads
  (zero cross-rank IPC/collectives, zero `fork()`-after-CUDA hazards, zero `/tmp` disk bloat).
- Exact single-`\n` system-prompt alignment (`100%` `SystemBodyMacro` hits), full `output` AND
  truncated `output_head`/`output_tail` JSON `<tool_response>` unwrapping using the target corpus's
  runtime truncation marker, `OBSERVATION:\n` + terminal submit-sentinel stripping, and empty-`{}`
  argument masking (`cat = 20`, `w = 0.0` in 21-cat LUTs, collision-free with `ExtraRoleGate` `10..19`).
- `RNPM` Repo-Novelty Priority (`100%` of `R0` unseen + `100%` of `R1` rescued `res0`-only repos,
  `r2_prob` thinning on `R2` `already_res1` repos, `0%` strict holdout isolation via `canon_repo`).
- Non-blocking `try_sample_bin(...)` preserving `StageLoader`'s exact bin contract across `8K -> 16K -> 32K`.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gzip
import io
import json
import os
import queue
import re
import shutil
import subprocess
import threading

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

import data_utils as DU
import groupb_data_engine as GDE


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_RE_REPO_B = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_REPO_KEY_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')


def _canon_repo_str(raw: str) -> str:
    return GDE.canon_repo(raw)


def _to_canon_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        if not x:
            continue
        s = x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)
        cs = _canon_repo_str(s)
        if cs:
            out.append(cs)
    return frozenset(out)


def _parse_res_bytes(tok: bytes) -> int:
    if tok in (b"1", b"true"):
        return 1
    if tok in (b"0", b"false"):
        return 0
    return -1


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def _open_gz_line_stream(path: str):
    """Open gzipped JSONL via `pyarrow.input_stream` (~180 MB/s C++ GIL-free), `zcat`, or `gzip`."""
    if _pa is not None:
        try:
            raw = _pa.input_stream(path, compression="gzip", buffer_size=512 * 1024)
            buf = io.BufferedReader(raw, buffer_size=512 * 1024)
            return raw, buf
        except Exception:
            pass
    zcat_bin = shutil.which("zcat")
    if zcat_bin:
        proc = subprocess.Popen(
            [zcat_bin, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        return proc, proc.stdout
    return None, gzip.open(path, "rb")


def _close_stream(proc, fh):
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    if proc is not None:
        if hasattr(proc, "terminate"):
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        elif hasattr(proc, "close"):
            try:
                proc.close()
            except Exception:
                pass


def _profile_from_sample_texts(txts_p: list) -> GDE.TargetProfile:
    """Fallback `TargetProfile` builder when `<primary_dir>/sessions.jsonl.gz` is absent (e.g. unit tests)."""
    sys_counts = Counter()
    tool_counts = Counter()
    bash_cands = Counter()
    edit_cands = Counter()
    fin_cands = Counter()
    fin_nonempty = 0
    fin_total = 0
    ws_ver_hits = 0
    think_hits = 0
    resp_json_hits = 0
    resp_total = 0
    trunc_counts = Counter()
    cmd_4g = Counter()
    for text in txts_p:
        if not text:
            continue
        s_idx = text.find(GDE.SYS_HDR)
        if s_idx >= 0:
            b_start = s_idx + len(GDE.SYS_HDR)
            b_end = text.find(GDE.EOT, b_start, b_start + 32768)
            if b_end > b_start:
                sys_counts[text[b_start:b_end]] += 1
        if "<think>" in text:
            think_hits += 1
        if re.search(r"/workspace/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__\d", text):
            ws_ver_hits += 1
        for mt in GDE._TRUNC_MARKER_RE.finditer(text):
            trunc_counts[mt.group(1)] += 1
        for m in GDE._TOOL_CALL_STR_RE.finditer(text):
            try:
                tc = json.loads(m.group(1))
            except Exception:
                continue
            tname = str(tc.get("name") or "")
            targs = tc.get("arguments")
            if not tname or not isinstance(targs, dict):
                continue
            tool_counts[tname] += 1
            if "path" in targs and any(k in targs for k in ("command", "old_str", "file_text", "view_range")):
                edit_cands[tname] += 1
            elif "command" in targs and isinstance(targs.get("command"), str):
                bash_cands[tname] += 1
                GDE._update_cmd_4grams(targs["command"], cmd_4g)
            elif "message" in targs or tname in ("finish", "submit"):
                fin_cands[tname] += 1
                fin_total += 1
                if len(targs) > 0:
                    fin_nonempty += 1
        for m in GDE._TOOL_RESP_STR_RE.finditer(text):
            body = m.group(1).lstrip()
            if body:
                resp_total += 1
                if body.startswith("{") and '"output"' in body[:240]:
                    resp_json_hits += 1
    n_seen = max(1, len(txts_p))
    bash_tool = bash_cands.most_common(1)[0][0] if bash_cands else "execute_bash"
    edit_tool = edit_cands.most_common(1)[0][0] if edit_cands else "str_replace_editor"
    finish_tool = fin_cands.most_common(1)[0][0] if fin_cands else "finish"
    trunc_marker = (
        trunc_counts.most_common(1)[0][0]
        if trunc_counts
        else "[... Observation truncated due to length ...]"
    )
    tot_4g = max(1, sum(cmd_4g.values()))
    return GDE.TargetProfile(
        sys_prompt=sys_counts.most_common(1)[0][0] if sys_counts else "",
        tool_names=set(tool_counts.keys()) or {bash_tool, edit_tool, finish_tool},
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        finish_has_args=(fin_nonempty >= max(1, int(0.5 * fin_total))),
        uses_workspace_ver=(ws_ver_hits >= max(1, n_seen // 4)),
        has_think=(think_hits >= max(1, n_seen // 2)),
        tool_resp_is_json=(resp_json_hits >= max(1, resp_total // 2)),
        truncation_marker=trunc_marker,
        cmd_4g_probs={k: v / tot_4g for k, v in cmd_4g.most_common(512)},
    )


def _profile_to_dict(prof: GDE.TargetProfile, require_res1: bool = True, modal_lang: str = "") -> dict:
    d = asdict(prof)
    d["tool_names"] = sorted(prof.tool_names)
    d["require_res1"] = bool(require_res1)
    d["modal_lang"] = str(modal_lang or "").strip().lower()
    return d


def _profile_from_dict(d: dict) -> GDE.TargetProfile:
    return GDE.TargetProfile(
        sys_prompt=str(d.get("sys_prompt") or ""),
        tool_names=set(d.get("tool_names") or ("execute_bash", "str_replace_editor", "finish")),
        bash_tool=str(d.get("bash_tool") or "execute_bash"),
        edit_tool=str(d.get("edit_tool") or "str_replace_editor"),
        finish_tool=str(d.get("finish_tool") or "finish"),
        finish_has_args=bool(d.get("finish_has_args", True)),
        uses_workspace_ver=bool(d.get("uses_workspace_ver", True)),
        has_think=bool(d.get("has_think", True)),
        tool_resp_is_json=bool(d.get("tool_resp_is_json", False)),
        truncation_marker=str(d.get("truncation_marker") or "[... Observation truncated due to length ...]"),
        cmd_4g_probs=dict(d.get("cmd_4g_probs") or {}),
    )


def _subset_info_from_dict(d: dict) -> GDE.SubsetInfo:
    return GDE.SubsetInfo(
        name=str(d["name"]),
        path=str(d["path"]),
        family=str(d["family"]),
        src_bash_tool=str(d.get("src_bash_tool") or ""),
        src_submit_tool=str(d.get("src_submit_tool") or ""),
        has_testbed=bool(d.get("has_testbed", False)),
        has_empty_finish_args=bool(d.get("has_empty_finish_args", False)),
        json_resp_rate=float(d.get("json_resp_rate", 0.0)),
        trunc_json_resp_rate=float(d.get("trunc_json_resp_rate", 0.0)),
        obs_prefix_rate=float(d.get("obs_prefix_rate", 0.0)),
        think_rate=float(d.get("think_rate", 1.0)),
        cmd_4g_kl=float(d.get("cmd_4g_kl", 0.0)),
        res1_rate=float(d.get("res1_rate", 1.0)),
        weight=float(d.get("weight", 1.0)),
        reason=str(d.get("reason") or ""),
    )


def _check_lang_sorted(path: str, max_lines: int = 32) -> bool:
    """Detect language-sorted shards at runtime so modal pacing reaches tail non-modal languages."""
    langs = []
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            ml = _RE_LANG_B.search(ln if len(ln) <= 1024 else (ln[:512] + ln[-512:]))
            if ml:
                lg = ml.group(1).decode("ascii", "ignore").strip().lower()
                if lg:
                    langs.append(lg)
    except Exception:
        pass
    finally:
        _close_stream(proc, fh)
    if len(langs) < 4:
        return False
    adj_same = sum(1 for a, b in zip(langs, langs[1:]) if a == b) / float(len(langs) - 1)
    return adj_same >= 0.65


def discover_extra_subsets(
    primary_dir: str,
    extra_dir: str,
    primary_lines: int = 64,
    subset_lines: int = 32,
    prim_sample_texts: list = None,
    prim_has_res1: bool = None,
    prim_modal_lang: str = "",
    rank: int = 0,
    world: int = 1,
    dist_mod=None,
    families: str = "all",
) -> dict:
    """Dataset-agnostic runtime statistical profiling & all-subset discovery via `groupb_data_engine` (`§1.2`)."""
    info = {
        "profile": {},
        "a_subsets": [],
        "b_subsets": [],
        "repo_cap_subsets": [],
        "lang_sorted": [],
        "subset_meta": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return info

    # 1. Profile target corpus strictly from `<primary_dir>` (rank-0 or fallback to `prim_sample_texts`, N7-safe)
    prof_dict = None
    if rank == 0:
        try:
            sess_p = os.path.join(primary_dir, "sessions.jsonl.gz") if primary_dir else ""
            if sess_p and os.path.isfile(sess_p):
                prof = GDE.profile_target_corpus(primary_dir, sample_docs=int(primary_lines))
            elif prim_sample_texts:
                prof = _profile_from_sample_texts(prim_sample_texts)
            else:
                prof = _profile_from_sample_texts([])
            req_res1 = True if prim_has_res1 is None else bool(prim_has_res1)
            prof_dict = _profile_to_dict(prof, require_res1=req_res1, modal_lang=prim_modal_lang)
        except Exception:
            prof_dict = _profile_to_dict(_profile_from_sample_texts([]), require_res1=True, modal_lang=prim_modal_lang)

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and world > 1:
        box = [prof_dict]
        dist_mod.broadcast_object_list(box, src=0)
        prof_dict = box[0]

    prof = _profile_from_dict(prof_dict)
    info["profile"] = prof_dict

    # 2. Collective-safe parallel discovery across all `<extra_dir>/*/sessions.jsonl.gz`
    kept = GDE.discover_extra_subsets_ddp(
        extra_dir,
        prof,
        rank=rank,
        world=world,
        dist_mod=dist_mod,
        families=families,
        probe_res1=max(8, int(subset_lines) // 2),
        max_scan=max(80, int(subset_lines) * 4),
        return_all=False,
    )
    if not kept:
        return info

    # 3. Partition into Tier A (`native_oh`) and Tier B (`bash_json_twin` + `oh_norm_twin`)
    a_list = []
    b_list = []
    repo_cap = []
    subset_meta = {}
    for s in kept:
        subset_meta[s.name] = asdict(s)
        if s.family == "native_oh":
            a_list.append(s.name)
            if s.res1_rate >= 0.95 and s.has_empty_finish_args:
                repo_cap.append(s.name)
        else:
            b_list.append(s.name)

    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]

    # Detect language-sorted shards so large modal-heavy shards pace to reach tail non-modal repos (N7-safe)
    ls_subs = []
    if rank == 0:
        try:
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(kept)))) as ex:
                ls_flags = list(ex.map(lambda s: (s.name, _check_lang_sorted(s.path, 32)), kept))
            ls_subs = [nm for nm, is_ls in ls_flags if is_ls]
        except Exception:
            ls_subs = []
    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and world > 1:
        box_ls = [ls_subs]
        dist_mod.broadcast_object_list(box_ls, src=0)
        ls_subs = box_ls[0]

    info["a_subsets"] = a_list
    info["b_subsets"] = b_list
    info["repo_cap_subsets"] = repo_cap
    info["lang_sorted"] = ls_subs
    info["subset_meta"] = subset_meta
    return info


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with exact single-BOS / single-EOS + sys macro."""
    prefix, rest = ctok._split_system(text)
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    tail = ctok._enc.encode_to_numpy(rest, allowed_special="all") if rest else np.empty(0, dtype=np.int64)
    start = 0 if has_bos else 1
    end = 0 if has_eos else 1
    mid = start + len(prefix)
    stop = mid + len(tail)
    ids = np.empty(stop + end, dtype=np.uint16)
    if start:
        ids[0] = ctok.bos_id
    if len(prefix):
        ids[start:mid] = prefix
    if len(tail):
        ids[mid:stop] = tail
    if end:
        ids[stop] = ctok.eos_id
    return ids


class _TierProducer:
    """Background daemon streaming one or more `sessions.jsonl.gz` subsets via `groupb_data_engine`."""

    def __init__(
        self,
        name: str,
        subset_infos: list,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        res0_prob: float = 0.0,
        unk_prob: float = 0.5,
        r2_prob: float = 1.0,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        max_queue: int = 192,
        min_tokens: int = 64,
        profile_dict: dict = None,
        repo_cap_subsets=None,
        lang_sorted_subsets=None,
        use_modal_pace: bool = True,
        antiloop_k: int = 0,
        prompt_cap: int = 0,
    ):
        self.name = name
        self.subset_infos = [s for s in subset_infos if os.path.isfile(s.path)]
        self.paths = [s.path for s in self.subset_infos]
        p_dict = dict(profile_dict) if isinstance(profile_dict, dict) else {}
        self.gde_prof = _profile_from_dict(p_dict)
        # Ensure `sys_prompt` matches `ctok.system_bodies` for 100% `SystemBodyMacro` hits
        if not self.gde_prof.sys_prompt:
            sb = getattr(ctok, "system_bodies", None)
            if isinstance(sb, dict) and sb:
                body0 = next(iter(sb.keys()))
                if isinstance(body0, str) and body0:
                    self.gde_prof.sys_prompt = body0[1:] if body0.startswith("\n") else body0
        self.require_res1 = bool(p_dict.get("require_res1", True))
        modal_s = str(p_dict.get("modal_lang") or "").strip().lower()
        self.modal_lang_s = modal_s
        self.modal_lang_b = modal_s.encode("utf-8") if modal_s else b""
        self.prim_tools = frozenset(self.gde_prof.tool_names)

        cap_set = set(repo_cap_subsets or ())
        ls_set = set(lang_sorted_subsets or ()) if use_modal_pace else set()
        self.repo_cap_flags = [s.name in cap_set for s in self.subset_infos]
        self.modal_pace_probs = []
        for s in self.subset_infos:
            if s.name in ls_set:
                fbytes = max(1, os.path.getsize(s.path))
                self.modal_pace_probs.append(min(1.0, max(0.12, 600_000_000.0 / float(fbytes))))
            else:
                self.modal_pace_probs.append(1.0)

        # Weighted round-robin schedule proportional to `SubsetInfo.weight` (higher alignment -> more draws)
        if self.subset_infos:
            ws = np.array([max(0.05, float(s.weight)) for s in self.subset_infos], dtype=np.float64)
            ws = ws / float(ws.sum())
            self.src_probs = ws
        else:
            self.src_probs = np.zeros(0, dtype=np.float64)

        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_canon_frozenset(hold_repos)
        self.train_res1_repos = _to_canon_frozenset(train_res1_repos)
        self.train_all_repos = _to_canon_frozenset(train_all_repos)
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 4
        self.antiloop_k = int(antiloop_k)
        self.prompt_cap = int(prompt_cap)
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.norm_docs = 0
        self.empty_arg_toks_masked = 0
        self.a_repo_cap_dropped = 0
        self.nonpy_kept = 0
        self.antiloop_trunc = 0
        self.prompt_cap_dropped = 0

    @property
    def active(self) -> bool:
        return len(self.subset_infos) > 0

    def start(self):
        if not self.subset_infos or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        """Non-blocking stop signal (safe to call from training main thread without blocking)."""
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "a" else 8821))
        n_src = len(self.subset_infos)
        streams = []
        line_counts = [0] * n_src
        a_repo_counts = [{} for _ in range(n_src)]
        prompt_counts = {}
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]
        # Build deterministic weighted schedule list (length ~ 4*n_src..16*n_src) for low-overhead weighted RR
        w_min = float(self.src_probs.min()) if n_src > 0 else 1.0
        sched = []
        for i in range(n_src):
            reps = max(1, min(6, int(round(float(self.src_probs[i]) / max(1e-6, w_min)))))
            sched.extend([i] * reps)
        rng.shuffle(sched)
        sched_len = max(1, len(sched))

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            s_ptr = self.rank % sched_len
            while not self._stop_evt.is_set():
                src_idx = sched[s_ptr]
                s_ptr = (s_ptr + 1) % sched_len
                proc, fh = streams[src_idx]
                raw = fh.readline() if fh is not None else b""
                if not raw:
                    _close_stream(proc, fh)
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    line_counts[src_idx] = 0
                    a_repo_counts[src_idx].clear()
                    streams[src_idx] = list(open_one(src_idx))
                    continue

                lc = line_counts[src_idx]
                line_counts[src_idx] = lc + 1
                if (lc % self.world) != rank_offsets[src_idx]:
                    continue

                sub_info = self.subset_infos[src_idx]
                use_repo_cap = self.repo_cap_flags[src_idx]

                # Zero-cost pre-json.loads byte-header filter (holdout isolation + resolved + lang + R0/R1/R2)
                head = raw[:640]
                m_res = _RE_RES_B.search(head)
                res_checked = False
                if m_res is not None:
                    res_val = _parse_res_bytes(m_res.group(1))
                    res_checked = True
                    if self.require_res1:
                        if res_val == 0:
                            if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                                continue
                        elif res_val < 0:
                            if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                                continue

                m_lang = _RE_LANG_B.search(head)
                is_nonmodal = (
                    (m_lang is not None)
                    and bool(self.modal_lang_b)
                    and (m_lang.group(1).lower() not in (b"", self.modal_lang_b))
                )
                mp_prob = self.modal_pace_probs[src_idx]
                if (not is_nonmodal) and (m_lang is not None) and mp_prob < 1.0 and rng.random() >= mp_prob:
                    continue

                m_repo = _RE_REPO_KEY_B.search(head) or _RE_REPO_B.search(head)
                repo_checked = False
                rk = ""
                tier_tag = 0
                if m_repo is not None:
                    rk = _canon_repo_str(m_repo.group(1).decode("utf-8", "ignore"))
                    repo_checked = True
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                if not res_checked and self.require_res1:
                    res_val = parse_resolved(obj.get("resolved", -1))
                    if res_val == 0:
                        if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                            continue
                    elif res_val < 0:
                        if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                            continue

                if m_lang is None:
                    lang_s = str(obj.get("language") or "").strip().lower()
                    is_nonmodal = bool(lang_s) and bool(self.modal_lang_s) and (lang_s != self.modal_lang_s)

                repo_s = str(obj.get("repo") or "")
                rk_s = str(obj.get("repo_key") or repo_s or "")
                if not repo_checked:
                    rk = _canon_repo_str(rk_s) if rk_s else ""
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue
                if self.prompt_cap > 0:
                    p_crc = GDE.extract_user_prompt_crc32(text)
                    if p_crc:
                        pc = prompt_counts.get(p_crc, 0)
                        if pc >= self.prompt_cap:
                            self.prompt_cap_dropped += 1
                            continue
                        if len(prompt_counts) > 500000:
                            prompt_counts.clear()
                        prompt_counts[p_crc] = pc + 1
                norm_text = GDE.normalize_extra_session(text, repo_s, rk_s, sub_info, self.gde_prof)
                was_norm = (norm_text != text)
                text = norm_text
                if self.antiloop_k > 1:
                    t_al = GDE.truncate_repetitive_tool_loop(text, max_repeats=self.antiloop_k)
                    if len(t_al) < len(text):
                        self.antiloop_trunc += 1
                        text = t_al
                        if len(text) < 32:
                            continue

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    if len(ids_u16) < self.min_tokens:
                        continue
                    cats_u8 = self.tagger.tag_session_slice(
                        ids_u16.astype(np.int64),
                        0,
                        len(ids_u16),
                        demote_empty_args=True,
                        empty_arg_cat=20,
                    )
                    n_emp_toks = int(np.sum(cats_u8 == 20))
                    # Demote non-target tool-call arguments to tc_shell (cat=5)
                    if self.prim_tools and "<tool_call>" in text:
                        for m_tc in _TC_NAME_RE.finditer(text):
                            t_nm = m_tc.group(1)
                            if t_nm not in self.prim_tools:
                                tc_end = text.find("</tool_call>", m_tc.end())
                                if tc_end > m_tc.start():
                                    k_tail = len(self.ctok._enc.encode_to_numpy(text[m_tc.start() :], allowed_special="all"))
                                    k_after = len(self.ctok._enc.encode_to_numpy(text[tc_end:], allowed_special="all"))
                                    lo_m = max(0, len(cats_u8) - k_tail - 4)
                                    hi_m = min(len(cats_u8), max(lo_m + 1, len(cats_u8) - k_after + 2))
                                    sl_c = cats_u8[lo_m:hi_m]
                                    m67 = (sl_c == 6) | (sl_c == 7)
                                    if m67.any():
                                        sl_c[m67] = 5
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        self.toks_produced += int(len(ids_u16))
                        self.empty_arg_toks_masked += n_emp_toks
                        if use_repo_cap and rk:
                            a_repo_counts[src_idx][rk] = a_repo_counts[src_idx].get(rk, 0) + 1
                        if was_norm:
                            self.norm_docs += 1
                        if is_nonmodal:
                            self.nonpy_kept += 1
                        if tier_tag == 0:
                            self.r0_kept += 1
                        elif tier_tag == 1:
                            self.r1_kept += 1
                        else:
                            self.r2_kept += 1
                        break
                    except queue.Full:
                        continue
        finally:
            for proc, fh in streams:
                _close_stream(proc, fh)


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(
        self,
        producer: _TierProducer,
        ctx_warmup: int,
        seed: int,
        pool_cap: int = 32,
        cat_offset: int = 0,
        argdense_k: int = 0,
        argdense_mode: str = "k",
        argdense_prop_eps: float = 0.15,
        argdense_prop_gamma: float = 1.0,
        orphan_ramp_frac: float = 0.0,
        orphan_ramp_lo: float = 0.25,
    ):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
        self.argdense_k = max(0, int(argdense_k))
        self.argdense_mode = str(argdense_mode or "k").strip().lower()
        self.argdense_prop_eps = max(1e-4, float(argdense_prop_eps))
        self.argdense_prop_gamma = float(argdense_prop_gamma)
        self.orphan_ramp_frac = float(orphan_ramp_frac)
        self.orphan_ramp_lo = float(orphan_ramp_lo)
        self._cur_T = -1
        self._full_segs = []
        self._short_segs = []

    def _reset_for_T(self, T: int):
        if self._cur_T != T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        if self.ctx_warmup < 0:
            warm = max(4, T // 256) if self.orphan_ramp_frac > 0.0 else (T // 8)
        else:
            warm = min(max(0, self.ctx_warmup), T - 1)
        stride = max(1, T - warm)
        pos = 0
        cov_end = 0
        if self.argdense_mode == "prop" or self.argdense_k > 0:
            wins = []
            while True:
                end = min(L, pos + T)
                if end == L and end - pos < T:
                    pos = max(0, L - T)
                    end = L
                sf = max(0, cov_end - pos)
                wins.append((pos, end, sf))
                cov_end = end
                if end >= L:
                    break
                pos += stride
            n_w = len(wins)
            best_w = wins[0]
            if n_w > 1:
                if self.argdense_mode == "prop":
                    arg_cs = np.empty(L + 1, dtype=np.int32)
                    arg_cs[0] = 0
                    np.cumsum((cats_u8 == 6) | (cats_u8 == 7), out=arg_cs[1:])
                    cnts = [int(arg_cs[hi] - arg_cs[lo + sf]) for (lo, hi, sf) in wins]
                    gam = self.argdense_prop_gamma
                    if gam == 1.0:
                        scores = [float(c) for c in cnts]
                    else:
                        scores = [float(c) ** gam for c in cnts]
                    tot_s = sum(scores)
                    mean_s = max(1.0, tot_s / float(n_w))
                    eps_w = self.argdense_prop_eps * mean_s
                    tot_w = tot_s + eps_w * float(n_w)
                    tgt = float(self.rng.random()) * tot_w
                    acc = 0.0
                    pick = n_w - 1
                    for wi in range(n_w):
                        acc += scores[wi] + eps_w
                        if acc >= tgt:
                            pick = wi
                            break
                    best_w = wins[pick]
                else:
                    best_cnt = -1
                    for _ in range(self.argdense_k):
                        w_i = int(self.rng.integers(0, n_w))
                        lo, hi, sf = wins[w_i]
                        sc = cats_u8[lo + sf : hi]
                        cnt = int(np.count_nonzero((sc == 6) | (sc == 7)))
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_w = (lo, hi, sf)
            lo, hi, sf = best_w
            if hi - lo == T:
                self._full_segs.append((ids_u16, cats_u8, lo, hi, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, lo, hi, sf))
            return
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride

    def _refill(self, T: int):
        self._reset_for_T(T)
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking assembly of one `T`-token bin matching `assemble_and_tag_bin_fast`, or `None`."""
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            idx = int(self.rng.integers(0, n_full))
            segs.append(self._full_segs.pop(idx))
        else:
            rem = T
            while rem > 0 and self._short_segs:
                best_i = -1
                n_s = len(self._short_segs)
                start_i = int(self.rng.integers(0, n_s))
                for k in range(min(n_s, 12)):
                    cand = (start_i + k) % n_s
                    _, _, lo, hi, _ = self._short_segs[cand]
                    if (hi - lo) <= rem:
                        best_i = cand
                        break
                if best_i < 0:
                    break
                seg = self._short_segs.pop(best_i)
                segs.append(seg)
                rem -= (seg[3] - seg[2])
            if not segs:
                if self._full_segs:
                    segs.append(self._full_segs.pop(int(self.rng.integers(0, len(self._full_segs)))))
                else:
                    return None

        co = self.cat_offset
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.full(T, co, dtype=np.uint8)
        cats_in = np.full(T, 1, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)
        elig_tgt = np.zeros(T, dtype=np.uint8)
        r_end = int(round(self.orphan_ramp_frac * T)) if self.orphan_ramp_frac > 0.0 else 0
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            ids[pos : pos + L] = doc_ids[lo:hi]
            cats_in[pos : pos + L] = doc_cats[lo:hi]
            if sf < L:
                DU._fill_elig_u8(elig_tgt, pos, sf, L, orphan_ramp_end=r_end, orphan_ramp_lo=self.orphan_ramp_lo)
                seg_c = doc_cats[lo + sf : hi]
                # Preserve `cat == 20` (masked empty `{}` arguments) without shifting out of 21-cat LUT!
                cats[pos + sf : pos + L] = np.where(seg_c < 10, seg_c + co, seg_c) if co else seg_c
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


class ExtraCurriculumManager:
    """Two-tier `<data>/extra/` curriculum controller (`Tier A: native_oh` + `Tier B: normalized twins`).

    Curriculum schedule by clock fraction `t_frac in [0, 1]`:
    - Plateau `[0, mid_start)`: `(p_a, p_b)`
    - Midtrain `[mid_start, cool_start)`: linear ramp to `(mid_end_a, 0.0)`
    - Cooldown `[cool_start, 1.0]`: `(cool_p_a, 0.0)` (default `(0.0, 0.0)` -> `100%` primary target!)
    """

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = -1,
        a_subsets: str = "auto",
        b_subsets: str = "auto",
        p_a_plateau: float = 0.30,
        p_b_plateau: float = 0.22,
        start_frac: float = 0.0,
        mid_start: float = 0.58,
        cool_start: float = 0.78,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.05,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        extra_role_gate: bool = True,
        disc_info: dict = None,
        use_modal_pace: bool = True,
        antiloop_k: int = 0,
        prompt_cap: int = 0,
        argdense_k: int = 0,
        argdense_mode: str = "k",
        argdense_prop_eps: float = 0.15,
        argdense_prop_gamma: float = 1.0,
        orphan_ramp_frac: float = 0.0,
        orphan_ramp_lo: float = 0.25,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.start_frac = float(start_frac)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.extra_role_gate = bool(extra_role_gate)
        self.t_frac = 0.0
        self.epoch_scale = 1.0
        d_info = disc_info if isinstance(disc_info, dict) else {}
        prof_dict = d_info.get("profile") or {}
        cap_subs = d_info.get("repo_cap_subsets") or []
        ls_subs = d_info.get("lang_sorted") or []
        sub_meta = d_info.get("subset_meta") or {}

        a_csv = ",".join(d_info.get("a_subsets") or []) if str(a_subsets).strip().lower() == "auto" else str(a_subsets)
        b_csv = ",".join(d_info.get("b_subsets") or []) if str(b_subsets).strip().lower() == "auto" else str(b_subsets)
        self.a_subsets_resolved = a_csv
        self.b_subsets_resolved = b_csv

        def resolve_infos(csv_str: str, default_family: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir):
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if not os.path.isfile(p):
                    continue
                if s in sub_meta:
                    out.append(_subset_info_from_dict(sub_meta[s]))
                else:
                    out.append(
                        GDE.SubsetInfo(
                            name=s, path=p, family=default_family,
                            src_bash_tool="", src_submit_tool="",
                            has_testbed=False, has_empty_finish_args=False,
                            json_resp_rate=0.0, trunc_json_resp_rate=0.0,
                            obs_prefix_rate=0.0, think_rate=1.0,
                            cmd_4g_kl=0.5, res1_rate=1.0, weight=1.0, reason="manual",
                        )
                    )
            return out

        a_infos = resolve_infos(a_csv, "native_oh")
        b_infos = resolve_infos(b_csv, "bash_json_twin")
        hold_c = _to_canon_frozenset(hold_repos)
        res1_c = _to_canon_frozenset(train_res1_repos)
        all_c = _to_canon_frozenset(train_all_repos)
        cat_off = 10 if self.extra_role_gate else 0

        q_cap = 64 if use_modal_pace else 12
        self.prod_a = _TierProducer(
            "a", a_infos, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_c, train_res1_repos=res1_c, train_all_repos=all_c,
            max_queue=q_cap, profile_dict=prof_dict, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            antiloop_k=antiloop_k, prompt_cap=prompt_cap,
        )
        self.prod_b = _TierProducer(
            "b", b_infos, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_c, train_res1_repos=res1_c, train_all_repos=all_c,
            max_queue=q_cap, profile_dict=prof_dict, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            antiloop_k=antiloop_k, prompt_cap=prompt_cap,
        )
        self.pack_a = _TierPacker(
            self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303, pool_cap=16, cat_offset=cat_off,
            argdense_k=argdense_k, argdense_mode=argdense_mode, argdense_prop_eps=argdense_prop_eps,
            argdense_prop_gamma=argdense_prop_gamma, orphan_ramp_frac=orphan_ramp_frac, orphan_ramp_lo=orphan_ramp_lo,
        )
        self.pack_b = _TierPacker(
            self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404, pool_cap=16, cat_offset=cat_off,
            argdense_k=argdense_k, argdense_mode=argdense_mode, argdense_prop_eps=argdense_prop_eps,
            argdense_prop_gamma=argdense_prop_gamma, orphan_ramp_frac=orphan_ramp_frac, orphan_ramp_lo=orphan_ramp_lo,
        )
        self._mix_rng = np.random.default_rng((seed, rank, 61613))
        self._b_stopped = False
        self._a_stopped = False

        self.bins_train = 0
        self.bins_a = 0
        self.bins_b = 0
        self.toks_train = 0
        self.toks_a = 0
        self.toks_b = 0

    @property
    def enabled(self) -> bool:
        return self.prod_a.active or self.prod_b.active

    def start(self):
        if self.prod_a.active and (self.p_a_plateau > 0.0 or self.cool_p_a > 0.0):
            self.prod_a.start()
        if self.prod_b.active and self.p_b_plateau > 0.0:
            self.prod_b.start()

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        if (not self._b_stopped) and self.t_frac >= self.cool_start:
            self._b_stopped = True
            self.prod_b.request_stop()
        if (not self._a_stopped) and self.cool_p_a <= 0.0 and self.t_frac >= self.cool_start:
            self._a_stopped = True
            self.prod_a.request_stop()

    def set_epoch_scale(self, scale: float):
        self.epoch_scale = max(0.0, min(1.0, float(scale)))

    def mix_probs(self, tf: float = None):
        t = self.t_frac if tf is None else float(tf)
        if t < self.start_frac:
            pa, pb = 0.0, 0.0
        elif t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pa = self.p_a_plateau * (1.0 - alpha) + max(self.cool_p_a, 0.20 * self.p_a_plateau) * alpha
            pb = self.p_b_plateau * (1.0 - alpha)
        else:
            pa, pb = self.cool_p_a, 0.0
        es = self.epoch_scale
        pa *= es
        pb *= es
        if not self.prod_a.active or self._a_stopped:
            pa = 0.0
        if not self.prod_b.active or self._b_stopped:
            pb = 0.0
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(tier_tag, (ids, cats, elig, cats_in, abs_blk))` or `('train', None)` to use primary data."""
        pa, pb = self.mix_probs()
        if pa <= 0.0 and pb <= 0.0:
            self.bins_train += 1
            self.toks_train += T
            return "train", None

        u = float(self._mix_rng.random())
        if u < pa:
            out = self.pack_a.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_a += 1
                self.toks_a += T
                return "a", out
        elif u < pa + pb:
            out = self.pack_b.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_b += 1
                self.toks_b += T
                return "b", out

        self.bins_train += 1
        self.toks_train += T
        return "train", None

    def stop(self):
        self._b_stopped = True
        self._a_stopped = True
        self.prod_a.stop()
        self.prod_b.stop()

    def stats(self) -> dict:
        tot_b = max(1, self.bins_train + self.bins_a + self.bins_b)
        return {
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / float(tot_b), 4),
            "share_a": round(self.bins_a / float(tot_b), 4),
            "share_b": round(self.bins_b / float(tot_b), 4),
            "toks_train_rank": int(self.toks_train),
            "toks_a_rank": int(self.toks_a),
            "toks_b_rank": int(self.toks_b),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_err": int(self.prod_a.errors),
            "prod_b_err": int(self.prod_b.errors),
            "hold_rej": int(self.prod_a.hold_rejected + self.prod_b.hold_rejected),
            "norm_docs": int(self.prod_a.norm_docs + self.prod_b.norm_docs),
            "empty_arg_toks_masked": int(self.prod_a.empty_arg_toks_masked + self.prod_b.empty_arg_toks_masked),
            "a_repo_cap_drop": int(self.prod_a.a_repo_cap_dropped + self.prod_b.a_repo_cap_dropped),
            "nonpy_kept": int(self.prod_a.nonpy_kept + self.prod_b.nonpy_kept),
            "antiloop_trunc": int(self.prod_a.antiloop_trunc + self.prod_b.antiloop_trunc),
            "prompt_cap_drop": int(self.prod_a.prompt_cap_dropped + self.prod_b.prompt_cap_dropped),
            "a_r0_r1_r2_drop": (
                int(self.prod_a.r0_kept),
                int(self.prod_a.r1_kept),
                int(self.prod_a.r2_kept),
                int(self.prod_a.r2_dropped),
            ),
            "b_r0_r1_r2_drop": (
                int(self.prod_b.r0_kept),
                int(self.prod_b.r1_kept),
                int(self.prod_b.r2_kept),
                int(self.prod_b.r2_dropped),
            ),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
            "epoch_scale": round(float(self.epoch_scale), 3),
        }
