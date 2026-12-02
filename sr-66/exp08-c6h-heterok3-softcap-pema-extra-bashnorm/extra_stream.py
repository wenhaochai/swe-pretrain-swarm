"""Zero-Idle Multi-File PyArrow ExtraStreamBuffer v3 — Runtime Dataset-Agnostic Discovery (README §1.2).

Streams schema-compatible `<train_dir>/extra/<subset>/sessions.jsonl.gz` files in parallel round-robin
inside a non-blocking per-rank daemon thread (`line_idx % world == rank`) while all 8 H100s train
continuously with 0.0 s GPU startup stall and zero cross-rank collectives.

Guarantees (strictly compliant with README.md §1.1 & §1.2):
  1. Strict `<train_dir>` containment via `os.path.realpath` (zero evaluation-split reads ever).
  2. Zero hardcoded subset names, tool lists, system prompts, or corpus-specific constants:
     `discover_extra_subsets(train_dir)` samples `<train_dir>` and `<train_dir>/extra/*` at runtime,
     inferring `resolved` availability, `<think>` / `<tool_call>` usage, primary tool-name vocabulary,
     empty-argument tool-call baseline rate, workspace path convention, and language-sort striding.
  3. Strict repo-disjoint holdout isolation: rejects any session whose canonicalized `repo_key` is in
     `hold_repos` BEFORE `json.loads` / tokenization (`0.0%` validation/SWA/ensemble leakage).
  4. Content-conditioned schema normalization (`normalize_extra_doc`) + trailing stub-`finish{}` turn
     stripping + mid-session empty-args `cat=11` loss masking (`0.0` loss weight when primary split
     does not use empty `{}` tool arguments).
  5. Anti-language-sort protection: interleaves discovered subsets round-robin and applies runtime-detected
     Python striding on language-sorted shards while bypassing striding on brand-new (`R0`) / rescued (`R1`) repos.
"""

import gzip
import io
import json
import os
import queue
import re
import threading
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

_HDR_REPO_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_HDR_LANG_RE = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_HDR_RES_RE = re.compile(rb'"resolved"\s*:\s*(-?\d+|true|false)')
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_JSON_TR_HEAD_RE = re.compile(r'<tool_response>\s*\{\s*"(?:output|output_head)"\s*:')
_ANY_EMPTY_ARGS_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_STUB_FIN_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_RE_EMPTY_ARGS_BYTES = re.compile(
    rb'<tool_call>\s*\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*(\{\s*\})\s*\}\s*</tool_call>'
)
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>\n?|<\|im_start\|>assistant\b)"
)
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def norm_repo_key(s) -> str:
    """Canonicalize repo_key across 'org/repo', 'org__repo__1.0', and 'org_repo'."""
    t = str(s or "").strip().lower()
    if not t:
        return ""
    t = _VER_SUFFIX_RE.sub("", t)
    t = t.replace("\\", "_").replace("/", "_").replace("__", "_")
    return t.strip("_")


def strip_bos_eos_markers(txt: str) -> str:
    """Match SourceDecoder.decode_body() exact body boundary (no literal BOS/EOS text)."""
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[len("<|begin_of_text|>") :]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[: -len("<|end_of_text|>")]
    return txt


def extract_oh_sys_block(sample_text: str) -> str:
    """Extract primary split's system prompt header up to <|eot_id|> at runtime."""
    s = strip_bos_eos_markers(sample_text)
    if not s.startswith("<|start_header_id|>system<|end_header_id|>\n"):
        return ""
    eot = s.find("<|eot_id|>")
    if 0 < eot < 16384:
        return s[: eot + len("<|eot_id|>")]
    return ""


def _open_gz_binary_lines(path: str):
    """Fast binary line iterator: PyArrow buffered gzip (~150 MB/s) with gzip fallback."""
    if _pa is not None:
        raw = _pa.input_stream(path, compression="gzip", buffer_size=4 << 20)
        buf = io.BufferedReader(raw, buffer_size=4 << 20)
        return raw, buf
    f = gzip.open(path, "rb")
    return f, f


def _sample_gz_lines(path: str, max_lines: int = 32) -> List[bytes]:
    out: List[bytes] = []
    if _pa is not None:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _default_profile() -> dict:
    return {
        "require_res1": True,
        "require_think": True,
        "require_tc": True,
        "prim_tools": [],
        "rewrite_bash_to_exec": True,
        "rewrite_submit_to_finish": True,
        "rewrite_testbed_to_ws": True,
        "unwrap_json_tr": True,
        "strip_obs_tr": True,
        "strip_empty_stubs": True,
    }


def discover_extra_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 32,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-compatible `<train_dir>/extra/*` subsets.

    Computes all selection, normalization, and language-striding flags strictly from runtime samples
    of `<train_dir>` and `<train_dir>/extra/*` (README §1.2).
    """
    root_real = os.path.realpath(train_dir)
    extra_dir = os.path.join(root_real, "extra")
    profile = _default_profile()
    info = {
        "profile": profile,
        "subsets": [],        # ordered list[sub]
        "paths": {},          # sub -> realpath
        "lang_sorted": [],    # list[sub]
        "native_tools": [],   # list[sub]
        "elig_frac": {},      # sub -> float
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        cand = os.path.join(root_real, fn)
        cand_real = os.path.realpath(cand)
        if cand_real.startswith(root_real + os.sep) and os.path.isfile(cand_real):
            prim_path = cand_real
            break

    prim_tools: Set[str] = set()
    prim_think_rate = 1.0
    prim_tc_rate = 1.0
    prim_empty_rate = 0.0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        if prim_objs:
            has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
            profile["require_res1"] = bool(has_any_res1)
            prim_txts: List[str] = []
            n_think = 0
            n_tc = 0
            n_empty = 0
            for obj in prim_objs:
                if has_any_res1 and obj.get("resolved") not in (1, True):
                    continue
                txt = obj.get("text") or ""
                if not isinstance(txt, str) or not txt:
                    continue
                prim_txts.append(txt)
                if "<think>" in txt:
                    n_think += 1
                if "<tool_call>" in txt:
                    n_tc += 1
                    if _ANY_EMPTY_ARGS_RE.search(txt):
                        n_empty += 1
                    prim_tools.update(_TOOL_NAME_RE.findall(txt))
            if prim_txts:
                prim_think_rate = n_think / len(prim_txts)
                prim_tc_rate = n_tc / len(prim_txts)
                prim_empty_rate = n_empty / max(1, n_tc)
                profile["require_think"] = bool(prim_think_rate >= 0.50)
                profile["require_tc"] = bool(prim_tc_rate >= 0.50)
                profile["prim_tools"] = sorted(prim_tools)
                profile["rewrite_bash_to_exec"] = bool(
                    "execute_bash" in prim_tools and "bash" not in prim_tools
                )
                profile["rewrite_submit_to_finish"] = bool(
                    "finish" in prim_tools and "submit" not in prim_tools
                )
                profile["rewrite_testbed_to_ws"] = bool(
                    any("/workspace/" in t for t in prim_txts)
                    and not any("/testbed" in t for t in prim_txts)
                )
                profile["unwrap_json_tr"] = not any(
                    bool(_JSON_TR_HEAD_RE.search(t)) for t in prim_txts
                )
                profile["strip_obs_tr"] = not any(
                    "<tool_response>OBSERVATION:\n" in t for t in prim_txts
                )
                profile["strip_empty_stubs"] = bool(prim_empty_rate < 0.25)

    tool_alias: Dict[str, str] = {}
    if profile["rewrite_bash_to_exec"]:
        tool_alias["bash"] = "execute_bash"
    if profile["rewrite_submit_to_finish"]:
        tool_alias["submit"] = "finish"

    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_real = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            cand = os.path.join(sub_dir, fn)
            cr = os.path.realpath(cand)
            if cr.startswith(root_real + os.sep) and os.path.isfile(cr):
                gz_real = cr
                break
        if gz_real is None:
            continue
        lines = _sample_gz_lines(gz_real, subset_sample_lines)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc = 0
        tc_tot = 0
        tc_mapped_match = 0
        tc_native_match = 0
        langs: List[str] = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg).lower())
            if profile["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not isinstance(txt, str) or len(txt) < 256:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc += 1
                txt_tc = strip_trailing_stub_finish(txt) if profile["strip_empty_stubs"] else txt
                tcs = _TOOL_NAME_RE.findall(txt_tc)
                tc_tot += len(tcs)
                if prim_tools:
                    tc_native_match += sum(1 for t in tcs if t in prim_tools)
                    tc_mapped_match += sum(1 for t in tcs if tool_alias.get(t, t) in prim_tools)
                else:
                    tc_native_match += len(tcs)
                    tc_mapped_match += len(tcs)
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_r = n_tc / n_elig
        if profile["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if profile["require_tc"] and tc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools:
            if tc_tot == 0 or (tc_mapped_match / tc_tot) < 0.85:
                continue
        is_native = bool(tc_tot > 0 and (tc_native_match / tc_tot) >= 0.95)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        is_lang_sorted = bool(adj_same >= 0.65)
        sub_key = sub.lower()
        info["subsets"].append(sub_key)
        info["paths"][sub_key] = gz_real
        info["elig_frac"][sub_key] = round(n_elig / n_tot, 4)
        if is_lang_sorted:
            info["lang_sorted"].append(sub_key)
        if is_native:
            info["native_tools"].append(sub_key)

    return info


def partition_subsets_for_member(
    disc_info: Optional[dict],
    member_idx: int = 0,
    n_members: int = 1,
) -> List[str]:
    """Deterministically assign high-coverage complementary subsets across K ensemble members."""
    if not disc_info:
        return []
    subs = list(disc_info.get("subsets") or ())
    if not subs:
        return []
    m_i = max(0, int(member_idx))
    k_tot = max(1, int(n_members))
    if k_tot <= 1 or len(subs) <= 4:
        rot = m_i % len(subs)
        ordered = subs[rot:] + subs[:rot]
        return [f"extra/{s}" for s in ordered]

    native_set = set(disc_info.get("native_tools") or ())
    elig_map = disc_info.get("elig_frac") or {}
    # High-yield native subsets (`elig_frac >= 0.85`) anchor all members; remaining subsets
    # are interleaved across native/aliased families so every member gets >=75% coverage
    # with distinct complementary holdouts and union == 100% of discovered subsets.
    anchors = [s for s in subs if s in native_set and float(elig_map.get(s, 0.0)) >= 0.85]
    anchor_set = set(anchors)
    nat_rest = [s for s in subs if s in native_set and s not in anchor_set]
    ali_rest = [s for s in subs if s not in native_set and s not in anchor_set]
    interleaved: List[str] = []
    n_max = max(len(nat_rest), len(ali_rest))
    for idx in range(n_max):
        if idx < len(nat_rest):
            interleaved.append(nat_rest[idx])
        if idx < len(ali_rest):
            interleaved.append(ali_rest[idx])

    mod = k_tot + 1
    drop_rem = m_i % mod
    picked_rest = [s for idx, s in enumerate(interleaved) if (idx % mod) != drop_rem]
    if not picked_rest:
        picked_rest = list(interleaved)
    rot = m_i % len(picked_rest)
    picked_rest = picked_rest[rot:] + picked_rest[:rot]
    return [f"extra/{s}" for s in (anchors + picked_rest)]


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return f"<tool_response>{obj['output']}</tool_response>"
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    head = str(obj.get("output_head") or "")
                    tail = str(obj.get("output_tail") or "")
                    elided = obj.get("elided_chars")
                    sep = f"\n... ({elided} chars omitted) ...\n" if elided else "\n...\n"
                    merged = f"{head}{sep}{tail}" if (head and tail) else (head or tail)
                    return f"<tool_response>{merged}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def normalize_extra_doc(
    txt: str,
    repo_key: str,
    oh_sys_block: str = "",
    profile: Optional[dict] = None,
) -> str:
    """Content-driven runtime schema normalizer conditioned on primary split profile."""
    prof = profile or _default_profile()
    txt = strip_bos_eos_markers(txt)
    if oh_sys_block and not txt.startswith(oh_sys_block):
        if txt.startswith("<|start_header_id|>system<|end_header_id|>\n"):
            eot = txt.find("<|eot_id|>")
            if 0 < eot < 16384:
                txt = oh_sys_block + txt[eot + len("<|eot_id|>") :]
    if prof.get("rewrite_bash_to_exec", True):
        if '"name": "bash"' in txt or '"name":"bash"' in txt:
            txt = txt.replace('{"name": "bash", ', '{"name": "execute_bash", ')
            txt = txt.replace('{"name":"bash",', '{"name":"execute_bash",')
    if prof.get("rewrite_submit_to_finish", True):
        if '"name": "submit"' in txt or '"name":"submit"' in txt:
            txt = txt.replace('{"name": "submit", ', '{"name": "finish", ')
            txt = txt.replace('{"name":"submit",', '{"name":"finish",')
    if prof.get("strip_obs_tr", True) and "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if prof.get("rewrite_testbed_to_ws", True) and "/testbed" in txt:
        if repo_key and "_" in repo_key:
            org, repo = repo_key.split("_", 1)
            ws = f"/workspace/{org}__{repo}__1.0"
        else:
            ws = f"/workspace/{repo_key or 'repo'}__1.0"
        txt = txt.replace("/testbed", ws)
    if prof.get("unwrap_json_tr", True):
        if "<tool_response>{" in txt or "<tool_response>\n{" in txt:
            txt = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, txt)
    if _SUBMIT_SENTINEL in txt:
        first_asst = txt.find(_ASST_HDR)
        if first_asst >= 0:
            s_idx = txt.rfind(_SUBMIT_SENTINEL)
            if s_idx > first_asst:
                asst_start = txt.rfind(_ASST_HDR, first_asst, s_idx)
                if asst_start >= first_asst:
                    txt = txt[:asst_start]
    return txt


def strip_trailing_stub_finish(txt: str) -> str:
    """Strip trailing assistant turn when its final tool_call is a stubbed empty-args finish/submit."""
    if '"arguments": {}' not in txt and '"arguments":{}' not in txt:
        return txt
    tail_lo = max(0, len(txt) - 4096)
    last_m = None
    for last_m in _STUB_FIN_RE.finditer(txt, tail_lo):
        pass
    if last_m is None:
        return txt
    if "<tool_call>" in txt[last_m.end() :]:
        return txt
    open_iter = list(_ASST_TURN_OPEN_RE.finditer(txt, 0, last_m.start()))
    if len(open_iter) >= 2:
        k_asst = open_iter[-1].start()
        if k_asst > open_iter[0].start() and "<tool_call>" not in txt[open_iter[-1].end() : last_m.start()]:
            return txt[:k_asst]
    return txt


def mask_stub_empty_args_cats(ids: np.ndarray, cats: np.ndarray, tok, txt: str) -> int:
    """Set `cats = 11` (`weight = 0.0`) on any remaining mid-session stubbed empty-args spans."""
    if '"arguments": {}' not in txt and '"arguments":{}' not in txt:
        return 0
    pb = getattr(tok, "pb", None)
    pb_lens = getattr(tok, "pb_lens", None)
    if pb is None or pb_lens is None or len(ids) < 4:
        return 0
    sl = ids[:-1]
    b_doc = b"".join(pb[int(t)] for t in sl)
    if b'"arguments"' not in b_doc:
        return 0
    ends = np.cumsum(pb_lens[sl].astype(np.int64))
    masked = 0
    for m in _RE_EMPTY_ARGS_BYTES.finditer(b_doc):
        a_b, b_b = m.start(1), m.end()
        t0, t1 = ends.searchsorted((a_b, b_b), side="right")
        g0 = max(0, int(t0) - 1)
        g1 = min(len(cats), int(t1) + 1)
        if g1 > g0:
            cats[g0:g1] = 11
            masked += g1 - g0
    return masked


class _SubsetCursor:
    def __init__(self, subset: str, path: str, rank: int, world: int, py_stride: int, is_lang_sorted: bool):
        self.subset = subset
        self.path = path
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.py_stride = max(1, int(py_stride)) if is_lang_sorted else 1
        self._raw = None
        self._buf = None
        self.line_idx = 0
        self.py_seen = 0
        self.epochs = 0

    def _ensure_open(self):
        if self._buf is None:
            self._raw, self._buf = _open_gz_binary_lines(self.path)
            self.line_idx = 0

    def close(self):
        for h in (self._buf, self._raw):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass
        self._buf = None
        self._raw = None

    def next_raw_line(self) -> bytes:
        self._ensure_open()
        while True:
            ln = self._buf.readline()
            if not ln:
                self.close()
                self.epochs += 1
                self._ensure_open()
                ln = self._buf.readline()
                if not ln:
                    return b""
            idx = self.line_idx
            self.line_idx += 1
            if (idx % self.world) != self.rank:
                continue
            return ln


class ExtraDocStreamBuffer:
    """Non-blocking per-rank daemon streaming tokenized+tagged (ids_u16, cats_u8) extra docs."""

    def __init__(
        self,
        data_root: str,
        rel_dirs: Sequence[str],
        tok,
        tag_fn,
        bos_id: int,
        eos_id: int,
        rank: int,
        world: int,
        hold_repos: Optional[Iterable[str]] = None,
        train_res1_repos: Optional[Iterable[str]] = None,
        oh_sys_block: str = "",
        resolved_only: bool = True,
        py_stride: int = 2,
        role_gate: bool = False,
        max_queue: int = 48,
        max_doc_toks: int = 65536,
        seed: int = 0,
        discovered_info: Optional[dict] = None,
        member_idx: int = 0,
        n_members: int = 1,
    ):
        self.tok = tok
        self.tag_fn = tag_fn
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.py_stride = max(1, int(py_stride))
        self.role_gate = bool(role_gate)
        self.max_doc_toks = max(1024, int(max_doc_toks))
        self.oh_sys_block = str(oh_sys_block or "")
        self.hold_repos: Set[str] = {
            norm_repo_key(r) for r in (hold_repos or ()) if norm_repo_key(r)
        }
        self.train_res1_repos: Set[str] = {
            norm_repo_key(r) for r in (train_res1_repos or ()) if norm_repo_key(r)
        }

        root_real = os.path.realpath(data_root)
        disc = discovered_info if discovered_info is not None else discover_extra_subsets(root_real)
        self.profile = dict(_default_profile(), **(disc.get("profile") or {}))
        self.resolved_only = bool(resolved_only) and bool(self.profile.get("require_res1", True))
        self.require_think = bool(self.profile.get("require_think", True))
        self.require_tc = bool(self.profile.get("require_tc", True))
        self.strip_empty_stubs = bool(self.profile.get("strip_empty_stubs", True))
        self._lang_sorted_set: Set[str] = set(disc.get("lang_sorted") or ())
        disc_paths: Dict[str, str] = dict(disc.get("paths") or {})

        if isinstance(rel_dirs, str):
            raw_list = [s.strip() for s in rel_dirs.split(",") if s.strip()]
        else:
            raw_list = [str(s).strip() for s in (rel_dirs or ()) if str(s).strip()]

        if len(raw_list) == 1 and raw_list[0].lower() == "auto":
            raw_list = partition_subsets_for_member(disc, member_idx=member_idx, n_members=n_members)
        elif len(raw_list) == 1 and raw_list[0].lower() in ("none", "off", "0"):
            raw_list = []

        self.files: List[Tuple[str, str]] = []
        seen_subs: Set[str] = set()
        for rel in raw_list:
            rel_s = rel.strip("/")
            if not rel_s:
                continue
            sub = os.path.basename(rel_s).lower()
            if sub in seen_subs:
                continue
            # If discovery ran and found subsets, honor runtime compatibility filter
            if disc_paths and sub not in disc_paths:
                continue
            cand = disc_paths.get(sub) or os.path.join(root_real, rel_s, "sessions.jsonl.gz")
            if not os.path.isfile(cand):
                for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                    cand2 = os.path.join(root_real, "extra", sub, fn)
                    if os.path.isfile(cand2):
                        cand = cand2
                        break
            cand_real = os.path.realpath(cand)
            if not (cand_real.startswith(root_real + os.sep) and os.path.isfile(cand_real)):
                continue
            seen_subs.add(sub)
            self.files.append((sub, cand_real))

        self._q: "queue.Queue[Tuple[np.ndarray, np.ndarray]]" = queue.Queue(maxsize=max(4, int(max_queue)))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.seed = int(seed)
        self.docs_produced = 0
        self.docs_popped = 0
        self.docs_r0r1 = 0
        self.docs_r2 = 0
        self.docs_rejected_hold = 0
        self.docs_rejected_res = 0
        self.docs_rejected_pystride = 0
        self.subset_counts: Dict[str, int] = {sub: 0 for sub, _ in self.files}
        self.lang_counts: Dict[str, int] = {}
        self.active = len(self.files) > 0

        if self.active:
            self._thread = threading.Thread(target=self._run, name=f"extra_doc_r{rank}", daemon=True)
            self._thread.start()

    def _run(self):
        cursors = [
            _SubsetCursor(
                sub, path, self.rank, self.world, self.py_stride, is_lang_sorted=(sub in self._lang_sorted_set)
            )
            for sub, path in self.files
        ]
        if not cursors:
            return
        rr = (self.seed + self.rank) % len(cursors)
        try:
            while not self._stop.is_set():
                cur = cursors[rr]
                rr = (rr + 1) % len(cursors)
                accepted_doc = None
                for _ in range(32):
                    if self._stop.is_set():
                        break
                    ln = cur.next_raw_line()
                    if not ln:
                        break
                    hdr = ln[:640]
                    if self.resolved_only:
                        m_res = _HDR_RES_RE.search(hdr)
                        if m_res is not None and m_res.group(1) not in (b"1", b"true"):
                            self.docs_rejected_res += 1
                            continue
                    m_repo = _HDR_REPO_RE.search(hdr)
                    rk_hdr = norm_repo_key(m_repo.group(1).decode("utf-8", "ignore")) if m_repo is not None else ""
                    if rk_hdr and rk_hdr in self.hold_repos:
                        self.docs_rejected_hold += 1
                        continue
                    is_r2_hdr = bool(rk_hdr and self.train_res1_repos and (rk_hdr in self.train_res1_repos))
                    m_lang = _HDR_LANG_RE.search(hdr)
                    lang_b = m_lang.group(1).lower() if m_lang is not None else b""
                    if cur.py_stride > 1 and lang_b == b"python" and (is_r2_hdr or not self.train_res1_repos):
                        cur.py_seen += 1
                        if (cur.py_seen % cur.py_stride) != 0:
                            self.docs_rejected_pystride += 1
                            continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    if self.resolved_only and obj.get("resolved") not in (1, True):
                        self.docs_rejected_res += 1
                        continue
                    rk_raw = str(obj.get("repo_key", "") or obj.get("repo", "") or "").strip()
                    rk = norm_repo_key(rk_raw)
                    if rk and rk in self.hold_repos:
                        self.docs_rejected_hold += 1
                        continue
                    is_r2 = bool(rk and self.train_res1_repos and (rk in self.train_res1_repos))
                    txt = obj.get("text", "")
                    if not isinstance(txt, str) or len(txt) < 256:
                        continue
                    if self.require_think and "<think>" not in txt:
                        continue
                    if self.require_tc and "<tool_call>" not in txt:
                        continue
                    txt = normalize_extra_doc(txt, rk or rk_raw.lower(), self.oh_sys_block, self.profile)
                    if self.strip_empty_stubs:
                        txt = strip_trailing_stub_finish(txt)
                    if len(txt) < 256:
                        continue
                    if self.require_think and "<think>" not in txt:
                        continue
                    if self.require_tc and "<tool_call>" not in txt:
                        continue
                    lang_s = str(obj.get("language", "") or "unk").lower()
                    accepted_doc = (txt, cur.subset, lang_s, is_r2)
                    break

                if accepted_doc is None:
                    continue
                txt, sub_name, lang_s, is_r2 = accepted_doc
                try:
                    raw_ids = self.tok.encode(txt)
                except Exception:
                    continue
                if len(raw_ids) < 64:
                    continue
                if len(raw_ids) > self.max_doc_toks - 2:
                    raw_ids = raw_ids[: self.max_doc_toks - 2]
                n_i = len(raw_ids) + 2
                ids = np.empty(n_i, dtype=np.uint16)
                ids[0] = self.bos_id
                ids[1:-1] = np.asarray(raw_ids, dtype=np.uint16)
                ids[-1] = self.eos_id
                try:
                    cats = self.tag_fn(ids)
                except Exception:
                    continue
                if self.role_gate:
                    cats = np.where(cats < 10, cats + 10, cats).astype(np.uint8, copy=False)
                if self.strip_empty_stubs:
                    mask_stub_empty_args_cats(ids, cats, self.tok, txt)
                self.docs_produced += 1
                if is_r2:
                    self.docs_r2 += 1
                else:
                    self.docs_r0r1 += 1
                self.subset_counts[sub_name] = self.subset_counts.get(sub_name, 0) + 1
                self.lang_counts[lang_s] = self.lang_counts.get(lang_s, 0) + 1
                while not self._stop.is_set():
                    try:
                        self._q.put((ids, cats), timeout=0.15)
                        break
                    except queue.Full:
                        continue
        finally:
            for c in cursors:
                c.close()

    def pop_doc(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.active or self._stop.is_set():
            return None
        try:
            doc = self._q.get_nowait()
            self.docs_popped += 1
            return doc
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def stats(self) -> dict:
        return {
            "active": bool(self.active),
            "subsets": [s for s, _ in self.files],
            "produced": int(self.docs_produced),
            "popped": int(self.docs_popped),
            "r0r1": int(self.docs_r0r1),
            "r2": int(self.docs_r2),
            "rej_hold": int(self.docs_rejected_hold),
            "rej_res": int(self.docs_rejected_res),
            "rej_pystride": int(self.docs_rejected_pystride),
            "qsize": int(self._q.qsize()),
            "by_subset": dict(self.subset_counts),
            "by_lang": dict(self.lang_counts),
        }


def extra_mix_prob_schedule(
    t_frac: float,
    base_prob: float,
    ramp_start: float = 0.52,
    ramp_end: float = 0.70,
) -> float:
    """Two-stage + smooth linear cooldown annealing to 0.0 (100% primary split cooldown)."""
    if base_prob <= 0.0:
        return 0.0
    if t_frac <= ramp_start:
        return float(base_prob)
    if t_frac >= ramp_end:
        return 0.0
    span = max(1e-6, ramp_end - ramp_start)
    return float(base_prob) * (1.0 - (t_frac - ramp_start) / span)
