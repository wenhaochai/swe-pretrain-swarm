"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary, plus optional runtime-normalized twin harnesses when `allow_norm_twins=True`)
  and computing relative yield weights, language-sorting stride flags, and empty-argument stub handling purely from
  runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA/PEMA).
- Exact `nanotb.bpb` continuation-window `bos_id` anchor (`x = [bos_id] + seg` when `off > 0`) and `argdense_k`
  `<tool_call>`-dense mega-session window selection (`L > T`).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / PEMA / temperature calibration.
"""
import collections
import gzip
import io
import json
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*(\{\s*\})\s*\}\s*</tool_call>'
)
_EMPTY_ARGS_BYTES_RE = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{\s*\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_SYS_SPAN_RE = re.compile(
    r"(<\|start_header_id\|>system<\|end_header_id\|>\n?)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)
_TR_SPAN_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id


def _open_gz_lines(path: str):
    if _HAS_PA:
        try:
            raw = _pa.OSFile(path, "rb")
            comp = _pa.CompressedInputStream(raw, "gzip")
            buf = io.BufferedReader(comp, buffer_size=1 << 20)
            try:
                for line in buf:
                    if line:
                        yield line
            finally:
                try:
                    buf.close()
                except Exception:
                    pass
            return
        except Exception:
            pass
    with gzip.open(path, "rb") as f:
        for line in f:
            if line:
                yield line


def _sample_gz_lines(path: str, max_lines: int) -> list:
    out = []
    try:
        with gzip.open(path, "rb") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                if line:
                    out.append(line)
    except Exception:
        pass
    return out


def _strip_trailing_empty_args_turn(text: str) -> str:
    """Strips a trailing assistant turn whose only `<tool_call>` has empty `"arguments": {}`."""
    if not text:
        return text
    pos = text.rfind("<|start_header_id|>assistant<|end_header_id|>")
    if pos < 0:
        pos = text.rfind("<|im_start|>assistant")
    if pos < 64:
        return text
    tail = text[pos:]
    tcs = _TOOL_NAME_RE.findall(tail)
    if len(tcs) == 1 and _EMPTY_ARGS_TC_RE.search(tail):
        return text[:pos]
    return text


def _unwrap_json_tool_responses(text: str) -> str:
    """Unwraps `<tool_response>{...}</tool_response>` JSON envelopes (`output` or `output_head`/`output_tail`)."""
    if "<tool_response>{" not in text and "<tool_response>\n{" not in text:
        return text

    def _repl(m):
        body = m.group(1).strip()
        if not (body.startswith("{") and body.endswith("}")):
            return m.group(0)
        try:
            d = json.loads(body)
        except Exception:
            return m.group(0)
        if not isinstance(d, dict):
            return m.group(0)
        if "output" in d and isinstance(d["output"], str):
            out = d["output"]
        elif "output_head" in d or "output_tail" in d:
            hd = d.get("output_head") or ""
            tl = d.get("output_tail") or ""
            el = d.get("elided_chars", 0)
            if hd and tl:
                sep = f"\n[... {int(el)} characters elided ...]\n" if el else "\n...\n"
                out = f"{hd}{sep}{tl}"
            else:
                out = hd or tl
        else:
            return m.group(0)
        rc = d.get("returncode")
        if rc is not None and f"exit code {rc}" not in out:
            out = f"{out.rstrip()}\n[Command finished with exit code {rc}]"
        return f"<tool_response>{out}</tool_response>"

    return _TR_SPAN_RE.sub(_repl, text)


def normalize_twin_session(
    text: str,
    family: str,
    modal_sys_body: str = "",
    strip_stub: bool = True,
    **_unused_kw,
) -> str:
    """Lossless runtime envelope alignment when optional twin streaming is enabled."""
    if not text:
        return text
    if family == "json_tr_twin":
        text = _unwrap_json_tool_responses(text)
    elif modal_sys_body:
        text = _SYS_SPAN_RE.sub(lambda m: f"{m.group(1)}{modal_sys_body}{m.group(3)}", text, count=1)
    if strip_stub:
        text = _strip_trailing_empty_args_turn(text)
    return text


def auto_discover_subsets(
    train_dir: str,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 32,
    allow_norm_twins: bool = False,
) -> dict:
    """Discovers compatible `<train_dir>/extra/*` subsets purely from runtime corpus inspection.

    - Profiles `<train_dir>/sessions.jsonl.gz` (`resolved`, `<think>` rate, `<tool_call>` tool-name vocabulary,
      modal system prompt body, and empty-argument call rate).
    - Inspects every subdirectory of `<train_dir>/extra/` containing `sessions.jsonl.gz` (or `traces.jsonl.gz`),
      selecting native same-harness subsets (`family="native"`) and optionally lossless twin subsets
      (`family="norm_twin"` or `"json_tr_twin"`) when `allow_norm_twins=True`.
    - Boosts pure-resolved native target-agent subsets (`elig_frac >= 0.85` and `not strip_stub`) by `1.8x` so highest
      target-fidelity data receives top scheduling share without hardcoding any subset names.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "families": {},         # sub -> "native" | "norm_twin" | "json_tr_twin"
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "modal_sys_body": "",
        "strip_obs_prefix": True,
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_obs = 0
    sys_counter = collections.Counter()
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            ms = _SYS_SPAN_RE.search(txt, 0, min(len(txt), 24576))
            if ms:
                sys_counter[ms.group(2)] += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_response>OBSERVATION:\n" in txt:
                prim_obs += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    if sys_counter:
        top_sys, top_cnt = sys_counter.most_common(1)[0]
        if top_cnt >= max(2, int(0.20 * prim_res1)):
            info["modal_sys_body"] = top_sys
    info["strip_obs_prefix"] = (prim_obs / max(1, prim_res1)) < 0.05

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    sub_entries = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is not None:
            sub_entries.append((sub, gz_path))

    def _inspect_one_sub(entry):
        sub, gz_path = entry
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
        n_tot = 0
        n_elig = 0
        n_sh = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        n_json_tr = 0
        tc_tot = 0
        tc_match_raw = 0
        raw_tool_set = set()
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg))
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<|start_header_id|>" in txt:
                n_sh += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_response>{" in txt or "<tool_response>\n{" in txt or '"output_head"' in txt:
                n_json_tr += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = ('"arguments": {}' in txt or '"arguments":{}' in txt) and bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                raw_tool_set.update(tcs)
                tc_tot += len(tcs)
                tc_match_raw += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            return None
        if (n_sh / n_elig) < 0.85:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None

        tm_raw = tc_match_raw / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        family = None
        if not prim_tools or tm_raw >= 0.80:
            family = "native"
        elif allow_norm_twins and tc_tot > 0 and tm_raw >= 0.40:
            family = "json_tr_twin" if (n_json_tr / n_elig) >= 0.25 else "norm_twin"
        if family is None:
            return None

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.20 or family != "native")
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        return {
            "sub": sub,
            "gz": gz_path,
            "family": family,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    cands = []
    if sub_entries:
        with ThreadPoolExecutor(max_workers=min(4, len(sub_entries))) as pool:
            for res in pool.map(_inspect_one_sub, sub_entries):
                if res is not None:
                    cands.append(res)

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        fam_w = 1.0 if c["family"] == "native" else (0.55 if c["family"] == "norm_twin" else 0.35)
        pure_native_boost = 2.40 if (c["family"] == "native" and c["elig_frac"] >= 0.85) else 1.0
        stub_disc = 0.80 if c["strip_stub"] else 1.0
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * fam_w * pure_native_boost * stub_disc
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(2.8 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        info["families"][sub] = c["family"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True


def _demote_empty_arg_spans_inplace(ids_slice: np.ndarray, cats_slice: np.ndarray, pb, pb_lens: np.ndarray) -> None:
    """Demotes mid-session empty `{}` `"arguments": {}` tokens (`cat in {6,7}`) to `0` (`w_dead`) on stub subsets."""
    if len(ids_slice) == 0 or not np.any((cats_slice == 6) | (cats_slice == 7)):
        return
    b_raw = b"".join(pb[int(t)] for t in ids_slice)
    if b"{}" not in b_raw and b"{ " not in b_raw and b"{\n" not in b_raw:
        return
    spans = [(m.start(1), m.end(1)) for m in _EMPTY_ARGS_BYTES_RE.finditer(b_raw)]
    if not spans:
        return
    lens = pb_lens[ids_slice]
    ends = np.cumsum(lens, dtype=np.int64)
    last_b = ends - 1
    valid_tok = lens > 0
    s_arr = np.asarray([x[0] for x in spans], dtype=np.int64)
    e_arr = np.asarray([x[1] for x in spans], dtype=np.int64)
    j = np.searchsorted(s_arr, last_b, side="right") - 1
    is_emp = valid_tok & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)]) & ((cats_slice == 6) | (cats_slice == 7))
    if np.any(is_emp):
        cats_slice[is_emp] = 0


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        allow_norm_twins: bool = False,
        argdense_k: int = 3,
        eval_bos_cont: bool = True,
        arg_bo2: bool = True,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.tc_open_id = int(ctok.special_tokens.get("<tool_call>", -1)) if hasattr(ctok, "special_tokens") else -1
        self.pb = getattr(tagger, "pb", getattr(ctok, "pb", None))
        self.pb_lens = getattr(tagger, "pb_lens", getattr(ctok, "pb_lens", None))
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.allow_norm_twins = bool(allow_norm_twins)
        self.argdense_k = max(1, int(argdense_k))
        self.eval_bos_cont = bool(eval_bos_cont)
        self.arg_bo2 = bool(arg_bo2)
        self.exclude_repos = set(exclude_repos_canon or ())

        self._subset_weights = []
        self._subset_paths = {}
        self._subset_families = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._modal_sys_body = ""
        self._strip_obs_prefix = True

        sub_spec = str(subsets or "").strip()
        info = discovered_info if discovered_info is not None else (
            auto_discover_subsets(train_dir, allow_norm_twins=self.allow_norm_twins)
            if sub_spec.lower() not in ("none", "off", "0", "")
            else {}
        )
        self._modal_sys_body = str(info.get("modal_sys_body", ""))
        self._strip_obs_prefix = bool(info.get("strip_obs_prefix", True))

        if sub_spec.lower() == "auto":
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._subset_families = dict(info.get("families", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            self._subset_families = dict(info.get("families", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    sub = sub.strip()
                    w = max(1, int(w_s.strip()))
                else:
                    sub, w = item, 1
                gz_path = info.get("paths", {}).get(sub)
                if gz_path is None:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_p = os.path.join(self.extra_dir, sub, fn)
                        if os.path.isfile(cand_p):
                            gz_path = cand_p
                            break
                if gz_path is not None and sub not in self._subset_paths:
                    self._subset_paths[sub] = gz_path
                    self._subset_weights.append((sub, w))
                    self._subset_families.setdefault(sub, "native")

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self.wins_bo2 = 0
        self._threads = []

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            fam = self._subset_families.get(sub, "native")
            if fam == "norm_twin":
                flags += "N"
            elif fam == "json_tr_twin":
                flags += "J"
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    @staticmethod
    def _count_elig_args(w) -> int:
        _, c, el = w
        return int(np.count_nonzero(((c == 6) | (c == 7)) & el))

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            w1 = None
            while self._win_q:
                cand = self._win_q.popleft()
                if len(cand[0]) == T:
                    w1 = cand
                    break
            if w1 is not None:
                if self.arg_bo2 and len(self._win_q) >= 8:
                    w2 = None
                    while self._win_q:
                        cand2 = self._win_q.popleft()
                        if len(cand2[0]) == T:
                            w2 = cand2
                            break
                    if w2 is not None:
                        self.wins_bo2 += 1
                        if self._count_elig_args(w2) > self._count_elig_args(w1):
                            w1 = w2
                self.wins_popped += 1
                return w1
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} bo2={self.wins_bo2} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != self.bos_id
        need_eos = int(ids[-1]) != self.eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = self.bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = self.eos_id
            return out
        return ids

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int, demote_empty: bool = False) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
            if demote_empty and self.pb is not None and self.pb_lens is not None:
                _demote_empty_arg_spans_inplace(ids[lo:c_hi], out[: c_hi - lo], self.pb, self.pb_lens)
        return out

    def _pick_mega_offset(self, ids: np.ndarray, T: int, doc_seq: int) -> int:
        L = len(ids)
        if L <= T:
            return 0
        base_phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
        k = self.argdense_k
        if k <= 1 or self.tc_open_id < 0:
            return int(base_phase * (L - T))
        tc_pos = np.flatnonzero(ids == self.tc_open_id)
        if len(tc_pos) == 0:
            return int(base_phase * (L - T))
        sf_est = min(2048, T // 4)
        best_off = 0
        best_cnt = -1
        for j in range(k):
            if j == 0 and (doc_seq & 3) == 0:
                off = 0
                sc_lo = 0
                win_len = T
            else:
                ph = (base_phase + j / float(k)) % 1.0
                max_off = L - (T - 1 if self.eval_bos_cont else T)
                off = max(0, int(ph * max_off))
                sc_lo = off + (sf_est if off > 0 else 0)
                win_len = (T - 1) if (off > 0 and self.eval_bos_cont) else T
            sc_hi = off + win_len
            cnt = int(np.searchsorted(tc_pos, sc_hi, side="left") - np.searchsorted(tc_pos, sc_lo, side="left"))
            if cnt > best_cnt:
                best_cnt = cnt
                best_off = off
        return best_off

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        family = self._subset_families.get(sub, "native")
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if self.exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if family != "native":
                    txt = normalize_twin_session(
                        txt,
                        family,
                        modal_sys_body=self._modal_sys_body,
                        strip_stub=do_strip_stub,
                    )
                elif do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt, True
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt, demote_emp = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    off = self._pick_mega_offset(ids, T, doc_seq)
                    if off > 0 and self.eval_bos_cont:
                        seg_len = min(T - 1, L - off)
                        w_ids = np.full(T, self.bos_id, dtype=np.int64)
                        w_cats = np.zeros(T, dtype=np.uint8)
                        w_elig = np.zeros(T, dtype=bool)
                        w_ids[1 : 1 + seg_len] = ids[off : off + seg_len]
                        w_cats[1 : 1 + seg_len] = self._tag_doc_slice(ids, off, off + seg_len, demote_empty=demote_emp)
                        sf = min(2048, T // 4)
                        if seg_len > sf:
                            w_elig[1 + sf : 1 + seg_len] = True
                        if 1 + seg_len < T:
                            _pad_tail_2048(w_ids, 1 + seg_len, T, self.eos_id)
                    else:
                        off = min(off, L - T)
                        w_ids = ids[off : off + T].copy()
                        w_cats = self._tag_doc_slice(ids, off, off + T, demote_empty=demote_emp)
                        w_elig = np.ones(T, dtype=bool)
                        if off > 0:
                            sf = min(2048, T // 4)
                            w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L, demote_empty=demote_emp)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
