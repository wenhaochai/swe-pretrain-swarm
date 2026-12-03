"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import gzip
import io
import json
import os
import re
import threading
import time
from collections import deque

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
_TOOL_BODY_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_SYS_START = "<|start_header_id|>system<|end_header_id|>"
_EOT = "<|eot_id|>"


def make_prefix_ramp_u8(L: int, sf: int, ramp_end: int, ramp_min: float = 0.25) -> np.ndarray:
    """Build uint8 [0..255] per-token eligibility weight with hard mask [0, sf) and linear ramp [sf, ramp_end)."""
    out = np.full(L, 255, dtype=np.uint8)
    sf_c = max(0, min(L, int(sf)))
    re_c = max(sf_c, min(L, int(ramp_end)))
    if sf_c > 0:
        out[:sf_c] = 0
    if re_c > sf_c:
        span = float(re_c - sf_c)
        r_lo = max(0.01, min(1.0, float(ramp_min)))
        xs = np.arange(re_c - sf_c, dtype=np.float32) / span
        w = np.rint(255.0 * (r_lo + (1.0 - r_lo) * xs)).clip(1.0, 255.0).astype(np.uint8)
        out[sf_c:re_c] = w
    return out


def _iter_parsed_tool_calls(text: str, max_calls: int = 32):
    matches = list(_TOOL_BODY_RE.finditer(text))
    if len(matches) > max_calls:
        head_n = max(1, max_calls - 8)
        matches = matches[:head_n] + matches[-8:]
    for m in matches:
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        nm = obj.get("name")
        ag = obj.get("arguments")
        if isinstance(nm, str) and isinstance(ag, dict):
            yield m, nm, ag


def _infer_schema_stats(texts: list) -> dict:
    """Dynamically infer tool roles, workspace path prefix convention, and multi-empty-call rate from JSON keys."""
    editor_cnt, shell_cnt, term_cnt, root_cnt, ver_sfx_cnt = {}, {}, {}, {}, {}
    sub_has_sep = sub_tot = n_sess = n_multi_emp = 0
    for txt in texts:
        if not txt or len(txt) < 256:
            continue
        n_sess += 1
        n_emp = 0
        for _, nm, ag in _iter_parsed_tool_calls(txt, max_calls=40):
            keys = set(ag.keys())
            if "command" in keys and "path" in keys:
                editor_cnt[nm] = editor_cnt.get(nm, 0) + 1
            elif "command" in keys and "path" not in keys:
                shell_cnt[nm] = shell_cnt.get(nm, 0) + 1
            elif len(keys) == 0:
                term_cnt[nm] = term_cnt.get(nm, 0) + 1
                n_emp += 1
            p = ag.get("path")
            if isinstance(p, str) and p.startswith("/"):
                segs = p.split("/")
                if len(segs) >= 3 and segs[1]:
                    r1 = "/" + segs[1]
                    root_cnt[r1] = root_cnt.get(r1, 0) + 1
                    if len(segs) >= 4 and segs[2]:
                        sub_tot += 1
                        if "__" in segs[2]:
                            sub_has_sep += 1
                            parts = segs[2].split("__")
                            if len(parts) >= 3 and parts[-1]:
                                sfx = "__" + parts[-1]
                                ver_sfx_cnt[sfx] = ver_sfx_cnt.get(sfx, 0) + 1
        if n_emp >= 2:
            n_multi_emp += 1

    def _top(d: dict) -> str:
        return max(d.items(), key=lambda kv: kv[1])[0] if d else ""

    repo_sep = "__" if (sub_tot >= 4 and (sub_has_sep / max(1, sub_tot)) >= 0.50) else ""
    ver_sfx = ""
    if repo_sep and ver_sfx_cnt:
        top_sfx, top_c = max(ver_sfx_cnt.items(), key=lambda kv: kv[1])
        if top_c / max(1, sub_has_sep) >= 0.40:
            ver_sfx = top_sfx
    return {
        "editor_tool": _top(editor_cnt),
        "shell_tool": _top(shell_cnt),
        "term_tool": _top(term_cnt),
        "root_prefix": _top(root_cnt),
        "repo_sep": repo_sep,
        "ver_suffix": ver_sfx,
        "src_has_repo_subdir": bool(sub_tot >= 4 and (sub_has_sep / max(1, sub_tot)) >= 0.50),
        "multi_emp_rate": float(n_multi_emp / max(1, n_sess)),
    }


def _extract_sys_header(text: str) -> str:
    i0 = text.find(_SYS_START)
    if 0 <= i0 < 64:
        i1 = text.find(_EOT, i0)
        if i1 > i0:
            return text[i0 : i1 + len(_EOT)]
    return ""


def _replace_sys_header(text: str, target_sys_hdr: str) -> str:
    if not target_sys_hdr:
        return text
    i0 = text.find(_SYS_START)
    if 0 <= i0 < 64:
        i1 = text.find(_EOT, i0)
        if i1 > i0:
            return text[:i0] + target_sys_hdr + text[i1 + len(_EOT) :]
    return text


def _truncate_after_first_empty_call(text: str) -> str:
    for m in _TOOL_BODY_RE.finditer(text):
        body = m.group(1)
        if "{}" not in body and '"arguments"' not in body:
            continue
        try:
            obj = json.loads(body)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("arguments"), dict) and len(obj["arguments"]) == 0:
            end_tc = m.end()
            eot_pos = text.find(_EOT, end_tc)
            if eot_pos >= 0:
                return text[: eot_pos + len(_EOT)]
            return text[:end_tc]
    return text


def _apply_schema_twin_norm(text: str, repo_key: str, norm_spec: dict, target_sys_hdr: str) -> str:
    if target_sys_hdr:
        text = _replace_sys_header(text, target_sys_hdr)
    if not norm_spec:
        return text
    if norm_spec.get("trunc_1st_emp"):
        text = _truncate_after_first_empty_call(text)
    sh_src = norm_spec.get("src_shell", "")
    sh_tgt = norm_spec.get("tgt_shell", "")
    tm_src = norm_spec.get("src_term", "")
    tm_tgt = norm_spec.get("tgt_term", "")
    if (sh_src and sh_tgt and sh_src != sh_tgt) or (tm_src and tm_tgt and tm_src != tm_tgt):
        def _remap_tc(m):
            blk = m.group(0)
            if sh_src and sh_tgt and sh_src != sh_tgt:
                blk = blk.replace(f'"name": "{sh_src}"', f'"name": "{sh_tgt}"')
                blk = blk.replace(f'"name":"{sh_src}"', f'"name":"{sh_tgt}"')
            if tm_src and tm_tgt and tm_src != tm_tgt:
                blk = blk.replace(f'"name": "{tm_src}"', f'"name": "{tm_tgt}"')
                blk = blk.replace(f'"name":"{tm_src}"', f'"name":"{tm_tgt}"')
            return blk
        text = _TOOL_BODY_RE.sub(_remap_tc, text)
    r_src = norm_spec.get("src_root", "")
    r_tgt = norm_spec.get("tgt_root", "")
    if r_src and r_tgt and r_src != r_tgt:
        sep = norm_spec.get("tgt_repo_sep", "")
        sfx = norm_spec.get("tgt_ver_suffix", "")
        if sep and repo_key:
            rk_norm = repo_key.replace("/", sep, 1) if "/" in repo_key else repo_key.replace("_", sep, 1)
            dst_root = f"{r_tgt}/{rk_norm}{sfx}"
        elif repo_key and norm_spec.get("src_has_repo_subdir", False):
            dst_root = r_tgt
        elif repo_key:
            dst_root = f"{r_tgt}/{repo_key.split('/')[-1]}"
        else:
            dst_root = r_tgt
        root_re = norm_spec.get("_root_re")
        if root_re is None:
            root_re = re.compile(re.escape(r_src) + r"(?![A-Za-z0-9_-])")
            norm_spec["_root_re"] = root_re
        text = root_re.sub(dst_root, text)
    return text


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
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    if _HAS_PA:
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


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 16384)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
        open_m = m
    if (
        open_m is not None
        and open_m.start() > 256
        and "<tool_call>" not in txt[open_m.end() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, `<think>` blocks, `<tool_call>` blocks,
      which tool names appear, and the baseline rate of empty-argument (`"arguments": {}`) tool calls.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, reasoning tag usage (`>= 0.5 * primary_think_rate`), and tool-name
      schema overlap (`>= 0.80` when primary has tool calls).
    - Computes integer schedule weights in `[1, 4]` from each kept subset's relative compressed byte share
      multiplied by its runtime `resolved` yield (and `0.6x` discount when terminal empty-arg stub stripping applies).
    - Detects language-sorted files (`adjacent same-language rate >= 0.60`) for strided multi-language coverage.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "norm_specs": {},       # sub -> dict (schema-twin normalization spec)
        "target_sys_hdr": "",   # dominant primary system header for macro alignment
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
    prim_texts = []
    prim_sys_cnt = {}
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        prim_tot = len(prim_objs)
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            prim_texts.append(txt)
            sh = _extract_sys_header(txt)
            if sh:
                prim_sys_cnt[sh] = prim_sys_cnt.get(sh, 0) + 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_schema = _infer_schema_stats(prim_texts)
    if prim_sys_cnt:
        top_sh, top_c = max(prim_sys_cnt.items(), key=lambda kv: kv[1])
        if top_c >= max(2, int(0.40 * max(1, len(prim_texts)))):
            info["target_sys_hdr"] = top_sh

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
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
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        sub_texts = []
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
            sub_texts.append(txt)
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        is_twin = False
        norm_spec = None
        if prim_tools and tm_r < 0.80:
            # Check runtime schema-twin compatibility (same editor role + valid shell role)
            sub_schema = _infer_schema_stats(sub_texts)
            t_ed = prim_schema.get("editor_tool", "")
            s_ed = sub_schema.get("editor_tool", "")
            s_sh = sub_schema.get("shell_tool", "")
            t_sh = prim_schema.get("shell_tool", "")
            if t_ed and s_ed == t_ed and s_sh and t_sh:
                is_twin = True
                norm_spec = {
                    "src_shell": s_sh,
                    "tgt_shell": t_sh,
                    "src_term": sub_schema.get("term_tool", ""),
                    "tgt_term": prim_schema.get("term_tool", ""),
                    "src_root": sub_schema.get("root_prefix", ""),
                    "tgt_root": prim_schema.get("root_prefix", ""),
                    "tgt_repo_sep": prim_schema.get("repo_sep", ""),
                    "tgt_ver_suffix": prim_schema.get("ver_suffix", ""),
                    "src_has_repo_subdir": bool(sub_schema.get("src_has_repo_subdir", False)),
                    "trunc_1st_emp": bool(
                        sub_schema.get("multi_emp_rate", 0.0) > prim_schema.get("multi_emp_rate", 0.0) + 0.15
                    ),
                }
            else:
                continue

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool((not is_twin) and (emp_r > prim_empty_rate + 0.25))
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "is_twin": is_twin,
            "norm_spec": norm_spec,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        twin_disc = 0.70 if c["is_twin"] else 1.0
        stub_disc = 0.60 if c["strip_stub"] else 1.0
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * stub_disc * twin_disc
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["norm_spec"] is not None:
            info["norm_specs"][sub] = c["norm_spec"]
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
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._norm_specs = {}
        self._target_sys_hdr = ""
        self._ctx_warmup = 128
        self._ramp_end = 4096
        self._ramp_min = 0.25

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._norm_specs = dict(info.get("norm_specs", {}))
            self._target_sys_hdr = str(info.get("target_sys_hdr", ""))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._norm_specs = dict(info.get("norm_specs", {}))
            self._target_sys_hdr = str(info.get("target_sys_hdr", ""))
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
        self._threads = []

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            if sub in self._norm_specs:
                flags += "T"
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

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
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
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        norm_spec = self._norm_specs.get(sub)
        target_sys_hdr = self._target_sys_hdr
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
                rk_raw = obj.get("repo_key", "") or obj.get("repo", "")
                if self.exclude_repos:
                    rk = canon_repo_key(rk_raw)
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if norm_spec is not None or target_sys_hdr:
                    txt = _apply_schema_twin_norm(txt, rk_raw, norm_spec, target_sys_hdr)
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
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
            pack_elig = np.zeros(T, dtype=np.uint8)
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
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    if off > 0:
                        sf = min(self._ctx_warmup, T // 4, off)
                        re = min(self._ramp_end, T // 2, off)
                        w_elig = make_prefix_ramp_u8(T, sf, re, self._ramp_min)
                    else:
                        w_elig = np.full(T, 255, dtype=np.uint8)
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = 255
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
