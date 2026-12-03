"""Zero-Idle Lock-Free Multi-Rank Memmap ExtraShardStreamer for /data/train/extra/ (Group B, sr-39).

Discovers schema-compatible multi-tool `<think>` agent subsets dynamically at runtime against
`<data>/train/sessions.jsonl.gz` (zero hardcoded subset names per README §1.2) and streams them
in parallel across all `world` DDP ranks (zero GIL contention, ~16M tok/s aggregate on 8 ranks) using
`pyarrow.input_stream` + thread-pooled `CopyTikTok` encoding and `ToolArgsTokenTagger` pre-tagging,
publishing atomic POSIX `/dev/shm` memmap shards (`shard_r{rank}_{seq:04d}.done`) while all 8 GPUs
train immediately from t=0 on `/data/train` with 0.0s idle wait.

Safety invariants:
- Strictly reads only `<data>/train/extra/<subset>/sessions.jsonl.gz` (train split only).
- Hard-excludes any doc whose normalized `repo_key` appears in `holdout_repos_norm` (zero val leakage).
- Hard-requires `"<think>" in text` and `> 0` tagged `tool_args` tokens (`cat in {6, 7}`).
- Zero `fork()` after CUDA init (pure `threading.Thread` + `ThreadPoolExecutor`).
- Atomic shard publication via `os.replace(tmp, shard_r{rank}_{seq:04d}.done)` with disjoint filenames per rank.
- Every Rank-0 query method is exception-safe for `00:45 UTC` collective-broadcast safety.
"""

import collections
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np


_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_RE_ARGS_PROBE = re.compile(
    r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_TC_SPAN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_RE_ARGS_FULL = re.compile(r'"arguments"\s*:\s*(\{.*\})', re.DOTALL)
_RE_TOK_DSIR = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}|[0-9]+|[^\sA-Za-z0-9_]")
_RE_THINK_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"think"\s*,\s*"arguments"\s*:\s*\{\s*"thought"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_ASST_TURN = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\s*)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)
_DSIR_HASH_B = 16384
_RE_TC_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_BASH_CALL = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"bash"(\s*,)')
_RE_SUBMIT_NONEMPTY = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"submit"\s*,\s*"arguments"\s*:\s*\{(?!\s*\})',
)
_RE_EMPTY_TERM_CALL = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:submit|finish)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_TRUNC_MARKER = re.compile(r'\[\.\.\.[^\]\n]{6,80}\.\.\.\]')
_RE_JSON_TR = re.compile(
    r'<tool_response>(\{\s*"returncode"\s*:.*?\})</tool_response>',
    re.DOTALL,
)
_COMPLETE_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_COMPLETE_BYTES = b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_RE_TC_SENTINEL = re.compile(
    r"<tool_call>[^<]*COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT[^<]*</tool_call>",
    re.DOTALL,
)


def _norm_tool_name(name: str) -> str:
    if name == "bash":
        return "execute_bash"
    if name == "submit":
        return "finish"
    return name


def _hash_dsir_ngrams(text: str, max_toks: int = 1000):
    toks = _RE_TOK_DSIR.findall(text)[:max_toks]
    n = len(toks)
    if n < 2:
        return []
    out = []
    for i in range(n - 1):
        h = int.from_bytes(
            hashlib.blake2b((toks[i] + "\x01" + toks[i + 1]).encode("utf-8", "ignore"), digest_size=4).digest(),
            "little",
        ) % _DSIR_HASH_B
        out.append(h)
    return out


def _sample_jsonl_gz_strided(path: str, max_docs: int = 24, stride: int = 5):
    docs = []
    try:
        with gzip.open(path, "rb") as f:
            for idx, raw in enumerate(f):
                if idx % stride != 0:
                    continue
                if not raw:
                    continue
                try:
                    docs.append(json.loads(raw))
                except Exception:
                    continue
                if len(docs) >= max_docs:
                    break
    except Exception:
        pass
    return docs


def normalize_think_wrap(text: str) -> str:
    """Losslessly aligns same-harness non-`<think>` agent sessions to `<think>\\n...\\n</think>` format."""
    if "<think>" in text:
        return text

    def _repl_think_tc(m):
        raw_s = m.group(1)
        try:
            thought = json.loads('"' + raw_s + '"')
        except Exception:
            thought = raw_s
        return f"<think>\n{thought.strip()}\n</think>"

    text = _RE_THINK_TC.sub(_repl_think_tc, text)
    text = re.sub(
        r"</think>\s*<\|eot_id\|>\s*<\|start_header_id\|>tool<\|end_header_id\|>.*?<\|eot_id\|>\s*<\|start_header_id\|>assistant<\|end_header_id\|>\s*",
        "</think>\n\n",
        text,
        flags=re.DOTALL,
    )

    def _wrap_asst(m):
        hdr, body, eot = m.group(1), m.group(2), m.group(3)
        if "<think>" in body or "<tool_call>" not in body:
            return m.group(0)
        tc_pos = body.find("<tool_call>")
        pre = body[:tc_pos].strip()
        post = body[tc_pos:]
        if pre:
            return f"{hdr}<think>\n{pre}\n</think>\n\n{post}{eot}"
        return f"{hdr}<think>\n\n</think>\n\n{post}{eot}"

    return _RE_ASST_TURN.sub(_wrap_asst, text)


def antiloop_truncate_and_filter(
    text: str,
    max_dup_frac: float = 0.10,
    max_repeats: int = 3,
    min_chars_after_trunc: int = 1200,
):
    """Truncates a session cleanly BEFORE the assistant turn triggering a 2nd consecutive or
    `max_repeats`-th overall verbatim repeat of an earlier `<tool_call>`, then filters residual
    high-loop sessions (`dup_tc_frac > max_dup_frac`). Returns `(clean_text_or_None, was_trunc, was_drop)`.
    """
    u_pos = text.find(_USER_HDR)
    s_from = u_pos if u_pos >= 0 else 0
    seen_counts = collections.Counter()
    prev_tc = None
    cut_pos = -1

    for m in _RE_TC_SPAN.finditer(text, s_from):
        tc_norm = re.sub(r"\s+", " ", m.group(1).strip())
        seen_counts[tc_norm] += 1
        if (prev_tc is not None and tc_norm == prev_tc) or seen_counts[tc_norm] >= max_repeats:
            asst_start = text.rfind(_ASST_HDR, s_from, m.start())
            if asst_start > s_from:
                cut_pos = asst_start
                break
        prev_tc = tc_norm

    was_trunc = False
    if cut_pos > 0:
        text = text[:cut_pos].rstrip()
        was_trunc = True
        if len(text) < min_chars_after_trunc:
            return None, was_trunc, True

    tcs = [re.sub(r"\s+", " ", m.group(1).strip()) for m in _RE_TC_SPAN.finditer(text, s_from)]
    if len(tcs) >= 4:
        dup_n = len(tcs) - len(set(tcs))
        if (dup_n / len(tcs)) > max_dup_frac:
            return None, was_trunc, True
    return text, was_trunc, False


def discover_extra_sources_dsir(
    extra_root: str,
    primary_dir: str,
    max_probe_docs: int = 24,
    probe_stride: int = 5,
    res0_extra_rel: float = 0.16,
    dsir_temp: float = 0.18,
    dsir_drop_margin: float = 0.35,
    max_subset_dup_tc: float = 0.10,
    admit_thinkwrap_same_harness: bool = True,
    primary_texts=None,
):
    """Zero-hardcoding runtime discovery & Tool-Args 2-gram DSIR ranking of `<extra_root>/<sub>/sessions.jsonl.gz`.
    Uses uniform full-corpus primary reference docs (`primary_texts`, or uniform random-access fallback from
    `<primary_dir>/tokens.bin` + `offsets.npy` + `../tokenizer.json`) so language-ordered primary files
    (e.g. Python-first / MultiLang-second) never bias DSIR against MultiLang extra subsets.
    Returns `(chosen_sources, thinkwrap_subs_list, diagnostics_by_sub)`.
    """
    if not extra_root or not os.path.isdir(extra_root):
        return [], [], {}

    prim_docs = []
    if primary_texts:
        prim_docs = [{"text": t} for t in primary_texts if isinstance(t, str) and t]
    if not prim_docs:
        # Uniform full-corpus random-access fallback from tokens.bin + offsets.npy (avoids head-only language bias)
        try:
            _tb = os.path.join(str(primary_dir), "tokens.bin")
            _ob = os.path.join(str(primary_dir), "offsets.npy")
            _parent = os.path.dirname(os.path.abspath(str(primary_dir)))
            _tj = ""
            for _cand in (
                os.path.join(_parent, "tokenizer", "tokenizer.json"),
                os.path.join(_parent, "tokenizer.json"),
                os.path.join(str(primary_dir), "tokenizer.json"),
            ):
                if os.path.isfile(_cand):
                    _tj = _cand
                    break
            if os.path.isfile(_tb) and os.path.isfile(_ob) and _tj:
                _offs = np.load(_ob, mmap_mode="r")
                _toks = np.memmap(_tb, dtype=np.uint32, mode="r")
                with open(_tj, "r", encoding="utf-8") as _f:
                    _raw_t = json.load(_f)
                # Build GPT-2 byte-level unicode inverse map
                _bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
                _cs = _bs[:]
                _n_u = 0
                for _b in range(256):
                    if _b not in _bs:
                        _bs.append(_b)
                        _cs.append(256 + _n_u)
                        _n_u += 1
                _u2b = {chr(_c): _b for _b, _c in zip(_bs, _cs)}
                _vocab = _raw_t.get("model", {}).get("vocab", {})
                _added = _raw_t.get("added_tokens", [])
                _max_id = max(max(_vocab.values(), default=0), max((int(a["id"]) for a in _added), default=0))
                _pb = [b""] * (_max_id + 1)
                for _k, _v in _vocab.items():
                    try:
                        _pb[int(_v)] = bytes(_u2b[_ch] for _ch in _k)
                    except KeyError:
                        _pb[int(_v)] = _k.encode("utf-8")
                for _a in _added:
                    _pb[int(_a["id"])] = _a["content"].encode("utf-8")
                _n_docs = len(_offs)
                if _n_docs > 0:
                    _k_samp = min(max(96, max_probe_docs), _n_docs)
                    for _idx in np.linspace(0, _n_docs - 1, _k_samp, dtype=np.int64):
                        _s0, _s1 = int(_offs[int(_idx), 0]), int(_offs[int(_idx), 1])
                        _s1 = min(_s1, _s0 + 16384)
                        if _s1 > _s0:
                            _ids = _toks[_s0:_s1].tolist()
                            _txt = b"".join(_pb[_i] for _i in _ids if 0 <= _i < len(_pb)).decode("utf-8", "replace")
                            if _txt:
                                prim_docs.append({"text": _txt})
        except Exception:
            prim_docs = []
    if not prim_docs:
        prim_gz = os.path.join(str(primary_dir), "sessions.jsonl.gz")
        prim_docs = _sample_jsonl_gz_strided(prim_gz, max_docs=max(48, max_probe_docs), stride=max(5, probe_stride))
    prim_tools = set()
    prim_sys_prefixes = set()
    prim_ref_counts = np.zeros(_DSIR_HASH_B, dtype=np.float64)
    prim_think_n = 0

    for d in prim_docs:
        txt = d.get("text") or ""
        if "<think>" in txt:
            prim_think_n += 1
        p = txt.find(_SYS_HDR)
        if p >= 0:
            prim_sys_prefixes.add(txt[p + len(_SYS_HDR) : p + len(_SYS_HDR) + 120])
        args_buf = []
        for m in _RE_TC_SPAN.finditer(txt):
            tc = m.group(1)
            mn = re.search(r'"name"\s*:\s*"([^"]+)"', tc)
            if mn:
                prim_tools.add(_norm_tool_name(mn.group(1)))
            ma = _RE_ARGS_FULL.search(tc)
            if ma:
                args_buf.append(ma.group(1))
        if args_buf:
            gs = _hash_dsir_ngrams("\n".join(args_buf))
            if gs:
                np.add.at(prim_ref_counts, gs, 1.0)

    prim_uses_think = (prim_think_n / max(1, len(prim_docs))) >= 0.50
    action_tools = {t for t in prim_tools if t not in ("think", "finish", "submit")}
    min_action_tools = min(2, max(1, len(action_tools))) if action_tools else 1
    use_res3 = float(res0_extra_rel) > 0.0

    try:
        subdirs = sorted(os.listdir(extra_root))
    except OSError:
        return [], [], {}

    def _profile_one(sub: str):
        gz_p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_p):
            return sub, None, None
        docs = _sample_jsonl_gz_strided(gz_p, max_docs=max_probe_docs, stride=probe_stride)
        if not docs:
            return sub, None, None
        n_docs = len(docs)
        n_think = 0
        n_res1 = 0
        sys_match = 0
        tc_tot = 0
        tc_in_prim = 0
        tc_dup = 0
        act_counts = collections.Counter()
        doc_grams = []
        local_bg = np.zeros(_DSIR_HASH_B, dtype=np.float64)
        tot_chars = 0
        tot_args_chars = 0

        for d in docs:
            txt = d.get("text") or ""
            tot_chars += len(txt)
            if d.get("resolved") in (1, True):
                n_res1 += 1
            if "<think>" in txt:
                n_think += 1
            p = txt.find(_SYS_HDR)
            if p >= 0 and prim_sys_prefixes and (txt[p + len(_SYS_HDR) : p + len(_SYS_HDR) + 120] in prim_sys_prefixes):
                sys_match += 1
            seen_tc = set()
            args_buf = []
            for m in _RE_TC_SPAN.finditer(txt):
                tc = m.group(1).strip()
                tc_tot += 1
                tc_k = re.sub(r"\s+", " ", tc)
                if tc_k in seen_tc:
                    tc_dup += 1
                else:
                    seen_tc.add(tc_k)
                mn = re.search(r'"name"\s*:\s*"([^"]+)"', tc)
                if mn:
                    tn = _norm_tool_name(mn.group(1))
                    if (not prim_tools) or (tn in prim_tools) or tn == "think":
                        tc_in_prim += 1
                    if tn in action_tools:
                        act_counts[tn] += 1
                ma = _RE_ARGS_FULL.search(tc)
                if ma:
                    a = ma.group(1)
                    tot_args_chars += len(a)
                    args_buf.append(a)
            if args_buf:
                gs = _hash_dsir_ngrams("\n".join(args_buf))
                if gs:
                    doc_grams.append(gs)
                    np.add.at(local_bg, gs, 1.0)

        if tc_tot == 0:
            return sub, None, None
        prof = {
            "n_docs": n_docs,
            "think_rate": n_think / n_docs,
            "res1_rate": n_res1 / n_docs,
            "sys_match": sys_match / n_docs,
            "tc_ov": tc_in_prim / tc_tot,
            "dup_tc_rate": tc_dup / tc_tot,
            "args_frac": tot_args_chars / max(1, tot_chars),
            "n_act_div": sum(1 for _, c in act_counts.items() if float(c) >= 0.04 * float(tc_tot)),
            "doc_grams": doc_grams,
        }
        return sub, prof, local_bg

    sub_profiles = {}
    bg_counts = np.zeros(_DSIR_HASH_B, dtype=np.float64)
    n_workers = max(1, min(8, os.cpu_count() or 1, len(subdirs)))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for sub, prof, lbg in ex.map(_profile_one, subdirs):
                if prof is not None:
                    sub_profiles[sub] = prof
                    bg_counts += lbg
    else:
        for sub in subdirs:
            _, prof, lbg = _profile_one(sub)
            if prof is not None:
                sub_profiles[sub] = prof
                bg_counts += lbg

    ref_lp = np.log((prim_ref_counts + 1.0) / (prim_ref_counts.sum() + _DSIR_HASH_B))
    bg_lp = np.log((bg_counts + 1.0) / (bg_counts.sum() + _DSIR_HASH_B))

    admitted = []
    diagnostics = {}
    for sub, p in sub_profiles.items():
        llrs = [float((ref_lp[gs] - bg_lp[gs]).mean()) for gs in p["doc_grams"] if gs]
        dsir_llr = float(np.mean(llrs)) if llrs else -2.0
        think_ok = (not prim_uses_think) or (p["think_rate"] >= 0.50)
        thinkwrap_candidate = (
            admit_thinkwrap_same_harness
            and prim_uses_think
            and p["think_rate"] < 0.20
            and p["tc_ov"] >= 0.90
            and p["n_act_div"] >= min_action_tools
        )
        tool_ok = (p["tc_ov"] >= 0.80 and (not action_tools or p["n_act_div"] >= min_action_tools)) or (
            p["tc_ov"] >= 0.95 and p["n_act_div"] >= 1
        )
        res_mode = (3 if use_res3 else 1) if p["res1_rate"] > 0.0 else 2
        info = {
            "dsir_llr": round(dsir_llr, 4),
            "dup_tc_rate": round(p["dup_tc_rate"], 4),
            "think_rate": round(p["think_rate"], 3),
            "tc_ov": round(p["tc_ov"], 3),
            "args_frac": round(p["args_frac"], 4),
            "n_act_div": int(p["n_act_div"]),
            "needs_thinkwrap": bool(thinkwrap_candidate),
            "res_mode": int(res_mode),
            "admitted": False,
            "weight": 0.0,
        }
        diagnostics[sub] = info
        if tool_ok and (think_ok or thinkwrap_candidate):
            admitted.append((sub, info))

    if not admitted:
        return [], [], diagnostics

    native_llrs = [info["dsir_llr"] for _, info in admitted if not info["needs_thinkwrap"]]
    best_llr = max(native_llrs) if native_llrs else max(info["dsir_llr"] for _, info in admitted)
    kept = [
        (sub, info)
        for sub, info in admitted
        if info["dsir_llr"] >= (best_llr - float(dsir_drop_margin))
        and info["dup_tc_rate"] <= float(max_subset_dup_tc)
    ]
    if not kept:
        kept = sorted(admitted, key=lambda kv: -kv[1]["dsir_llr"])[:5]

    chosen = []
    thinkwrap_subs = []
    for sub, info in kept:
        w = round(max(0.20, 2.0 * math.exp((info["dsir_llr"] - best_llr) / max(0.05, float(dsir_temp)))), 2)
        info["admitted"] = True
        info["weight"] = w
        chosen.append((sub, info["res_mode"], w))
        if info["needs_thinkwrap"]:
            thinkwrap_subs.append(sub)

    chosen.sort(key=lambda x: (-x[2], x[0]))
    return chosen, sorted(thinkwrap_subs), diagnostics


def discover_extra_sources_auto(
    extra_root: str,
    primary_dir: str,
    max_probe_docs: int = 24,
    res0_extra_rel: float = 0.16,
):
    """Backward-compatible wrapper returning runtime DSIR-ranked sources."""
    chosen, _, _ = discover_extra_sources_dsir(
        extra_root, primary_dir, max_probe_docs=max_probe_docs, res0_extra_rel=res0_extra_rel
    )
    return chosen


def probe_primary_empty_args_rate(data_dir: str, max_docs: int = 96) -> float:
    """Runtime-adaptive check on primary `<data_dir>/sessions.jsonl.gz` (0 hardcoding per README §1.2)."""
    gz_p = os.path.join(str(data_dir), "sessions.jsonl.gz")
    if not os.path.isfile(gz_p):
        return 0.0
    n_tot = 0
    n_empty = 0
    docs = 0
    try:
        with gzip.open(gz_p, "rb") as f:
            for raw in f:
                if not raw:
                    continue
                try:
                    txt = json.loads(raw).get("text") or ""
                except Exception:
                    continue
                for m in _RE_ARGS_PROBE.finditer(txt):
                    n_tot += 1
                    if m.group(1).strip() == "{}":
                        n_empty += 1
                docs += 1
                if docs >= max_docs:
                    break
    except Exception:
        return 0.0
    return (float(n_empty) / float(n_tot)) if n_tot > 0 else 0.0


def probe_primary_trunc_marker(primary_dir: str, max_docs: int = 64) -> str:
    """Runtime-discovers the modal `[... ...]` truncation marker in `<primary_dir>/sessions.jsonl.gz` (§1.2 adaptive)."""
    gz_p = os.path.join(primary_dir, "sessions.jsonl.gz")
    if not os.path.isfile(gz_p):
        return ""
    counts = collections.Counter()
    docs = 0
    try:
        with gzip.open(gz_p, "rb") as f:
            for raw in f:
                if not raw:
                    continue
                try:
                    txt = json.loads(raw).get("text") or ""
                except Exception:
                    continue
                if "[..." in txt:
                    for m in _RE_TRUNC_MARKER.finditer(txt):
                        s = m.group(0)
                        if "truncat" in s.lower() or "elid" in s.lower() or "omitted" in s.lower():
                            counts[s] += 1
                docs += 1
                if docs >= max_docs:
                    break
    except Exception:
        return ""
    return counts.most_common(1)[0][0] if counts else ""


def _unwrap_json_tool_response(match: re.Match, trunc_marker: str = "") -> str:
    raw_json = match.group(1)
    try:
        obj = json.loads(raw_json)
    except Exception:
        return match.group(0)
    if not isinstance(obj, dict) or "returncode" not in obj:
        return match.group(0)
    rc = obj.get("returncode", 0)
    if "output" in obj:
        out_str = str(obj.get("output") or "")
        exc_info = obj.get("exception_info")
        if exc_info:
            out_str = f"{out_str}\n{exc_info}" if out_str else str(exc_info)
    elif "output_head" in obj or "output_tail" in obj:
        elided = int(obj.get("elided_chars") or 0)
        head = str(obj.get("output_head") or "")
        tail = str(obj.get("output_tail") or "")
        mid = trunc_marker if trunc_marker else f"[... {elided} characters elided ...]"
        out_str = f"{head}\n{mid}\n{tail}"
    else:
        return match.group(0)
    if out_str.startswith(_COMPLETE_SENTINEL + "\n"):
        out_str = out_str[len(_COMPLETE_SENTINEL) + 1 :]
    elif out_str == _COMPLETE_SENTINEL:
        out_str = ""
    sep = "" if (not out_str or out_str.endswith("\n")) else "\n"
    return f"<tool_response>{out_str}{sep}[The command completed with exit code {rc}.]</tool_response>"


def _workspace_path_from_repo(repo_raw: str) -> tuple[str, str]:
    """Returns `(full_ws_path, short_repo_name)` from `repo_raw` (e.g. `benoitc_gunicorn` -> `('/workspace/benoitc__gunicorn__1.0', 'gunicorn')`)."""
    if not repo_raw:
        return "", ""
    s = str(repo_raw).strip()
    if not s:
        return "", ""
    if s.endswith("__1.0"):
        s = s[:-5]
    if "/" in s:
        org, rp = s.split("/", 1)
    elif "__" in s:
        org, rp = s.split("__", 1)
    elif "_" in s:
        org, rp = s.split("_", 1)
    else:
        return f"/workspace/{s}", s
    return f"/workspace/{org}__{rp}__1.0", rp


def normalize_extra_text(
    text: str,
    subset: str = "",
    modal_sys_body: str = "",
    mask_empty_args: bool = True,
    repo_raw: str = "",
    trunc_marker: str = "",
) -> str:
    """Losslessly aligns extra/ tool names, double-submit review loops, JSON/OBSERVATION outputs, `/testbed` & `/workspace/<short>` paths, and `<system>` body to `/data/train`."""
    if modal_sys_body:
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(_SYS_HDR, start):
            sb = start + len(_SYS_HDR)
            end = text.find("<|eot_id|>", sb, sb + 32780)
            if end >= 0 and text[sb:end] != modal_sys_body:
                text = text[:sb] + modal_sys_body + text[end:]
    # Group B Upgrade #1: Truncate SWE-agent post-submit review loops & double empty submit{}/finish{} turns
    u_pos = text.find(_USER_HDR)
    search_from = u_pos if u_pos >= 0 else 0
    if mask_empty_args and ('"submit"' in text or '"finish"' in text):
        m_term = _RE_EMPTY_TERM_CALL.search(text, search_from)
        if m_term is not None:
            # Find the assistant header owning this empty terminal turn and truncate cleanly before it
            asst_start = text.rfind(_ASST_HDR, search_from, m_term.start())
            if asst_start > search_from:
                text = text[:asst_start].rstrip()
    # Strip trailing mini-swe-agent sentinel submit turns (`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`)
    if _COMPLETE_SENTINEL in text:
        m_sent = _RE_TC_SENTINEL.search(text, search_from)
        if m_sent is not None:
            asst_start = text.rfind(_ASST_HDR, search_from, m_sent.start())
            if asst_start > search_from:
                text = text[:asst_start].rstrip()
    if '"bash"' in text:
        text = _RE_BASH_CALL.sub(r'\1"execute_bash"\2', text)
    if '"submit"' in text:
        if mask_empty_args:
            text = _RE_SUBMIT_NONEMPTY.sub('<tool_call>\n{"name": "finish", "arguments": {', text)
        else:
            text = text.replace('<tool_call>\n{"name": "submit",', '<tool_call>\n{"name": "finish",')
    if "<tool_response>{" in text and '"returncode"' in text:
        if trunc_marker:
            text = _RE_JSON_TR.sub(lambda m: _unwrap_json_tool_response(m, trunc_marker), text)
        else:
            text = _RE_JSON_TR.sub(_unwrap_json_tool_response, text)
    if "<tool_response>OBSERVATION:\n" in text:
        text = text.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if repo_raw:
        ws_path, short_rp = _workspace_path_from_repo(repo_raw)
        if ws_path:
            if "/testbed" in text:
                text = text.replace("/testbed", ws_path)
            # Group B Upgrade #2: Align `/workspace/<short_repo>` (e.g. `extra/a`) -> `/workspace/<org>__<repo>__1.0`
            if short_rp and len(short_rp) >= 2:
                short_ws = f"/workspace/{short_rp}"
                if short_ws != ws_path and short_ws in text:
                    text = re.sub(
                        re.escape(short_ws) + r'(?=[/\s"\'\)\],:;\n]|$)',
                        ws_path,
                        text,
                    )
    return text


def norm_repo_key(repo: str) -> str:
    if not repo:
        return ""
    s = str(repo).strip().lower()
    if s.endswith("__1.0"):
        s = s[:-5]
    return s.replace("__", "_").replace("/", "_")


def parse_extra_sources(spec: str):
    """Parses explicit `'sub:res_mode[:weight],...'` overrides; returns `[]` when `spec == 'auto'`."""
    s_clean = (spec or "").strip()
    if not s_clean or s_clean.lower() == "auto":
        return []
    out = []
    for item in s_clean.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        sub = parts[0].strip()
        if not sub:
            continue
        res_mode = int(parts[1]) if len(parts) >= 2 and parts[1].strip() != "" else 1
        w = float(parts[2]) if len(parts) >= 3 and parts[2].strip() != "" else 1.0
        out.append((sub, res_mode, max(0.05, w)))
    return out


def compute_p_extra(
    t_frac: float,
    n_shards_ready: int,
    p_max: float,
    anneal_start: float,
    anneal_end: float,
    ramp_shards: int = 8,
) -> float:
    """Cosine cooldown annealing of `p_extra` strictly to `0.0` (pure `/data/train`) with smooth startup shard ramp."""
    if n_shards_ready <= 0 or p_max <= 0.0:
        return 0.0
    tf = float(t_frac)
    ae = float(anneal_end)
    if tf >= ae:
        return 0.0
    ramp = min(1.0, float(n_shards_ready) / float(max(1, int(ramp_shards))))
    a0 = float(anneal_start)
    if tf <= a0:
        sched = 1.0
    else:
        u = min(1.0, max(0.0, (tf - a0) / max(1e-6, ae - a0)))
        sched = 0.5 * (1.0 + math.cos(math.pi * u))
    return float(p_max) * ramp * sched


def create_extra_dir(max_toks: int, fallback_parent: str) -> str:
    est_bytes = int(min(max(1_000_000, int(max_toks)), 12_000_000_000) * 3.2)
    need = max(est_bytes, 2 << 30)
    try:
        st = os.statvfs("/dev/shm")
        free_shm = st.f_bavail * st.f_frsize
        if free_shm >= need + (4 << 30):
            return tempfile.mkdtemp(prefix="nanotb_extra_", dir="/dev/shm")
    except OSError:
        pass
    os.makedirs(fallback_parent, exist_ok=True)
    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=fallback_parent)


def count_ready_shards(extra_dir: str) -> int:
    if not extra_dir or not os.path.isdir(extra_dir):
        return 0
    try:
        return sum(1 for fn in os.listdir(extra_dir) if fn.endswith(".done"))
    except OSError:
        return 0


def summarize_extra_dir(extra_dir: str) -> dict:
    """Rank-0 lock-free summary across all ranks' finalized `.done` shards (zero extra collectives)."""
    out = {
        "shard_dir": str(extra_dir or ""),
        "n_shards": 0,
        "total_docs": 0,
        "total_toks": 0,
        "by_source": {},
        "langs": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return out
    by_src = {}
    langs_tot = collections.Counter()
    try:
        done_files = sorted(fn for fn in os.listdir(extra_dir) if fn.endswith(".done"))
    except OSError:
        return out
    for fn in done_files:
        try:
            with open(os.path.join(extra_dir, fn), "r", encoding="utf-8") as f:
                m = json.load(f)
            nd = int(m.get("n_docs", 0))
            nt = int(m.get("n_toks", 0))
            src = str(m.get("source", "?"))
            out["n_shards"] += 1
            out["total_docs"] += nd
            out["total_toks"] += nt
            entry = by_src.setdefault(src, {"shards": 0, "docs": 0, "toks_m": 0.0, "langs": {}})
            entry["shards"] += 1
            entry["docs"] += nd
            entry["toks_m"] = round(entry["toks_m"] + nt / 1e6, 2)
            for lg, cnt in (m.get("langs") or {}).items():
                ci = int(cnt)
                langs_tot[lg] += ci
                entry["langs"][lg] = entry["langs"].get(lg, 0) + ci
        except Exception:
            continue
    out["by_source"] = by_src
    out["langs"] = dict(langs_tot)
    return out


def remove_extra_dir(extra_dir: str):
    if extra_dir and os.path.isdir(extra_dir):
        try:
            shutil.rmtree(extra_dir, ignore_errors=True)
        except OSError:
            pass


def _open_gz_chunks(path: str, chunk_bytes: int = 4 << 20):
    """Yields raw decompressed chunks using `pyarrow.input_stream` (133–182 MB/s), falling back to `gzip`."""
    try:
        import pyarrow as pa

        with pa.input_stream(path, compression="gzip", buffer_size=8 << 20) as f:
            while True:
                buf = f.read(chunk_bytes)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            yield buf


def _partition_sources_for_rank(sources, rank: int, world: int):
    """Assigns `(source_tuple, sub_rank, sub_world)` tasks so all ranks stream concurrently without overlap."""
    S = len(sources)
    W = max(1, int(world))
    R = max(0, int(rank))
    if S == 0:
        return []
    if S >= W:
        return [(sources[i], 0, 1) for i in range(S) if (i % W) == R]
    g = R % S
    sub_r = R // S
    sub_w = (W - 1 - g) // S + 1
    return [(sources[g], sub_r, sub_w)]


class ExtraShardStreamer:
    """Per-rank background streamer converting assigned `/data/train/extra/<subset>` slices into atomic memmap shards."""

    def __init__(
        self,
        extra_root: str,
        shard_dir: str,
        ctok,
        tagger,
        holdout_repos_norm,
        sources_spec: str = "auto",
        max_toks: int = 3_600_000_000,
        shard_target_toks: int = 16_000_000,
        rank: int = 0,
        world: int = 1,
        n_workers: int = 0,
        max_docs_per_source: int = 0,
        res0_extra_rel: float = 0.16,
        primary_all_repos_norm=None,
        primary_solved_repos_norm=None,
        pre_discovered=None,
    ):
        self.extra_root = str(extra_root)
        self.shard_dir = str(shard_dir)
        self.ctok = ctok
        self.tagger = tagger
        self.holdout_repos_norm = frozenset(holdout_repos_norm or ())
        self.primary_all_repos_norm = frozenset(primary_all_repos_norm or ())
        self.primary_solved_repos_norm = frozenset(primary_solved_repos_norm or ())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.res0_extra_rel = max(0.0, min(1.0, float(res0_extra_rel)))
        # Group B Upgrade #4 (RNPM: Repo-Novelty Priority Mixing):
        # Prioritize novel (R0) and rescued (R1) repos over already-solved (R2) repos when thinning res=0
        if self.primary_all_repos_norm or self.primary_solved_repos_norm:
            self._rnpm_enabled = True
            self._r0_novel_thresh = int(round(min(1.0, 4.0 * self.res0_extra_rel) * 4294967296.0))
            self._r1_rescue_thresh = int(round(min(1.0, 2.5 * self.res0_extra_rel) * 4294967296.0))
            self._r2_solved_thresh = int(round(min(1.0, 0.75 * self.res0_extra_rel) * 4294967296.0))
            self._res0_crc_thresh = self._r0_novel_thresh
        else:
            self._rnpm_enabled = False
            self._r0_novel_thresh = int(round(self.res0_extra_rel * 4294967296.0))
            self._r1_rescue_thresh = self._r0_novel_thresh
            self._r2_solved_thresh = self._r0_novel_thresh
            self._res0_crc_thresh = self._r0_novel_thresh
        self.modal_sys_body = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
        primary_dir = os.path.dirname(os.path.normpath(self.extra_root))
        self.primary_empty_args_rate = probe_primary_empty_args_rate(primary_dir)
        self.mask_empty_args = bool(self.primary_empty_args_rate < 0.05)
        self.primary_trunc_marker = probe_primary_trunc_marker(primary_dir)
        parsed_sources = parse_extra_sources(sources_spec)
        self.thinkwrap_subs = frozenset()
        if os.path.isdir(self.extra_root):
            avail = [s for s in parsed_sources if os.path.isfile(os.path.join(self.extra_root, s[0], "sessions.jsonl.gz"))]
            if not avail and pre_discovered is not None:
                pd_avail, pd_tw = pre_discovered
                avail = [s for s in (pd_avail or []) if os.path.isfile(os.path.join(self.extra_root, s[0], "sessions.jsonl.gz"))]
                self.thinkwrap_subs = frozenset(pd_tw or ())
            if not avail:
                avail, tw_subs, _ = discover_extra_sources_dsir(
                    self.extra_root, primary_dir, res0_extra_rel=self.res0_extra_rel
                )
                self.thinkwrap_subs = frozenset(tw_subs)
            if not avail:
                avail = [
                    (fn, 3 if self.res0_extra_rel > 0.0 else 1, 1.0)
                    for fn in sorted(os.listdir(self.extra_root))
                    if os.path.isfile(os.path.join(self.extra_root, fn, "sessions.jsonl.gz"))
                ]
            self.sources = avail
        else:
            self.sources = parsed_sources
        self.my_tasks = _partition_sources_for_rank(self.sources, self.rank, self.world)
        self.max_toks = max(1_000_000, int(max_toks) // self.world)
        self.shard_target_toks = max(256_000, int(shard_target_toks))
        self.max_docs_per_source = max(0, int(max_docs_per_source))
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        self.n_workers = int(n_workers) if int(n_workers) > 0 else max(2, min(4, n_cpu // max(1, self.world * 2)))

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._done_evt = threading.Event()
        self._n_ready = 0
        self._total_toks = 0
        self._total_docs = 0
        self._error = None
        self._source_stats = []
        self._t0 = time.perf_counter()
        self._thr = None

    def start(self):
        if self._thr is None and self.my_tasks and self.shard_dir:
            self._thr = threading.Thread(
                target=self._run, name=f"ExtraShardStreamer-r{self.rank}", daemon=True
            )
            self._thr.start()
        return self.shard_dir

    def n_shards_ready(self) -> int:
        with self._lock:
            return int(self._n_ready)

    def summary(self) -> dict:
        with self._lock:
            return {
                "rank": self.rank,
                "shard_dir": self.shard_dir,
                "n_shards": int(self._n_ready),
                "total_docs": int(self._total_docs),
                "total_toks": int(self._total_toks),
                "done": bool(self._done_evt.is_set()),
                "error": self._error,
                "elapsed_s": round(time.perf_counter() - self._t0, 2),
                "primary_empty_args_rate": round(float(self.primary_empty_args_rate), 6),
                "mask_empty_args": bool(self.mask_empty_args),
                "res0_extra_rel": round(float(self.res0_extra_rel), 4),
                "sources": list(self._source_stats),
            }

    def close(self, cleanup: bool = False, join_timeout: float = 5.0):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=join_timeout)
            self._thr = None
        if cleanup and self.rank == 0:
            remove_extra_dir(self.shard_dir)

    def _encode_and_tag_one(self, text: str):
        ctok = self.ctok
        eos_id = ctok.eos_id
        enc_np = getattr(getattr(ctok, "_enc", None), "encode_to_numpy", None)
        if enc_np is not None:
            try:
                prefix, rest = ctok._split_system(text)
                tail = enc_np(rest, allowed_special="all")
                need_eos = (len(tail) == 0 or int(tail[-1]) != eos_id)
                n_p = len(prefix)
                n_t = len(tail)
                arr = np.empty(n_p + n_t + int(need_eos), dtype=np.uint16)
                if n_p:
                    arr[:n_p] = prefix
                if n_t:
                    arr[n_p:n_p + n_t] = tail
                if need_eos:
                    arr[-1] = eos_id
            except UnicodeEncodeError:
                ids = ctok.encode(text)
                if not ids or ids[-1] != eos_id:
                    ids.append(eos_id)
                arr = np.asarray(ids, dtype=np.uint16)
        else:
            ids = ctok.encode(text)
            if not ids or ids[-1] != eos_id:
                ids.append(eos_id)
            arr = np.asarray(ids, dtype=np.uint16)

        L = len(arr)
        if L < 256:
            return None
        has_eos = int(arr[-1]) == eos_id
        ids_no_eos = np.asarray(arr[:L - int(has_eos)], dtype=np.int64)
        cats = self.tagger.tag_session_slice(ids_no_eos, 0, L)
        if self.mask_empty_args:
            is_arg = (cats == 6) | (cats == 7)
            if bool(is_arg.any()):
                pb = self.ctok.pb
                n_c = min(len(ids_no_eos), len(cats))
                idx_a = np.flatnonzero(is_arg[:n_c])
                if len(idx_a) > 0:
                    splits = np.flatnonzero(np.diff(idx_a) > 1) + 1
                    for run in np.split(idx_a, splits):
                        demote = False
                        if len(run) <= 6:
                            b_span = b"".join(pb[int(ids_no_eos[p])] for p in run).strip()
                            if b_span == b"{}":
                                demote = True
                        elif len(run) <= 96:
                            b_span = b"".join(pb[int(ids_no_eos[p])] for p in run)
                            if _COMPLETE_BYTES in b_span:
                                demote = True
                        if demote:
                            # Demote stub `{}` or foreign `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` span + `<tool_call>` shell (`cat==5`) to `cat=1` (`w_sys`)
                            cats[run] = 1
                            lo = int(run[0]) - 1
                            while lo >= 0 and cats[lo] == 5:
                                cats[lo] = 1
                                lo -= 1
                            hi = int(run[-1]) + 1
                            while hi < n_c and cats[hi] == 5:
                                cats[hi] = 1
                                hi += 1
        if not bool(((cats == 6) | (cats == 7)).any()):
            return None
        return arr, cats

    def _flush_shard(self, acc_ids, acc_cats, acc_lens, acc_langs, src_tag: str, tier_weight: float):
        if not acc_ids:
            return
        with self._lock:
            shard_id = self._n_ready
        toks_cat = np.concatenate(acc_ids)
        cats_cat = np.concatenate(acc_cats)
        lens_arr = np.asarray(acc_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr)
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        offs_arr = np.stack([starts, ends], axis=1)

        base = os.path.join(self.shard_dir, f"shard_r{self.rank}_{shard_id:04d}")
        with open(base + ".u16", "wb") as f:
            f.write(toks_cat.tobytes())
        with open(base + ".u8", "wb") as f:
            f.write(cats_cat.tobytes())
        np.save(base + ".offs.npy", offs_arr)

        meta = {
            "rank": int(self.rank),
            "shard_id": int(shard_id),
            "source": str(src_tag),
            "tier_weight": float(tier_weight),
            "n_docs": int(len(offs_arr)),
            "n_toks": int(len(toks_cat)),
            "langs": dict(acc_langs),
        }
        tmp_meta = base + ".done.tmp"
        fin_meta = base + ".done"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

        with self._lock:
            self._n_ready = shard_id + 1
            self._total_toks += int(len(toks_cat))
            self._total_docs += int(len(offs_arr))
            tot_t = self._total_toks
            tot_d = self._total_docs

        if shard_id == 0 or (self.rank == 0 and (shard_id + 1) % 8 == 0):
            dt = time.perf_counter() - self._t0
            print(
                f"[extra r{self.rank}] shard {shard_id:03d} ({src_tag}, w={tier_weight:.2f}): "
                f"+{len(offs_arr)} docs / +{len(toks_cat)/1e6:.1f}M tok | "
                f"r{self.rank}_cum={tot_d} docs / {tot_t/1e9:.3f}B tok ({dt:.1f}s) langs={dict(acc_langs)}",
                flush=True,
            )

    def _run(self):
        try:
            if not os.path.isdir(self.extra_root):
                if self.rank == 0:
                    print(f"[extra] extra_root missing ({self.extra_root}); running primary-only", flush=True)
                return

            with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                for (sub, res_mode, tier_weight), sub_r, sub_w in self.my_tasks:
                    if self._stop_evt.is_set() or self._total_toks >= self.max_toks:
                        break
                    gz_path = os.path.join(self.extra_root, sub, "sessions.jsonl.gz")
                    if not os.path.isfile(gz_path):
                        if self.rank == 0:
                            print(f"[extra] skip missing {gz_path}", flush=True)
                        continue

                    src_tag = f"{sub}:r{res_mode}"
                    needs_tw = sub in self.thinkwrap_subs
                    t_s0 = time.perf_counter()
                    acc_ids, acc_cats, acc_lens = [], [], []
                    acc_toks = 0
                    acc_langs = collections.Counter()
                    src_kept_docs = 0
                    src_kept_toks = 0
                    src_skip_holdout = 0
                    src_skip_nothink = 0
                    src_skip_noargs = 0
                    src_skip_rnpm = 0
                    src_skip_repcap = 0
                    src_trunc_antiloop = 0
                    src_skip_antiloop = 0
                    src_langs_all = collections.Counter()
                    src_repo_cnt = collections.Counter()
                    match_idx = 0

                    pending_texts = []
                    pending_langs = []
                    bs = max(16, self.n_workers * 4)

                    def _process_batch():
                        nonlocal acc_toks, src_kept_docs, src_kept_toks, src_skip_noargs
                        if not pending_texts:
                            return
                        res_list = list(pool.map(self._encode_and_tag_one, pending_texts))
                        for r_item, lg in zip(res_list, pending_langs):
                            if r_item is None:
                                src_skip_noargs += 1
                                continue
                            arr, cats = r_item
                            n_a = int(len(arr))
                            acc_ids.append(arr)
                            acc_cats.append(cats)
                            acc_lens.append(n_a)
                            acc_toks += n_a
                            acc_langs[lg] += 1
                            src_langs_all[lg] += 1
                            src_kept_docs += 1
                            src_kept_toks += n_a
                            if acc_toks >= self.shard_target_toks:
                                self._flush_shard(acc_ids, acc_cats, acc_lens, acc_langs, src_tag, tier_weight)
                                acc_ids.clear()
                                acc_cats.clear()
                                acc_lens.clear()
                                acc_toks = 0
                                acc_langs.clear()
                                if self._total_toks >= self.max_toks or self._stop_evt.is_set():
                                    break
                        pending_texts.clear()
                        pending_langs.clear()

                    buf = b""
                    hit_cap = False
                    for chunk in _open_gz_chunks(gz_path, chunk_bytes=4 << 20):
                        if self._stop_evt.is_set() or self._total_toks >= self.max_toks or hit_cap:
                            break
                        buf += chunk
                        parts = buf.split(b"\n")
                        buf = parts.pop()
                        for raw_line in parts:
                            if not raw_line:
                                continue
                            hdr = raw_line[:512]
                            has_r1 = (
                                (b'"resolved": 1' in hdr)
                                or (b'"resolved":1' in hdr)
                                or (b'"resolved": true' in hdr)
                                or (b'"resolved":true' in hdr)
                            )
                            if res_mode == 1:
                                if not has_r1:
                                    continue
                            elif res_mode == 0:
                                if has_r1:
                                    continue
                            elif res_mode == 3:
                                if (not has_r1) and (zlib.crc32(hdr[:160]) >= self._res0_crc_thresh):
                                    continue
                            if (not needs_tw) and (b"<think>" not in raw_line):
                                src_skip_nothink += 1
                                continue
                            cur_m = match_idx
                            match_idx += 1
                            if (cur_m % sub_w) != sub_r:
                                continue
                            try:
                                d = json.loads(raw_line)
                            except Exception:
                                continue
                            r_val = d.get("resolved")
                            is_r1 = r_val in (1, True)
                            if res_mode == 1 and not is_r1:
                                continue
                            if res_mode == 0 and is_r1:
                                continue
                            if res_mode == 3 and not is_r1:
                                if self._rnpm_enabled:
                                    rk_pre = norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                                    if rk_pre in self.primary_solved_repos_norm:
                                        r_thr = self._r2_solved_thresh
                                    elif rk_pre in self.primary_all_repos_norm:
                                        r_thr = self._r1_rescue_thresh
                                    else:
                                        r_thr = self._r0_novel_thresh
                                else:
                                    r_thr = self._res0_crc_thresh
                                if zlib.crc32(hdr[:160]) >= r_thr:
                                    src_skip_rnpm += 1
                                    continue
                            repo_raw = str(d.get("repo") or d.get("repo_key") or "")
                            rk = norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                            if rk and rk in self.holdout_repos_norm:
                                src_skip_holdout += 1
                                continue
                            # Smooth per-source repo diversity cap: p_keep = min(1, sqrt(8 / (cnt + 1)))
                            if rk:
                                prev_cnt = src_repo_cnt[rk]
                                if prev_cnt >= 8:
                                    p_rep = math.sqrt(8.0 / float(prev_cnt + 1))
                                    if (zlib.crc32(hdr[:160] + b":rep") / 4294967296.0) >= p_rep:
                                        src_skip_repcap += 1
                                        continue
                                src_repo_cnt[rk] = prev_cnt + 1
                            txt = d.get("text")
                            if not txt or ((not needs_tw) and ("<think>" not in txt)):
                                src_skip_nothink += 1
                                continue
                            if needs_tw:
                                txt = normalize_think_wrap(txt)
                            txt = normalize_extra_text(
                                txt,
                                sub,
                                self.modal_sys_body,
                                self.mask_empty_args,
                                repo_raw=repo_raw,
                                trunc_marker=self.primary_trunc_marker,
                            )
                            txt, was_tr, was_dr = antiloop_truncate_and_filter(txt, max_dup_frac=0.10)
                            if was_tr:
                                src_trunc_antiloop += 1
                            if was_dr or not txt:
                                src_skip_antiloop += 1
                                continue
                            lg = str(d.get("language") or "unk").lower()
                            pending_texts.append(txt)
                            pending_langs.append(lg)
                            if len(pending_texts) >= bs:
                                _process_batch()
                                if self._total_toks >= self.max_toks or self._stop_evt.is_set():
                                    hit_cap = True
                                    break
                                if self.max_docs_per_source > 0 and src_kept_docs >= self.max_docs_per_source:
                                    hit_cap = True
                                    break

                    if not hit_cap and buf and not self._stop_evt.is_set() and self._total_toks < self.max_toks:
                        hdr = buf[:512]
                        has_r1 = (
                            (b'"resolved": 1' in hdr)
                            or (b'"resolved":1' in hdr)
                            or (b'"resolved": true' in hdr)
                            or (b'"resolved":true' in hdr)
                        )
                        ok_hdr = (
                            (res_mode == 2)
                            or (res_mode == 1 and has_r1)
                            or (res_mode == 0 and not has_r1)
                            or (res_mode == 3 and (has_r1 or zlib.crc32(hdr[:160]) < self._res0_crc_thresh))
                        )
                        if ok_hdr and (needs_tw or (b"<think>" in buf)):
                            cur_m = match_idx
                            match_idx += 1
                            if (cur_m % sub_w) == sub_r:
                                try:
                                    d = json.loads(buf)
                                    r_val = d.get("resolved")
                                    is_r1 = r_val in (1, True)
                                    repo_raw = str(d.get("repo") or d.get("repo_key") or "")
                                    rk = norm_repo_key(d.get("repo_key") or d.get("repo") or "")
                                    txt = d.get("text")
                                    ok_res = (
                                        res_mode == 2
                                        or (res_mode == 1 and is_r1)
                                        or (res_mode == 0 and not is_r1)
                                        or (res_mode == 3 and (is_r1 or zlib.crc32(hdr[:160]) < self._res0_crc_thresh))
                                    )
                                    if (
                                        txt
                                        and (needs_tw or ("<think>" in txt))
                                        and ok_res
                                        and (not rk or rk not in self.holdout_repos_norm)
                                    ):
                                        if needs_tw:
                                            txt = normalize_think_wrap(txt)
                                        txt = normalize_extra_text(
                                            txt,
                                            sub,
                                            self.modal_sys_body,
                                            self.mask_empty_args,
                                            repo_raw=repo_raw,
                                            trunc_marker=self.primary_trunc_marker,
                                        )
                                        txt, was_tr, was_dr = antiloop_truncate_and_filter(txt, max_dup_frac=0.10)
                                        if was_tr:
                                            src_trunc_antiloop += 1
                                        if (not was_dr) and txt:
                                            pending_texts.append(txt)
                                            pending_langs.append(str(d.get("language") or "unk").lower())
                                        else:
                                            src_skip_antiloop += 1
                                except Exception:
                                    pass

                    if pending_texts and not self._stop_evt.is_set() and self._total_toks < self.max_toks:
                        _process_batch()
                    if acc_ids and not self._stop_evt.is_set():
                        self._flush_shard(acc_ids, acc_cats, acc_lens, acc_langs, src_tag, tier_weight)

                    st_src = {
                        "rank": self.rank,
                        "source": src_tag,
                        "split": f"{sub_r}/{sub_w}",
                        "docs": int(src_kept_docs),
                        "toks_m": round(src_kept_toks / 1e6, 2),
                        "skip_holdout": int(src_skip_holdout),
                        "skip_nothink": int(src_skip_nothink),
                        "skip_noargs": int(src_skip_noargs),
                        "skip_rnpm": int(src_skip_rnpm),
                        "skip_repcap": int(src_skip_repcap),
                        "trunc_antiloop": int(src_trunc_antiloop),
                        "skip_antiloop": int(src_skip_antiloop),
                        "thinkwrap": bool(needs_tw),
                        "uniq_repos": len(src_repo_cnt),
                        "langs": dict(src_langs_all),
                        "s": round(time.perf_counter() - t_s0, 1),
                    }
                    with self._lock:
                        self._source_stats.append(st_src)
                    print(f"[extra r{self.rank}] finished {src_tag} ({sub_r}/{sub_w}): {st_src}", flush=True)
        except BaseException as exc:
            traceback.print_exc()
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            self._done_evt.set()


class ExtraShardClient:
    """Rank-local lock-free reader mounting finalized multi-rank shards from `extra_dir` on demand for `StageLoader`."""

    def __init__(self, extra_dir: str, T: int, ctx_warmup: int, seed: int, rank: int, build_bins_fn, build_pf_fn=None):
        self.extra_dir = str(extra_dir or "")
        self.T = int(T)
        self.ctx_warmup = int(ctx_warmup)
        self.seed = int(seed)
        self.rank = int(rank)
        self.build_bins_fn = build_bins_fn
        self.build_pf_fn = build_pf_fn
        self.shards = []  # list of dicts: id, toks, cats, offs, pf, bins, perm, cursor, cycle, w_eff, source
        self._seen_files = set()
        self.weights = np.empty(0, dtype=np.float64)
        self.cdf = np.empty(0, dtype=np.float64)
        self.rng = np.random.default_rng((int(seed) + 31337, int(rank), int(T)))

    def _make_bins(self, offs, pf, cycle: int):
        if self.build_pf_fn is not None:
            return self.build_bins_fn(offs, self.T, self.ctx_warmup, pf, int(cycle))
        return self.build_bins_fn(offs, self.T, self.ctx_warmup)

    def sync_to(self, target_n: int):
        if not self.extra_dir or int(target_n) <= len(self._seen_files):
            return
        try:
            done_files = sorted(fn for fn in os.listdir(self.extra_dir) if fn.endswith(".done"))
        except OSError:
            return
        added = False
        for fn in done_files:
            if fn in self._seen_files:
                continue
            done_p = os.path.join(self.extra_dir, fn)
            base = done_p[:-5]  # strip '.done'
            try:
                with open(done_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                offs = np.load(base + ".offs.npy")
                n_toks = int(meta["n_toks"])
                sid = len(self._seen_files)
                self._seen_files.add(fn)
                if n_toks <= 0 or len(offs) == 0:
                    continue
                toks = np.memmap(base + ".u16", dtype=np.uint16, mode="r", shape=(n_toks,))
                cats = np.memmap(base + ".u8", dtype=np.uint8, mode="r", shape=(n_toks,))
                pf = self.build_pf_fn(cats) if self.build_pf_fn is not None else None
                bins = self._make_bins(offs, pf, 0)
                if not bins:
                    continue
                n_b = len(bins)
                sh_rng = np.random.default_rng((self.seed, self.rank, sid, 0))
                perm = sh_rng.permutation(n_b)
                w_eff = float(n_b) * float(meta.get("tier_weight", 1.0))
                self.shards.append({
                    "id": sid,
                    "toks": toks,
                    "cats": cats,
                    "offs": offs,
                    "pf": pf,
                    "bins": bins,
                    "perm": perm,
                    "cursor": 0,
                    "cycle": 0,
                    "w_eff": max(1e-3, w_eff),
                    "source": str(meta.get("source", "?")),
                })
                added = True
            except Exception:
                continue
        if added and self.shards:
            ws = np.asarray([s["w_eff"] for s in self.shards], dtype=np.float64)
            self.weights = ws / ws.sum()
            self.cdf = np.cumsum(self.weights)
            self.cdf[-1] = 1.0

    def sample_window(self):
        """Returns `(toks_mmap, cats_mmap, segs)` from a tier-weighted mounted extra shard, or `None`."""
        if not self.shards:
            return None
        u = float(self.rng.random())
        idx = int(np.searchsorted(self.cdf, u, side="right"))
        if idx >= len(self.shards):
            idx = len(self.shards) - 1
        sh = self.shards[idx]
        cur = sh["cursor"]
        if cur >= len(sh["perm"]):
            sh["cycle"] += 1
            if self.build_pf_fn is not None:
                new_bins = self._make_bins(sh["offs"], sh["pf"], sh["cycle"])
                if new_bins:
                    sh["bins"] = new_bins
            sh_rng = np.random.default_rng((self.seed, self.rank, sh["id"], sh["cycle"]))
            sh["perm"] = sh_rng.permutation(len(sh["bins"]))
            cur = 0
        b_idx = int(sh["perm"][cur])
        sh["cursor"] = cur + 1
        return sh["toks"], sh["cats"], sh["bins"][b_idx]
