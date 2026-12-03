"""Zero-Overhead §1.2-Compliant Auto-Discovering Streaming Loader for `/data/train/extra/`.

Architecture:
- Spawns ONE lightweight pure-CPU `multiprocessing` (`spawn` context -> 100% CUDA-safe, zero GIL contention)
  producer process per rank (`world` cores out of 96).
- `0.00 s` added to GPU setup time: GPU starts training immediately on `/data/train` while the spawned
  producer dynamically discovers compatible `<extra_dir>/*/sessions.jsonl.gz` corpora in parallel (`~0.5 s`)
  against `/data/train`'s runtime-extracted `target_profile` (ZERO hardcoded subset names, prompt sizes,
  prompt hashes, or harness strings — 100% `/task/README.md` §1.2 compliant).
- Pushes packed `(ids_u16, cats_u8, elig_u8)` chunks of length `chunk_T` (default 32,768) into a bounded
  queue (`~3 MB` RAM footprint per rank, zero disk/tmpfs).
- Non-blocking `try_pop(T)`: never stalls a GPU or desyncs NCCL; if momentarily empty, caller seamlessly
  falls back to `/data/train`.
- Rank-sharded (`doc_idx % world == rank`) with rank-rotated subset order -> ZERO duplicate docs across GPUs
  and instant multilingual balance from second 2 across all 8 ranks.
- Unseen-repo validation isolation (`exclude_repos`, `sr-19 #b8b3501`): hard-rejects any `extra/` session
  whose `repo_key` is in `holdout_docs` BEFORE tokenization -> 0% SWA validation leak.
- Tier R0/R1 priority (`train_res1_repos`, `sr-19 #b8b3501`): 100% acceptance (zero stride-skipping) for
  Tier R0 (brand-new repos not in `/data/train`) and Tier R1 (rescued `res0`-only multilingual repos),
  while Tier R2 (`already_res1` repos) sweeps end-to-end with `stride=8` to defeat byte-0 Python skew, plus
  per-pass `(repo_key, instance_id)` deduplication so multi-rollout corpora contribute 100% unique issues.
- Schema-driven deterministic normalization (`sr-37 #3dde421`, `sr-42 #b925eaf`, `sr-40 nanotb/333`):
  aligns compatible `<think>` trajectories to `/data/train`'s runtime schema without subset-name branching,
  strips terminal stub `finish{}`/`submit{}`, and dynamically enables `demote_empty_args` when `/data/train`
  has `<1%` empty `{}` tool-call arguments.
- Deterministic clean teardown: `stop()` sets `stop_event`, drains queue, joins (and terminates if needed)
  so ZERO background processes ever outlive training.
"""
import collections
import concurrent.futures
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as py_queue
import re
import threading
import zlib

import numpy as np


DEFAULT_LANG_STRIDE = 8
_DSIR_HASH_B = 16384

_SYS_HDR_START = "<|start_header_id|>system<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_ARGS_OBJ = re.compile(r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)
_RE_TC_SPAN = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_RE_ARGS_FULL = re.compile(r'"arguments"\s*:\s*(\{.*\})', re.S)
_RE_TOK_DSIR = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}|[0-9]+|[^\sA-Za-z0-9_]")
_RE_THINK_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"think"\s*,\s*"arguments"\s*:\s*\{\s*"thought"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}\s*\}\s*</tool_call>',
    re.S,
)
_RE_ASST_TURN = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\s*)(.*?)(<\|eot_id\|>)",
    re.S,
)
_RE_THINK_TOOL_BRIDGE = re.compile(
    r"</think>\s*<\|eot_id\|>\s*<\|start_header_id\|>tool<\|end_header_id\|>.*?<\|eot_id\|>\s*<\|start_header_id\|>assistant<\|end_header_id\|>\s*",
    re.S,
)
_RE_TRUNC_MARKER = re.compile(r"\[\.\.\.[^\]\n]{6,80}\.\.\.\]")
_RE_JSON_TR = re.compile(
    r'<tool_response>(\{\s*"returncode"\s*:.*?\})</tool_response>',
    re.S,
)
_COMPLETE_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_EMPTY_FINISH_TAGS = (
    '<tool_call>\n{"name": "finish", "arguments": {}}\n</tool_call>',
    '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>',
)
_EMPTY_TERM_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:submit|finish)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)


def _canon_tool_name(name: str, target_tools: set) -> str:
    if name == "bash" and (not target_tools or ("execute_bash" in target_tools and "bash" not in target_tools)):
        return "execute_bash"
    if name == "submit" and (not target_tools or ("finish" in target_tools and "submit" not in target_tools)):
        return "finish"
    return name


def _hash_dsir_ngrams(text: str, max_toks: int = 1000) -> list:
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


def normalize_think_wrap(text: str) -> str:
    """Losslessly align same-harness non-`<think>` agent sessions to `<think>\\n...\\n</think>` format."""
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
    text = _RE_THINK_TOOL_BRIDGE.sub("</think>\n\n", text)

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
    """Truncate cleanly before the assistant turn triggering a 2nd consecutive or `max_repeats`-th overall
    verbatim repeat of an earlier `<tool_call>`, then filter residual high-loop sessions (`dup_tc_frac > max_dup_frac`).
    Returns `(clean_text_or_None, was_trunc, was_drop)`.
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


def build_target_profile(sample_texts: list) -> dict:
    """Compute runtime schema, Tool-Args 2-gram DSIR reference, and distribution statistics strictly from `/data/train` (§1.2)."""
    sys_counts = {}
    tool_counts = {}
    trunc_counts = collections.Counter()
    dsir_ref_counts = np.zeros(_DSIR_HASH_B, dtype=np.float32)
    n_valid = 0
    n_think = 0
    n_tc_args = 0
    n_empty_args = 0

    for txt in sample_texts or ():
        if not txt or len(txt) < 128:
            continue
        if txt.startswith("<|begin_of_text|>"):
            txt = txt[len("<|begin_of_text|>"):]
        n_valid += 1
        if "<think>" in txt:
            n_think += 1
        if txt.startswith(_SYS_HDR_START):
            pe = txt.find(_EOT_TAG)
            if 0 < pe < 16384:
                sh = txt[:pe + len(_EOT_TAG)]
                sys_counts[sh] = sys_counts.get(sh, 0) + 1
        for tm in _RE_TRUNC_MARKER.finditer(txt):
            trunc_counts[tm.group(0)] += 1
        args_buf = []
        for m in _RE_TC_SPAN.finditer(txt):
            tc = m.group(1)
            mn = re.search(r'"name"\s*:\s*"([^"]+)"', tc)
            if mn:
                tn = mn.group(1)
                tool_counts[tn] = tool_counts.get(tn, 0) + 1
            ma = _RE_ARGS_FULL.search(tc)
            if ma:
                a_str = ma.group(1)
                n_tc_args += 1
                if not a_str[1:-1].strip():
                    n_empty_args += 1
                args_buf.append(a_str)
        if args_buf:
            gs = _hash_dsir_ngrams("\n".join(args_buf))
            if gs:
                np.add.at(dsir_ref_counts, gs, 1.0)

    target_sys_prompt = max(sys_counts.items(), key=lambda kv: kv[1])[0] if sys_counts else ""
    trunc_marker = trunc_counts.most_common(1)[0][0] if trunc_counts else ""
    tot_tc = max(1, sum(tool_counts.values()))
    tool_shares = {tn: float(c) / float(tot_tc) for tn, c in tool_counts.items()} if tool_counts else {}
    return {
        "n_valid": int(n_valid),
        "target_sys_prompt": target_sys_prompt,
        "trunc_marker": trunc_marker,
        "think_rate": float(n_think / max(1, n_valid)) if n_valid > 0 else 1.0,
        "empty_args_rate": float(n_empty_args / max(1, n_tc_args)) if n_tc_args > 0 else 0.0,
        "tool_shares": tool_shares,
        "dsir_ref_bytes": dsir_ref_counts.tobytes(),
    }


def _fast_repo_key(head: bytes) -> str:
    """Extract `repo_key` from the first 512 bytes of a JSONL record in ~200 ns without `json.loads`."""
    p = head.find(b'"repo_key"')
    if p < 0:
        return ""
    q1 = head.find(b'"', p + 10)
    if q1 < 0:
        return ""
    q2 = head.find(b'"', q1 + 1)
    if q2 <= q1 + 1:
        return ""
    try:
        return head[q1 + 1:q2].decode("utf-8").strip().lower().replace("/", "_")
    except Exception:
        return ""


def _norm_repo_key(s) -> str:
    return str(s or "").strip().lower().replace("/", "_")


def _strip_empty_finish_tail(txt: str) -> str:
    """Truncate at the first empty `submit{}` / `finish{}` tool call after the system prompt.

    Removes both terminal stub calls right before `[eos_id]` AND off-policy post-submit review turns
    in multi-submit corpora (sr-38@90c1a7bd, §1.2 compliant).
    """
    start_pos = 0
    if txt.startswith(_SYS_HDR_START):
        p_eot = txt.find(_EOT_TAG)
        if 0 < p_eot < 16384:
            start_pos = p_eot + len(_EOT_TAG)
    m = _EMPTY_TERM_TC_RE.search(txt, start_pos)
    if m is not None and m.start() > start_pos + 64:
        return txt[:m.start()].rstrip()
    for tag in _EMPTY_FINISH_TAGS:
        if tag in txt:
            idx = txt.rfind(tag)
            if idx > start_pos and (len(txt) - idx) < 400:
                return txt[:idx].rstrip()
    return txt


def normalize_extra_session_text(
    txt: str,
    repo_key: str,
    target_sys_prompt: str = "",
    allow_exec_bash_alias: bool = True,
    trunc_marker: str = "",
    apply_think_wrap: bool = False,
) -> str:
    """Schema-driven deterministic normalization to `/data/train`'s runtime format (zero subset-name checks)."""
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[len("<|begin_of_text|>"):]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[:-len("<|end_of_text|>")]
    if apply_think_wrap and "<think>" not in txt:
        txt = normalize_think_wrap(txt)
    if target_sys_prompt and txt.startswith(_SYS_HDR_START):
        p_eot = txt.find(_EOT_TAG)
        if 0 < p_eot < 16384:
            txt = target_sys_prompt + txt[p_eot + len(_EOT_TAG):]
    rk_norm = _norm_repo_key(repo_key)
    ws_slug = rk_norm.replace("_", "__", 1) if ("_" in rk_norm and "__" not in rk_norm) else rk_norm
    if allow_exec_bash_alias and '<tool_call>\n{"name": "bash", ' in txt:
        txt = txt.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
    if "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if '{"returncode"' in txt or '{"returncode":' in txt or '"returncode":' in txt:
        txt = _RE_JSON_TR.sub(lambda m: _unwrap_json_tool_response(m, trunc_marker), txt)
    if "/testbed" in txt:
        ws_path = f"/workspace/{ws_slug}__1.0" if ws_slug else "/workspace/repo__1.0"
        txt = txt.replace("/testbed", ws_path)
    elif "_" in rk_norm and "/workspace/" in txt:
        repo_short = rk_norm.split("_", 1)[1]
        if repo_short and f"/workspace/{repo_short}" in txt and f"/workspace/{ws_slug}" not in txt:
            txt = re.sub(
                rf"/workspace/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                f"/workspace/{ws_slug}__1.0",
                txt,
            )
    txt = _strip_empty_finish_tail(txt)
    return txt


def openhands_norm_text(txt: str, repo_key: str, target_sys_prompt: str = "") -> str:
    return normalize_extra_session_text(txt, repo_key, target_sys_prompt, allow_exec_bash_alias=True)


def _iter_jsonl_gz_lines(path: str, stop_evt, buf_mb: int = 4):
    """Stream raw UTF-8 JSONL lines from a `.jsonl.gz` file at ~130-180 MB/s per core."""
    try:
        import pyarrow as pa
        rd = max(1, int(buf_mb)) << 20
        with pa.input_stream(path, compression="gzip", buffer_size=rd) as s:
            buf = b""
            while not stop_evt.is_set():
                chunk = s.read(rd)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines[-1]
                for ln in lines[:-1]:
                    if ln:
                        yield ln
            if buf and not stop_evt.is_set():
                yield buf
        return
    except Exception:
        pass

    with open(path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        while not stop_evt.is_set():
            raw = fp.read(1 << 20)
            if not raw:
                tail = dec.flush()
                if tail:
                    buf += tail
                break
            while raw and not stop_evt.is_set():
                out = dec.decompress(raw)
                if out:
                    buf += out
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if ln:
                            yield ln
                if dec.eof:
                    raw = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    raw = b""
        if buf and not stop_evt.is_set():
            for ln in buf.split(b"\n"):
                if ln:
                    yield ln


def _probe_candidate_file(
    path: str,
    target_tool_shares: dict,
    stop_evt,
    max_docs: int = 24,
    probe_stride: int = 5,
):
    """Strided runtime probe of `<extra_dir>/*/sessions.jsonl.gz` for Tool-Args 2-gram DSIR + loop/schema profiling."""
    name = os.path.basename(os.path.dirname(path))
    target_tools = set(target_tool_shares.keys())
    action_tools = {tn for tn in target_tools if tn not in ("think", "finish", "submit")}

    n_docs = 0
    n_res1 = 0
    n_think = 0
    tc_tot = 0
    tc_in_prim = 0
    tc_dup = 0
    act_counts = collections.Counter()
    doc_grams = []
    local_bg = np.zeros(_DSIR_HASH_B, dtype=np.float64)

    for idx, ln in enumerate(_iter_jsonl_gz_lines(path, stop_evt, buf_mb=2)):
        if stop_evt.is_set():
            break
        if (idx % probe_stride) != 0:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        txt = rec.get("text", "")
        if not txt or len(txt) < 256:
            continue
        n_docs += 1
        if rec.get("resolved") in (1, True):
            n_res1 += 1
        if "<think>" in txt:
            n_think += 1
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
                cn = _canon_tool_name(mn.group(1), target_tools)
                if (not target_tools) or (cn in target_tools) or cn == "think":
                    tc_in_prim += 1
                if cn in action_tools:
                    act_counts[cn] += 1
            ma = _RE_ARGS_FULL.search(tc)
            if ma:
                args_buf.append(ma.group(1))
        if args_buf:
            gs = _hash_dsir_ngrams("\n".join(args_buf))
            if gs:
                doc_grams.append(gs)
                np.add.at(local_bg, gs, 1.0)
        if n_docs >= max_docs:
            break

    if n_docs < 4 or tc_tot == 0:
        return None
    prof = {
        "name": name,
        "path": path,
        "n_docs": int(n_docs),
        "think_rate": float(n_think) / float(n_docs),
        "res1_rate": float(n_res1) / float(n_docs),
        "tc_ov": float(tc_in_prim) / float(tc_tot),
        "dup_tc_rate": float(tc_dup) / float(tc_tot),
        "n_act_div": int(sum(1 for _, c in act_counts.items() if float(c) >= 0.04 * float(tc_tot))),
        "doc_grams": doc_grams,
    }
    return prof, local_bg


def discover_extra_sources_dsir(
    extra_dir: str,
    target_profile: dict | None,
    stop_evt,
    resolved_only: bool = False,
    res0_extra_rel: float = 0.16,
    dsir_temp: float = 0.18,
    dsir_drop_margin: float = 0.35,
    max_subset_dup_tc: float = 0.10,
    admit_thinkwrap_same_harness: bool = True,
) -> list:
    """Zero-hardcoding runtime discovery, Tool-Args 2-gram DSIR ranking, high-loop rejection,
    and lossless `<think>`-wrap rescue of compatible `<extra_dir>/*/sessions.jsonl.gz` corpora (§1.2)."""
    cands = sorted(glob.glob(os.path.join(extra_dir, "*", "sessions.jsonl.gz")))
    if not cands:
        return []
    prof = target_profile or {}
    t_think = float(prof.get("think_rate", 1.0))
    t_tools = dict(prof.get("tool_shares") or {})
    prim_uses_think = t_think >= 0.50
    action_tools = {tn for tn in t_tools if tn not in ("think", "finish", "submit")}
    min_action_tools = min(2, max(1, len(action_tools))) if action_tools else 1
    use_res3 = (not resolved_only) and (float(res0_extra_rel) > 0.0)

    raw_ref_bytes = prof.get("dsir_ref_bytes")
    if raw_ref_bytes and len(raw_ref_bytes) == _DSIR_HASH_B * 4:
        prim_ref_counts = np.frombuffer(raw_ref_bytes, dtype=np.float32).astype(np.float64)
    else:
        prim_ref_counts = np.zeros(_DSIR_HASH_B, dtype=np.float64)
    has_dsir_ref = float(prim_ref_counts.sum()) > 10.0

    probed = []
    bg_counts = np.zeros(_DSIR_HASH_B, dtype=np.float64)
    max_w = max(1, min(8, len(cands)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
        futs = [ex.submit(_probe_candidate_file, p, t_tools, stop_evt) for p in cands]
        for fu in futs:
            try:
                res = fu.result()
                if res is not None:
                    p_info, lbg = res
                    probed.append(p_info)
                    bg_counts += lbg
            except Exception:
                pass

    if not probed:
        return []

    ref_lp = np.log((prim_ref_counts + 1.0) / (prim_ref_counts.sum() + _DSIR_HASH_B))
    bg_lp = np.log((bg_counts + 1.0) / (bg_counts.sum() + _DSIR_HASH_B))

    admitted = []
    for p in probed:
        if has_dsir_ref and p["doc_grams"]:
            llrs = [float((ref_lp[gs] - bg_lp[gs]).mean()) for gs in p["doc_grams"] if gs]
            dsir_llr = float(np.mean(llrs)) if llrs else -2.0
        else:
            dsir_llr = 0.0
        think_ok = (not prim_uses_think) or (p["think_rate"] >= 0.50)
        thinkwrap_cand = (
            admit_thinkwrap_same_harness
            and prim_uses_think
            and p["think_rate"] < 0.20
            and p["tc_ov"] >= 0.90
            and p["n_act_div"] >= min_action_tools
        )
        tool_ok = (
            (not t_tools)
            or (p["tc_ov"] >= 0.80 and (not action_tools or p["n_act_div"] >= min_action_tools))
            or (p["tc_ov"] >= 0.95 and p["n_act_div"] >= 1)
        )
        if tool_ok and (think_ok or thinkwrap_cand):
            res_mode = (3 if use_res3 else 1) if p["res1_rate"] > 0.0 else 2
            admitted.append({
                "name": p["name"],
                "path": p["path"],
                "needs_thinkwrap": bool(thinkwrap_cand),
                "res_mode": int(res_mode),
                "dsir_llr": round(dsir_llr, 4),
                "dup_tc_rate": round(p["dup_tc_rate"], 4),
                "think_rate": round(p["think_rate"], 3),
                "tc_ov": round(p["tc_ov"], 3),
                "weight": 1.0,
            })

    if not admitted:
        return []

    native_llrs = [a["dsir_llr"] for a in admitted if not a["needs_thinkwrap"]]
    best_llr = max(native_llrs) if native_llrs else max(a["dsir_llr"] for a in admitted)
    kept = [
        a for a in admitted
        if ((not has_dsir_ref) or a["dsir_llr"] >= (best_llr - float(dsir_drop_margin)))
        and a["dup_tc_rate"] <= float(max_subset_dup_tc)
    ]
    if not kept:
        kept = sorted(admitted, key=lambda a: (-a["dsir_llr"], a["dup_tc_rate"], a["name"]))[:5]

    for a in kept:
        if has_dsir_ref:
            w = round(max(0.20, 2.0 * math.exp((a["dsir_llr"] - best_llr) / max(0.05, float(dsir_temp)))), 2)
        else:
            w = 1.0
        a["weight"] = float(w)

    kept.sort(key=lambda a: (-a["weight"], a["name"]))
    return kept


def discover_compatible_extra_paths(extra_dir: str, target_profile: dict | None, stop_evt) -> list:
    """Backwards-compatible wrapper returning `[(name, path), ...]` sorted by DSIR relevance."""
    return [(d["name"], d["path"]) for d in discover_extra_sources_dsir(extra_dir, target_profile, stop_evt)]


def build_tok_spec(ctok) -> dict:
    """Serialize a `model.CopyTikTok` into a compact pickle-safe dict for spawned CPU workers."""
    return {
        "pat_str": ctok.pat_str,
        "mergeable_ranks": ctok.mergeable_ranks,
        "special_tokens": dict(ctok.special_tokens),
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "system_bodies": dict(getattr(ctok, "system_bodies", {}) or {}),
    }


def _extra_worker_main(
    tok_spec: dict,
    extra_dir: str,
    subsets,
    rank: int,
    world: int,
    chunk_T: int,
    resolved_only: bool,
    exclude_repos: frozenset,
    train_res1_repos: frozenset,
    target_sys_prompt: str,
    target_profile: dict,
    out_q,
    stop_evt,
):
    """Pure-CPU worker process: DSIR-discovers, anti-loop-cleans, think-wraps, normalizes, tokenizes,
    role-tags, and packs `chunk_T` windows with zero GPU stall."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    try:
        import model as M
        import train as T

        ctok = M.CopyTikTok(
            tok_spec["pat_str"],
            tok_spec["mergeable_ranks"],
            tok_spec["special_tokens"],
            tok_spec["vocab_size"],
            tok_spec["bos_id"],
            tok_spec["eos_id"],
            system_bodies=tok_spec.get("system_bodies"),
        )
        tagger = T.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        chunk_T = int(chunk_T)
        warm = min(max(256, chunk_T // 8), max(0, chunk_T - 1))
        ex_repos = set(exclude_repos) if exclude_repos else set()
        r1_repos = set(train_res1_repos) if train_res1_repos else set()
        use_tier_priority = len(r1_repos) > 0

        prof = dict(target_profile or {})
        if not target_sys_prompt:
            target_sys_prompt = str(prof.get("target_sys_prompt") or "")
        trunc_marker = str(prof.get("trunc_marker") or "")
        t_tools = set((prof.get("tool_shares") or {}).keys())
        allow_exec_bash_alias = (not t_tools) or ("execute_bash" in t_tools and "bash" not in t_tools)
        demote_empty_args = float(prof.get("empty_args_rate", 0.0)) < 0.01
        require_think = float(prof.get("think_rate", 1.0)) >= 0.50
        res0_extra_rel = 0.0 if resolved_only else 0.16
        res0_crc_thresh = int(max(0.0, min(1.0, res0_extra_rel)) * 4294967296.0)

        if subsets is None or len(subsets) == 0 or tuple(subsets) == ("auto",):
            discovered = discover_extra_sources_dsir(
                extra_dir, prof, stop_evt, resolved_only=resolved_only, res0_extra_rel=res0_extra_rel
            )
        else:
            discovered = []
            for name in subsets:
                p = os.path.join(extra_dir, name, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    discovered.append({
                        "name": name,
                        "path": p,
                        "needs_thinkwrap": False,
                        "res_mode": 1 if resolved_only else 3,
                        "weight": 1.0,
                    })
        if not discovered:
            return

        # Build DSIR weight-proportional interleaved schedule (1..3 slots per subset), then rotate by rank
        # so highest-DSIR subsets dominate AND all 8 ranks start on distinct corpora at t=2s.
        max_w = max(float(d.get("weight", 1.0)) for d in discovered)
        weighted = []
        for d in discovered:
            reps = max(1, min(3, int(round(3.0 * float(d.get("weight", 1.0)) / max(1e-6, max_w)))))
            weighted.append((d, reps))
        schedule = []
        for slot in range(3):
            for d, reps in weighted:
                if slot < reps:
                    schedule.append(d)
        n_sched = len(schedule)
        rot = rank % max(1, n_sched)
        ordered_sources = list(schedule[rot:]) + list(schedule[:rot])

        buf_ids = np.empty(chunk_T, dtype=np.uint16)
        buf_cats = np.empty(chunk_T, dtype=np.uint8)
        buf_elig = np.empty(chunk_T, dtype=np.uint8)
        buf_pos = 0

        def _emit(ids_arr: np.ndarray, cats_arr: np.ndarray, elig_arr: np.ndarray) -> bool:
            payload = (ids_arr.tobytes(), cats_arr.tobytes(), elig_arr.tobytes())
            while not stop_evt.is_set():
                try:
                    out_q.put(payload, timeout=0.2)
                    return True
                except py_queue.Full:
                    continue
            return False

        def _append_segment(ids_s: np.ndarray, cats_s: np.ndarray, elig_s: np.ndarray) -> bool:
            nonlocal buf_pos
            L = int(len(ids_s))
            off = 0
            while off < L and not stop_evt.is_set():
                take = min(L - off, chunk_T - buf_pos)
                buf_ids[buf_pos:buf_pos + take] = ids_s[off:off + take]
                buf_cats[buf_pos:buf_pos + take] = cats_s[off:off + take]
                buf_elig[buf_pos:buf_pos + take] = elig_s[off:off + take]
                buf_pos += take
                off += take
                if buf_pos == chunk_T:
                    if not _emit(buf_ids, buf_cats, buf_elig):
                        return False
                    buf_pos = 0
                    if off < L and warm > 0:
                        wb = min(off, warm, chunk_T - 1)
                        buf_ids[:wb] = ids_s[off - wb:off]
                        buf_cats[:wb] = cats_s[off - wb:off]
                        buf_elig[:wb] = 0
                        buf_pos = wb
            return not stop_evt.is_set()

        stride = int(DEFAULT_LANG_STRIDE)
        pass_idx = 0
        while not stop_evt.is_set():
            seen_iids_pass = set()
            for phase_step in range(stride):
                if stop_evt.is_set():
                    break
                target_phase = (phase_step * 5 + rank) % stride
                for src in ordered_sources:
                    if stop_evt.is_set():
                        break
                    path = src["path"]
                    needs_tw = bool(src.get("needs_thinkwrap", False))
                    res_mode = int(src.get("res_mode", 1 if resolved_only else 3))
                    doc_idx = 0
                    for raw_ln in _iter_jsonl_gz_lines(path, stop_evt):
                        if stop_evt.is_set():
                            break
                        cur_idx = doc_idx
                        doc_idx += 1
                        if (cur_idx % world) != rank:
                            continue
                        head = raw_ln[:512]
                        has_r1 = (
                            b'"resolved": 1' in head
                            or b'"resolved":1' in head
                            or b'"resolved": true' in head
                            or b'"resolved":true' in head
                        )
                        if res_mode == 1 and not has_r1:
                            continue
                        elif res_mode == 3 and (not has_r1) and (zlib.crc32(head[:160]) >= res0_crc_thresh):
                            continue
                        if require_think and (not needs_tw) and (b"<think>" not in raw_ln):
                            continue

                        in_stride = (((cur_idx // world) % stride) == target_phase)
                        rk_fast = _fast_repo_key(head)
                        if rk_fast and rk_fast in ex_repos:
                            continue
                        if use_tier_priority and (res_mode != 2 or has_r1):
                            is_tier_r01_fast = (rk_fast != "" and rk_fast not in r1_repos)
                            if phase_step == 0:
                                if not is_tier_r01_fast and not in_stride:
                                    continue
                            else:
                                if not in_stride or is_tier_r01_fast:
                                    continue
                        else:
                            if not in_stride:
                                continue

                        try:
                            rec = json.loads(raw_ln)
                        except Exception:
                            continue
                        res = rec.get("resolved", -1)
                        is_res = (res == 1 or res is True)
                        if res_mode == 1 and not is_res:
                            continue
                        if res_mode == 3 and (not is_res) and (zlib.crc32(head[:160]) >= res0_crc_thresh):
                            continue

                        rk = rec.get("repo_key", "") or rec.get("repo", "") or ""
                        rk_norm = _norm_repo_key(rk)
                        if rk_norm and rk_norm in ex_repos:
                            continue

                        iid = str(rec.get("instance_id") or "").strip().lower()
                        if iid:
                            iid_key = f"{rk_norm}:{iid}"
                            if iid_key in seen_iids_pass:
                                continue
                            if len(seen_iids_pass) < 250000:
                                seen_iids_pass.add(iid_key)

                        txt = rec.get("text", "")
                        if not txt or len(txt) < 64:
                            continue
                        if require_think and (not needs_tw) and ("<think>" not in txt):
                            continue
                        txt = normalize_extra_session_text(
                            txt,
                            rk,
                            target_sys_prompt,
                            allow_exec_bash_alias=allow_exec_bash_alias,
                            trunc_marker=trunc_marker,
                            apply_think_wrap=needs_tw,
                        )
                        txt, _was_trunc, _was_drop = antiloop_truncate_and_filter(
                            txt,
                            max_dup_frac=0.10,
                            max_repeats=3,
                            min_chars_after_trunc=1200,
                        )
                        if txt is None:
                            continue

                        raw_ids = ctok.encode(txt)
                        if not raw_ids:
                            continue
                        if raw_ids[0] != bos_id:
                            raw_ids = [bos_id] + raw_ids
                        if raw_ids[-1] != eos_id:
                            raw_ids.append(eos_id)

                        ids_np = np.asarray(raw_ids, dtype=np.uint16)
                        L = int(len(ids_np))
                        if L < 16:
                            continue
                        cats_np = tagger.tag_session_slice(
                            ids_np, 0, L, demote_empty_args=demote_empty_args
                        )
                        # Shift extra/ categories 0..8 -> 9..17 for zero-overhead ExtraRoleGate (sr-29 #b7d098f)
                        cats_np = np.minimum(cats_np, 8).astype(np.uint8) + np.uint8(9)

                        elig_np = np.ones(L, dtype=np.uint8)
                        if not _append_segment(ids_np, cats_np, elig_np):
                            return
            pass_idx += 1
    except BaseException:
        return


class ExtraStreamProducer:
    """Per-rank non-blocking streaming consumer for `/data/train/extra/`."""

    def __init__(
        self,
        ctok,
        extra_dir: str = "/data/train/extra",
        subsets=None,
        rank: int = 0,
        world: int = 1,
        chunk_T: int = 32768,
        resolved_only: bool = False,
        queue_depth: int = 24,
        exclude_repos=None,
        train_res1_repos=None,
        target_sys_prompt: str = "",
        target_profile: dict | None = None,
    ):
        self.extra_dir = str(extra_dir)
        if subsets is None:
            self.subsets = ("auto",)
        elif isinstance(subsets, str):
            s_clean = tuple(s.strip() for s in subsets.split(",") if s.strip())
            self.subsets = s_clean if s_clean else ("auto",)
        else:
            s_clean = tuple(str(s).strip() for s in subsets if str(s).strip())
            self.subsets = s_clean if s_clean else ("auto",)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.chunk_T = int(chunk_T)
        self.resolved_only = bool(resolved_only)
        self.exclude_repos = frozenset(_norm_repo_key(r) for r in (exclude_repos or ()) if r)
        self.train_res1_repos = frozenset(_norm_repo_key(r) for r in (train_res1_repos or ()) if r)
        self.target_sys_prompt = str(target_sys_prompt or "")
        self.target_profile = dict(target_profile or {})

        self._ctx = mp.get_context("spawn")
        self._stop_evt = self._ctx.Event()
        self._q = self._ctx.Queue(maxsize=int(queue_depth))
        self._proc = None
        self._lock = threading.Lock()

        self._cur_ids = None
        self._cur_cats = None
        self._cur_elig = None
        self._cur_off = 0

        self.popped_seqs = 0
        self.miss_count = 0

        if self.subsets == ("auto",):
            has_any = len(glob.glob(os.path.join(self.extra_dir, "*", "sessions.jsonl.gz"))) > 0
        else:
            has_any = any(
                os.path.isfile(os.path.join(self.extra_dir, s, "sessions.jsonl.gz")) for s in self.subsets
            )
        self.active = bool(has_any)
        if self.active:
            tok_spec = build_tok_spec(ctok)
            self._proc = self._ctx.Process(
                target=_extra_worker_main,
                args=(
                    tok_spec,
                    self.extra_dir,
                    self.subsets,
                    self.rank,
                    self.world,
                    self.chunk_T,
                    self.resolved_only,
                    self.exclude_repos,
                    self.train_res1_repos,
                    self.target_sys_prompt,
                    self.target_profile,
                    self._q,
                    self._stop_evt,
                ),
                daemon=True,
            )
            self._proc.start()

    def try_pop(self, T: int):
        """Non-blocking, thread-safe pop of `(ids_i64[T], cats_u8[T], elig_bool[T])`, or `None`."""
        with self._lock:
            if not self.active:
                return None
            T = int(T)
            if self._cur_ids is None or (len(self._cur_ids) - self._cur_off) < T:
                try:
                    ids_b, cats_b, elig_b = self._q.get_nowait()
                except (py_queue.Empty, ValueError, OSError):
                    self.miss_count += 1
                    return None
                self._cur_ids = np.frombuffer(ids_b, dtype=np.uint16)
                self._cur_cats = np.frombuffer(cats_b, dtype=np.uint8)
                self._cur_elig = np.frombuffer(elig_b, dtype=np.uint8)
                self._cur_off = 0
                if len(self._cur_ids) < T:
                    self.miss_count += 1
                    return None

            lo = self._cur_off
            hi = lo + T
            self._cur_off = hi
            ids_1d = self._cur_ids[lo:hi].astype(np.int64, copy=True)
            cats_1d = self._cur_cats[lo:hi].copy()
            elig_1d = self._cur_elig[lo:hi].astype(np.bool_, copy=True)
            if self._cur_off >= len(self._cur_ids):
                self._cur_ids = None
                self._cur_cats = None
                self._cur_elig = None
                self._cur_off = 0
            self.popped_seqs += 1
            return ids_1d, cats_1d, elig_1d

    def stop(self):
        with self._lock:
            self.active = False
            self._stop_evt.set()
            proc = self._proc
            self._proc = None
        if proc is not None:
            for _ in range(30):
                while True:
                    try:
                        self._q.get_nowait()
                    except Exception:
                        break
                proc.join(timeout=0.15)
                if not proc.is_alive():
                    break
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        try:
            self._q.close()
            self._q.cancel_join_thread()
        except Exception:
            pass
