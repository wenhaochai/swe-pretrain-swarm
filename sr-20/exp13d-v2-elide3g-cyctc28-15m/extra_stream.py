"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, JSON payload keys, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory:
  * With `schema_norm=False`: selects strictly tool-name-identical subsets (matching `/opt/start/data_ref` v1).
  * With `schema_norm=True`: additionally discovers argument-key-set-isomorphic subsets (`frozenset(arguments.keys())`
    bijection to primary tools), aligns non-matching system prompt bodies to the primary split's modal system body
    (preserving 1-token `SystemBodyMacro` compression), and statistically unwraps JSON-dict or constant-header
    `<tool_response>` wrappers inferred purely from primary-vs-subset runtime frequencies.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import gzip
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter, defaultdict, deque

import numpy as np

if "--extra-mp-worker" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_BLOCK_RE = re.compile(r"<tool_response>\n?(.*?)\n?</tool_response>", re.DOTALL)
_SYS_BLOCK_RE = re.compile(
    r"(<\|start_header_id\|>system<\|end_header_id\|>|<\|im_start\|>system\r?\n)(.*?)(<\|eot_id\|>|<\|im_end\|>)",
    re.DOTALL,
)
_DIGIT_NORM_RE = re.compile(r"\d+")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """64-token tile-aligned <eos> tail padding: 0.0 gradient diff, 0 far-field gathers, 0 extra band tiles (sr-49)."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_end = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
            if first_end < T:
                ids[first_end : T : _PAD_STRIDE] = eos_id
            ids[T - 1] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow or C zlib."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    try:
        with open(path, "rb") as fp:
            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            rem_line = b""
            while True:
                chunk = fp.read(1048576)
                if not chunk:
                    tail = dec.flush()
                    if tail:
                        data = rem_line + tail
                        parts = data.split(b"\n")
                        for p in parts[:-1]:
                            yield p + b"\n"
                        rem_line = parts[-1]
                    if rem_line:
                        yield rem_line
                    break
                while chunk:
                    out = dec.decompress(chunk)
                    if out:
                        data = rem_line + out
                        parts = data.split(b"\n")
                        for p in parts[:-1]:
                            yield p + b"\n"
                        rem_line = parts[-1]
                    if dec.eof:
                        unused = dec.unused_data
                        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        chunk = unused
                    else:
                        chunk = b""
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
    tail_lo = max(0, len(txt) - 4096)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 131072)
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


def _strip_trailing_unmapped_tool_turn(txt: str, drop_tools: set) -> str:
    """Strip a terminal assistant turn whose only tool call invokes an unmapped terminal finish stub."""
    if not drop_tools:
        return txt
    tail_lo = max(0, len(txt) - 8192)
    last_m = None
    for m in _TOOL_CALL_BLOCK_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    try:
        obj = json.loads(last_m.group(1))
    except Exception:
        return txt
    if not isinstance(obj, dict) or obj.get("name") not in drop_tools:
        return txt
    search_lo = max(0, last_m.start() - 131072)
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


def _parse_tc_sigs(txt: str) -> list:
    """Return list of `(tool_name, frozenset(args.keys()))` from `<tool_call>` JSON blocks."""
    out = []
    for m in _TOOL_CALL_BLOCK_RE.finditer(txt):
        raw_j = m.group(1)
        try:
            obj = json.loads(raw_j)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        tname = obj.get("name")
        args = obj.get("arguments")
        if isinstance(tname, str) and tname and isinstance(args, dict):
            out.append((tname, frozenset(args.keys())))
    return out


def _inspect_tool_responses(texts: list, max_blocks: int = 160) -> dict:
    """Purely statistical summary of `<tool_response>` formatting across sampled documents."""
    n_tot = 0
    n_json = 0
    str_key_chars = Counter()
    hdr_tmpls = Counter()
    for txt in texts:
        for m in _TOOL_RESP_BLOCK_RE.finditer(txt):
            body = m.group(1)
            n_tot += 1
            bs = body.strip()
            if bs.startswith("{") and bs.endswith("}"):
                try:
                    j = json.loads(bs)
                except Exception:
                    j = None
                if isinstance(j, dict):
                    n_json += 1
                    for k, v in j.items():
                        if isinstance(k, str) and isinstance(v, str) and v:
                            str_key_chars[k] += len(v)
                    if n_tot >= max_blocks:
                        break
                    continue
            nl = body.find("\n")
            if 0 < nl <= 96:
                ln0 = body[:nl].strip()
                if ln0:
                    hdr_tmpls[_DIGIT_NORM_RE.sub("#", ln0)] += 1
            if n_tot >= max_blocks:
                break
        if n_tot >= max_blocks:
            break
    json_rate = n_json / max(1, n_tot)
    main_key = str_key_chars.most_common(1)[0][0] if str_key_chars else None
    if hdr_tmpls and n_tot > 0:
        top_tmpl, top_cnt = hdr_tmpls.most_common(1)[0]
        top_hdr_rate = top_cnt / n_tot
    else:
        top_tmpl, top_hdr_rate = None, 0.0
    return {
        "n_tot": n_tot,
        "json_rate": json_rate,
        "main_json_str_key": main_key,
        "top_hdr_tmpl": top_tmpl,
        "top_hdr_rate": top_hdr_rate,
    }


def normalize_subset_doc(txt: str, norm_spec: dict) -> str:
    """Apply runtime-discovered structural normalization to an `<extra>` session text."""
    if not norm_spec:
        return txt
    drop_tools = norm_spec.get("drop_tools")
    if drop_tools:
        for _ in range(3):
            nxt = _strip_trailing_unmapped_tool_turn(txt, drop_tools)
            if len(nxt) == len(txt):
                break
            txt = nxt
        drop_emp_re = norm_spec.get("drop_empty_tc_re")
        if drop_emp_re is not None:
            txt = drop_emp_re.sub("", txt)
    if norm_spec.get("align_sys_body") and norm_spec.get("prim_sys_body"):
        prim_sys = norm_spec["prim_sys_body"]
        m_sys = _SYS_BLOCK_RE.search(txt, 0, min(len(txt), 32768))
        if m_sys is not None and m_sys.group(2) != prim_sys:
            txt = (
                txt[: m_sys.start()]
                + m_sys.group(1)
                + prim_sys
                + m_sys.group(3)
                + txt[m_sys.end() :]
            )
    renames_re = norm_spec.get("tool_renames_re")
    renames_map = norm_spec.get("tool_renames")
    if renames_re is not None and renames_map:
        txt = renames_re.sub(lambda m: f'{m.group(1)}{renames_map[m.group(2)]}"', txt)
    unwrap_key = norm_spec.get("unwrap_tr_json_key")
    strip_hdr_tmpl = norm_spec.get("strip_tr_hdr_tmpl")
    if unwrap_key:
        def _unwrap_tr(m):
            body = m.group(1)
            bs = body.strip()
            if bs.startswith("{") and bs.endswith("}"):
                try:
                    j = json.loads(bs)
                except Exception:
                    j = None
                if isinstance(j, dict):
                    val = j.get(unwrap_key)
                    if isinstance(val, str) and val:
                        return f"<tool_response>\n{val}\n</tool_response>"
                    parts = [v for k, v in j.items() if k != unwrap_key and isinstance(v, str) and v]
                    if parts:
                        return f"<tool_response>\n" + "\n".join(parts) + "\n</tool_response>"
                    return "<tool_response>\n</tool_response>"
            return m.group(0)
        txt = _TOOL_RESP_BLOCK_RE.sub(_unwrap_tr, txt)
    elif strip_hdr_tmpl:
        def _strip_hdr(m):
            body = m.group(1)
            nl = body.find("\n")
            if 0 < nl <= 96:
                ln0 = body[:nl].strip()
                if ln0 and _DIGIT_NORM_RE.sub("#", ln0) == strip_hdr_tmpl:
                    rest = body[nl + 1 :]
                    if rest.startswith("\n"):
                        rest = rest[1:]
                    return f"<tool_response>\n{rest}\n</tool_response>"
            return m.group(0)
        txt = _TOOL_RESP_BLOCK_RE.sub(_strip_hdr, txt)
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    schema_norm: int = 0,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets."""
    schema_norm_mode = int(schema_norm)
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "norm_specs": {},       # sub -> runtime normalization spec (when schema_norm>0)
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
        "schema_norm": schema_norm_mode,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    from concurrent.futures import ThreadPoolExecutor

    sub_targets = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                sub_targets.append((sub, p))
                break

    with ThreadPoolExecutor(max_workers=8) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [
            (sub, gz_path, pool.submit(_sample_gz_lines, gz_path, subset_sample_lines))
            for sub, gz_path in sub_targets
        ]
        prim_raw = prim_fut.result() if prim_fut is not None else []
        sub_samples = [(sub, gz_path, fut.result()) for sub, gz_path, fut in sub_futs]

    prim_tools = set()
    prim_sig_tool_counts = defaultdict(Counter)
    prim_sys_bodies = Counter()
    prim_texts = []
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_raw:
        prim_objs = []
        for raw in prim_raw:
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
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))
                if schema_norm:
                    for tname, sig in _parse_tc_sigs(txt):
                        if len(sig) > 0:
                            prim_sig_tool_counts[sig][tname] += 1
            if schema_norm:
                m_sys = _SYS_BLOCK_RE.search(txt, 0, min(len(txt), 32768))
                if m_sys is not None:
                    prim_sys_bodies[m_sys.group(2)] += 1

    prim_sig_to_tool = {}
    prim_modal_sys_body = None
    prim_tr_stats = {"json_rate": 0.0, "top_hdr_rate": 0.0}
    if schema_norm and prim_res1 > 0:
        for sig, cnts in prim_sig_tool_counts.items():
            tot_c = sum(cnts.values())
            top_t, top_c = cnts.most_common(1)[0]
            if tot_c >= 2 and (top_c / tot_c) >= 0.90:
                prim_sig_to_tool[sig] = top_t
        if prim_sys_bodies:
            top_body, top_bc = prim_sys_bodies.most_common(1)[0]
            if (top_bc / max(1, prim_res1)) >= 0.50:
                prim_modal_sys_body = top_body
        prim_tr_stats = _inspect_tool_responses(prim_texts)

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    for sub, gz_path, lines in sub_samples:
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        iso_nonempty_tot = 0
        iso_nonempty_match = 0
        sub_tool_sigs = defaultdict(Counter)
        sub_sys_mismatch = 0
        sub_sys_total = 0
        sub_texts = []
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
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                sub_texts.append(txt_for_tc)
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
                if schema_norm:
                    for tname, sig in _parse_tc_sigs(txt_for_tc):
                        sub_tool_sigs[tname][sig] += 1
                        if len(sig) > 0:
                            iso_nonempty_tot += 1
                            if tname in prim_tools or sig in prim_sig_to_tool:
                                iso_nonempty_match += 1
                    if prim_modal_sys_body is not None:
                        m_sys = _SYS_BLOCK_RE.search(txt_for_tc, 0, min(len(txt_for_tc), 32768))
                        if m_sys is not None:
                            sub_sys_total += 1
                            if m_sys.group(2) != prim_modal_sys_body:
                                sub_sys_mismatch += 1
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        norm_spec = None
        is_native = bool(not prim_tools or tm_r >= 0.80)
        if not is_native:
            if not schema_norm_mode:
                continue
            if schema_norm_mode >= 2 and tm_r < 0.15:
                continue
            iso_r = iso_nonempty_match / max(1, iso_nonempty_tot) if iso_nonempty_tot > 0 else 0.0
            if iso_r < 0.85:
                continue
            tool_renames = {}
            drop_tools = set()
            for tname, sig_cnts in sub_tool_sigs.items():
                if tname in prim_tools:
                    continue
                nonempty_cnts = Counter({s: c for s, c in sig_cnts.items() if len(s) > 0})
                if nonempty_cnts:
                    top_sig, top_c = nonempty_cnts.most_common(1)[0]
                    tot_ne = sum(nonempty_cnts.values())
                    if (
                        top_sig in prim_sig_to_tool
                        and (top_c / max(1, tot_ne)) >= 0.80
                        and (schema_norm_mode < 2 or prim_sig_to_tool[top_sig] not in sub_tool_sigs)
                    ):
                        tool_renames[tname] = prim_sig_to_tool[top_sig]
                    else:
                        drop_tools.add(tname)
                else:
                    drop_tools.add(tname)
            if not tool_renames:
                continue
            tr_stats = _inspect_tool_responses(sub_texts)
            if schema_norm_mode >= 2 and tr_stats["n_tot"] >= 8 and tr_stats["json_rate"] >= 0.20:
                continue
            unwrap_tr_key = None
            strip_hdr_tmpl = None
            if (
                tr_stats["n_tot"] >= 8
                and tr_stats["json_rate"] >= 0.80
                and prim_tr_stats["json_rate"] < 0.20
                and tr_stats["main_json_str_key"]
            ):
                unwrap_tr_key = tr_stats["main_json_str_key"]
            elif (
                tr_stats["n_tot"] >= 8
                and tr_stats["top_hdr_rate"] >= 0.80
                and prim_tr_stats["top_hdr_rate"] < 0.15
                and tr_stats["top_hdr_tmpl"]
            ):
                strip_hdr_tmpl = tr_stats["top_hdr_tmpl"]
            align_sys = bool(
                schema_norm_mode == 1
                and prim_modal_sys_body is not None
                and sub_sys_total > 0
                and (sub_sys_mismatch / sub_sys_total) >= 0.50
            )
            esc_names = "|".join(re.escape(k) for k in sorted(tool_renames, key=len, reverse=True))
            renames_re = re.compile(rf'(<tool_call>\s*\{{\s*"name"\s*:\s*")({esc_names})"')
            drop_emp_re = None
            if drop_tools:
                esc_drop = "|".join(re.escape(k) for k in sorted(drop_tools, key=len, reverse=True))
                drop_emp_re = re.compile(
                    rf'\s*<tool_call>\s*\{{\s*"name"\s*:\s*"(?:{esc_drop})"\s*,\s*"arguments"\s*:\s*\{{\s*\}}\s*\}}\s*</tool_call>'
                )
            norm_spec = {
                "tool_renames": tool_renames,
                "tool_renames_re": renames_re,
                "drop_tools": drop_tools,
                "drop_empty_tc_re": drop_emp_re,
                "align_sys_body": align_sys,
                "prim_sys_body": prim_modal_sys_body if align_sys else None,
                "unwrap_tr_json_key": unwrap_tr_key,
                "strip_tr_hdr_tmpl": strip_hdr_tmpl,
            }

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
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
            "norm_spec": norm_spec,
            "is_native": is_native,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        qual_mult = (0.60 if c["strip_stub"] else 1.0) * (1.0 if c["is_native"] else 0.75)
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * qual_mult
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


def _elide_dead_obs_1d(
    ids_1d: np.ndarray,
    cats_1d: np.ndarray,
    keep_side: int,
    min_run: int,
    canon_lut: np.ndarray = None,
) -> tuple:
    """Band-safe interior `cat==0` dead-observation elision preserving `keep_side` verbatim tokens on both sides."""
    L = len(ids_1d)
    if L < min_run + 2 or keep_side <= 0:
        return ids_1d, cats_1d
    padded = np.empty(L + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = (cats_1d == 0)
    padded[1] = False
    padded[-2] = False
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if len(edges) < 2:
        return ids_1d, cats_1d
    r0 = edges[0::2]
    r1 = edges[1::2]
    long_m = (r1 - r0) >= min_run
    if not np.any(long_m):
        return ids_1d, cats_1d
    keep = np.ones(L, dtype=np.bool_)
    for a, b in zip(r0[long_m], r1[long_m]):
        lo_cut = int(a) + keep_side
        hi_cut = int(b) - keep_side
        if hi_cut > lo_cut:
            keep[lo_cut:hi_cut] = False
    ids_out = ids_1d[keep]
    cats_out = cats_1d[keep]
    if canon_lut is not None:
        cats_out = _retag_window_copy_1d(ids_out, cats_out, canon_lut, recal_c8=False)
    return ids_out, cats_out


def _retag_window_copy_1d(
    w_ids: np.ndarray,
    w_cats: np.ndarray,
    canon_lut: np.ndarray,
    recal_c8: bool = False,
    sh_id: int = -1,
    pb_lens: np.ndarray = None,
    clean_speckle_c8: bool = False,
) -> np.ndarray:
    """Recalibrate cropped window `cat=7 -> 6` (cropped antecedent) and optional `cat=8 -> 0/3` (cropped consumer)."""
    L = len(w_ids)
    if L < 2 or canon_lut is None:
        return w_cats
    was7 = w_cats == 7
    was8 = (w_cats == 8) if recal_c8 else None
    has7 = bool(np.any(was7))
    has8 = bool(np.any(was8)) if recal_c8 else False
    if not has7 and not has8:
        return w_cats
    out = w_cats.copy()
    if has7:
        out[was7] = 6
    arg_pos = np.flatnonzero((out == 6) | (out == 7))
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        if has8:
            seg = np.cumsum(w_ids == sh_id) if sh_id >= 0 else np.zeros(L, dtype=np.int64)
            has_asst = np.zeros(int(seg[-1]) + 1, dtype=bool)
            asst_m = (out >= 3) & (out <= 7)
            if np.any(asst_m):
                has_asst[seg[asst_m]] = True
            out[was8] = np.where(has_asst[seg[was8]], 3, 0).astype(np.uint8)
        return out
    ids64 = np.asarray(w_ids, dtype=np.int64)
    canon_ids = canon_lut[ids64]
    bg_canon = (canon_ids[:-1] << 20) | canon_ids[1:]
    i_arg = arg_pos - 1
    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]
    first_q = np.full(U, L + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)
    out[arg_pos[first_q[inv_arg] < i_arg]] = 7
    if has8:
        src_tok_mask = np.zeros(L, dtype=bool)
        if clean_speckle_c8 and pb_lens is not None and L >= 3:
            is_arg = (out == 6) | (out == 7)
            in3 = is_arg[:-2] & is_arg[1:-1] & is_arg[2:]
            b3 = pb_lens[ids64[:-2]] + pb_lens[ids64[1:-1]] + pb_lens[ids64[2:]]
            i_arg3 = np.flatnonzero(in3 & (b3 >= 8))
            if len(i_arg3) > 0:
                tg_canon = (canon_ids[:-2] << 40) | (canon_ids[1:-1] << 20) | canon_ids[2:]
                uniq3, inv3 = np.unique(tg_canon[i_arg3], return_inverse=True)
                U3 = len(uniq3)
                last_i3 = np.full(U3, -1, dtype=np.int64)
                np.maximum.at(last_i3, inv3, i_arg3)
                idx3 = np.searchsorted(uniq3, tg_canon)
                hit3 = (idx3 < U3) & (uniq3[np.minimum(idx3, U3 - 1)] == tg_canon)
                q3 = np.flatnonzero(hit3)
                if len(q3) > 0:
                    u3 = idx3[q3]
                    valid_q3 = q3[q3 < last_i3[u3]]
                    src_tok_mask[valid_q3] = True
                    src_tok_mask[valid_q3 + 1] = True
                    src_tok_mask[valid_q3 + 2] = True
        else:
            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)
            if len(q_c) > 0:
                valid_qc = q_c[q_c < last_i_arg[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
        drop8 = was8 & (~src_tok_mask)
        if np.any(drop8):
            seg = np.cumsum(w_ids == sh_id) if sh_id >= 0 else np.zeros(L, dtype=np.int64)
            has_asst = np.zeros(int(seg[-1]) + 1, dtype=bool)
            asst_m = (out >= 3) & (out <= 7)
            if np.any(asst_m):
                has_asst[seg[asst_m]] = True
            out[drop8] = np.where(has_asst[seg[drop8]], 3, 0).astype(np.uint8)
    return out


def _build_ramp_elig_1d(
    T: int,
    is_cont: bool,
    smooth_ramp: bool,
    w_cats: np.ndarray = None,
    ctx_warmup: int = 2048,
    bos_crop_align: bool = False,
) -> np.ndarray:
    """Build CopySafe `elig` mask (`bool` when `smooth_ramp=False`, `uint8` `0..255` when `smooth_ramp=True`)."""
    min_sf = 2 if (is_cont and bos_crop_align) else 0
    if not smooth_ramp:
        w_elig = np.ones(T, dtype=bool)
        if is_cont:
            sf = min(max(min_sf, int(ctx_warmup)), T // 4)
            if sf > 0:
                w_elig[:sf] = False
        return w_elig
    w_elig = np.full(T, 255, dtype=np.uint8)
    if is_cont:
        dead = max(min_sf, min(128, T // 16))
        sf_copy = min(max(min_sf, int(ctx_warmup)), T // 4)
        ramp_hi = min(4096, T // 2)
        if dead > 0:
            w_elig[:dead] = 0
        if ramp_hi > dead:
            span = ramp_hi - dead
            vals = np.rint(np.linspace(64.0, 255.0, span, endpoint=False)).astype(np.uint8)
            w_elig[dead:ramp_hi] = vals
        if w_cats is not None and sf_copy > dead:
            w_elig[dead:sf_copy][w_cats[dead:sf_copy] == 7] = 0
    return w_elig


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
        use_mp: bool = False,
        schema_norm: bool = False,
        smooth_prefix_ramp: bool = False,
        argdense_gamma: float = 0.0,
        argdense_floor: float = 0.02,
        ctx_warmup: int = 2048,
        win_scoped_copy: int = 0,
        bos_crop_align: bool = False,
        clean_speckle_c8: bool = False,
        dead_elide_3g: bool = False,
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
        self.use_mp = bool(use_mp)
        self.schema_norm = int(schema_norm)
        self.smooth_prefix_ramp = bool(smooth_prefix_ramp)
        self.argdense_gamma = float(argdense_gamma)
        self.argdense_floor = max(1e-4, float(argdense_floor))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.win_scoped_copy = int(win_scoped_copy)
        self.bos_crop_align = bool(bos_crop_align)
        self.clean_speckle_c8 = bool(clean_speckle_c8 or dead_elide_3g)
        self.dead_elide_3g = bool(dead_elide_3g)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._norm_specs = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = (
                discovered_info
                if discovered_info is not None
                else auto_discover_subsets(train_dir, schema_norm=self.schema_norm)
            )
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._norm_specs = dict(info.get("norm_specs", {}))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = (
                discovered_info
                if discovered_info is not None
                else auto_discover_subsets(train_dir, schema_norm=self.schema_norm)
            )
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._norm_specs = dict(info.get("norm_specs", {}))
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
        self._not_full_cv = threading.Condition(self._lock)
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._mp_procs = []
        self._mp_tmp_files = []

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
                flags += "N"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        worker_subs = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            worker_subs[i % self._n_workers].append((sub, int(w)))
        buckets = []
        for ws in worker_subs:
            max_w = max((w for _, w in ws), default=0)
            sched_w = []
            for r_w in range(max_w):
                for sub, w in ws:
                    if r_w < w:
                        sched_w.append(sub)
            buckets.append(sched_w)

        if self.use_mp and hasattr(self.ctok, "save") and hasattr(self.tagger, "canon_lut"):
            try:
                _env_td = os.environ.get("TMPDIR", "")
                if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
                    tmp_base = "/dev/shm"
                elif _env_td and os.path.isdir(_env_td) and os.access(_env_td, os.W_OK):
                    tmp_base = _env_td
                else:
                    tmp_base = "/tmp"
                pid = os.getpid()
                tok_path = os.path.join(tmp_base, f"nanotb_extok_{pid}_r{self.rank}.json")
                lut_path = os.path.join(tmp_base, f"nanotb_exlut_{pid}_r{self.rank}.npy")
                self.ctok.save(tok_path)
                np.save(lut_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))
                self._mp_tmp_files.extend([tok_path, lut_path])

                norm_serial = {}
                for sub_k, sp in self._norm_specs.items():
                    norm_serial[sub_k] = {
                        "tool_renames": dict(sp.get("tool_renames") or {}),
                        "drop_tools": sorted(sp.get("drop_tools") or ()),
                        "align_sys_body": bool(sp.get("align_sys_body", False)),
                        "prim_sys_body": sp.get("prim_sys_body"),
                        "unwrap_tr_json_key": sp.get("unwrap_tr_json_key"),
                        "strip_tr_hdr_tmpl": sp.get("strip_tr_hdr_tmpl"),
                    }

                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["NUMEXPR_NUM_THREADS"] = "1"
                env["TOKENIZERS_PARALLELISM"] = "false"

                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    wcfg_path = os.path.join(tmp_base, f"nanotb_exw_{pid}_r{self.rank}_w{wid}.json")
                    wcfg = {
                        "wid": wid,
                        "sched": sched,
                        "tok_path": tok_path,
                        "lut_path": lut_path,
                        "rank": self.rank,
                        "world": self.world,
                        "target_T": self._target_T,
                        "subset_paths": self._subset_paths,
                        "lang_sorted_subs": sorted(self._lang_sorted_subs),
                        "strip_stub_subs": sorted(self._strip_stub_subs),
                        "norm_specs": norm_serial,
                        "exclude_repos": sorted(self.exclude_repos),
                        "require_res1": self.require_res1,
                        "require_think": self.require_think,
                        "require_tool_call": self.require_tool_call,
                        "lang_sorted_stride": self.lang_sorted_stride,
                        "smooth_prefix_ramp": self.smooth_prefix_ramp,
                        "argdense_gamma": self.argdense_gamma,
                        "argdense_floor": self.argdense_floor,
                        "ctx_warmup": self.ctx_warmup,
                        "win_scoped_copy": self.win_scoped_copy,
                        "bos_crop_align": self.bos_crop_align,
                        "clean_speckle_c8": self.clean_speckle_c8,
                        "dead_elide_3g": self.dead_elide_3g,
                    }
                    with open(wcfg_path, "w", encoding="utf-8") as wf:
                        json.dump(wcfg, wf, separators=(",", ":"))
                    self._mp_tmp_files.append(wcfg_path)
                    proc = subprocess.Popen(
                        [sys.executable, "-u", os.path.abspath(__file__), "--extra-mp-worker", wcfg_path],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        bufsize=0,
                        env=env,
                    )
                    self._mp_procs.append(proc)
                    t = threading.Thread(
                        target=self._mp_recv_loop,
                        args=(proc,),
                        name=f"extra_mprecv_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)
                if self._mp_procs:
                    return True
            except Exception:
                self._cleanup_mp()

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

    @staticmethod
    def _read_exact(stream, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        pos = 0
        while pos < n:
            chunk = stream.read(n - pos)
            if not chunk:
                return b""
            k = len(chunk)
            mv[pos : pos + k] = chunk
            pos += k
        return bytes(buf)

    def _mp_recv_loop(self, proc: subprocess.Popen) -> None:
        out = proc.stdout
        if out is None:
            return
        try:
            while not self._stop_evt.is_set():
                with self._lock:
                    while (not self._stop_evt.is_set()) and len(self._win_q) >= (self._win_q.maxlen - 2):
                        self._not_full_cv.wait(timeout=0.05)
                    if self._stop_evt.is_set():
                        return
                hdr = self._read_exact(out, 24)
                if len(hdr) < 24:
                    return
                magic, w_T, d_read, d_kept, is_u8, _ = struct.unpack("<6I", hdr)
                if magic != 0x4558574E or w_T == 0 or w_T > (1 << 20):
                    return
                pay_n = w_T * 6
                pay = self._read_exact(out, pay_n)
                if len(pay) < pay_n:
                    return
                ids_1d = np.frombuffer(pay, dtype=np.uint32, count=w_T, offset=0).astype(np.int64)
                cats_1d = np.frombuffer(pay, dtype=np.uint8, count=w_T, offset=w_T * 4).copy()
                elig_raw = np.frombuffer(pay, dtype=np.uint8, count=w_T, offset=w_T * 5)
                elig_1d = elig_raw.copy() if is_u8 else (elig_raw > 0)
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    self.wins_produced += 1
                    if w_T == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            with self._lock:
                self._target_T = T
                self._win_q.clear()
                self._not_full_cv.notify_all()
            if self._mp_procs:
                msg = struct.pack("<II", 0x54524754, T)
                for proc in self._mp_procs:
                    try:
                        if proc.stdin is not None:
                            proc.stdin.write(msg)
                            proc.stdin.flush()
                    except Exception:
                        pass

    def should_use_extra(self, slot_seq: int = -1, p_override: float = -1.0) -> bool:
        p = self._p_extra if p_override < 0.0 else float(p_override)
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq >= 0:
            z = (int(self.seed) + int(slot_seq) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
            u = (z >> 11) * (1.0 / (1 << 53))
            return u < p
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    self._not_full_cv.notify()
                    return w
            self._not_full_cv.notify()
        self.wins_missed += 1
        return None

    def _cleanup_mp(self) -> None:
        stop_msg = struct.pack("<II", 0x54524754, 0)
        for proc in self._mp_procs:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(stop_msg)
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        for proc in self._mp_procs:
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        self._mp_procs = []
        for fp in self._mp_tmp_files:
            try:
                os.unlink(fp)
            except OSError:
                pass
        self._mp_tmp_files = []

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._lock:
            self._not_full_cv.notify_all()
        if self._mp_procs:
            self._cleanup_mp()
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

    def _tag_full_doc(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(n, dtype=np.uint8)
        if n_body > 0:
            out[:n_body] = self.tagger.tag_session_slice(ids[:n_body], 0, n_body)
        return out

    def _select_long_offset(self, full_cats: np.ndarray, L: int, T: int, phase: float) -> int:
        if L <= T:
            return 0
        if self.argdense_gamma <= 0.0:
            return int(phase * (L - T))
        stride = max(256, T // 8)
        offs = list(range(0, L - T, stride))
        if not offs or offs[-1] != (L - T):
            offs.append(L - T)
        if len(offs) <= 1:
            return offs[0] if offs else 0
        is_arg = ((full_cats == 6) | (full_cats == 7)).astype(np.int32)
        pref = np.empty(L + 1, dtype=np.int64)
        pref[0] = 0
        np.cumsum(is_arg, out=pref[1:])
        offs_arr = np.asarray(offs, dtype=np.int64)
        arg_cnts = (pref[offs_arr + T] - pref[offs_arr]).astype(np.float64) / float(max(1, T))
        weights = np.power(arg_cnts + self.argdense_floor, self.argdense_gamma)
        w_sum = float(weights.sum())
        if w_sum <= 0.0:
            return int(phase * (L - T))
        cdf = np.cumsum(weights) / w_sum
        idx = int(np.searchsorted(cdf, phase, side="right"))
        if idx >= len(offs):
            idx = len(offs) - 1
        return int(offs[idx])

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        norm_spec = self._norm_specs.get(sub)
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
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if norm_spec is not None:
                    txt = normalize_subset_doc(txt, norm_spec)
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
        elig_dtype = np.uint8 if self.smooth_prefix_ramp else bool
        elig_full_val = 255 if self.smooth_prefix_ramp else True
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
            pack_elig = np.zeros(T, dtype=elig_dtype)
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
                if len(ids) < 64:
                    continue
                doc_seq += 1
                full_cats = self._tag_full_doc(ids)
                if self.dead_elide_3g:
                    ks = max(16, min(518, T // 32))
                    ids, full_cats = _elide_dead_obs_1d(
                        ids, full_cats, ks, 3 * ks, getattr(self.tagger, "canon_lut", None)
                    )
                L = len(ids)
                if L < 64:
                    continue

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = self._select_long_offset(full_cats, L, T, phase)
                    if off > 0 and self.bos_crop_align and T >= 3:
                        w_ids = np.empty(T, dtype=ids.dtype)
                        w_cats = np.empty(T, dtype=np.uint8)
                        w_ids[0] = self.bos_id
                        w_cats[0] = 0
                        if off + T >= L and int(ids[off + T - 1]) == self.eos_id:
                            w_ids[1:T] = ids[off + 1 : off + T]
                            w_cats[1:T] = full_cats[off + 1 : off + T]
                        else:
                            w_ids[1:T] = ids[off : off + T - 1]
                            w_cats[1:T] = full_cats[off : off + T - 1]
                    else:
                        w_ids = ids[off : off + T].copy()
                        w_cats = full_cats[off : off + T].copy()
                    if self.win_scoped_copy and getattr(self.tagger, "canon_lut", None) is not None:
                        if self.win_scoped_copy >= 2 and L > T:
                            _sh = getattr(self.tagger, "sh_id", None)
                            w_cats = _retag_window_copy_1d(
                                w_ids, w_cats, self.tagger.canon_lut,
                                recal_c8=True, sh_id=(-1 if _sh is None else int(_sh)),
                                pb_lens=getattr(self.tagger, "pb_lens", None),
                                clean_speckle_c8=self.clean_speckle_c8,
                            )
                        elif off > 0:
                            w_cats = _retag_window_copy_1d(w_ids, w_cats, self.tagger.canon_lut)
                    w_elig = _build_ramp_elig_1d(
                        T,
                        is_cont=(off > 0),
                        smooth_ramp=self.smooth_prefix_ramp,
                        w_cats=w_cats,
                        ctx_warmup=self.ctx_warmup,
                        bos_crop_align=self.bos_crop_align,
                    )
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = full_cats
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = elig_full_val
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


# ==============================================================================
# Standalone Zero-GIL Out-of-Process Producer (`--extra-mp-worker`)
# Zero torch/triton/CUDA imports -> 0 GPU VRAM, 0 main-process Python GIL stalls
# ==============================================================================
_MP_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_MP_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_MP_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_MP_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class _LiteCopyTikTok:
    """Pure tiktoken+numpy reader for `CopyTikTok.save` JSON (bit-exact with `model.CopyTikTok`)."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.pat_str = d["pat_str"]
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {k: int(v) for k, v in d.get("system_bodies", {}).items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_MP_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_MP_SYSTEM_HEADER, start):
            start_body = start + len(_MP_SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteTagger:
    """Bit-exact standalone replica of `train.ToolArgsTokenTagger` reading saved `canon_lut.npy`."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray, clean_speckle_c8: bool = False):
        self.pb = tok.pb
        self.pb_obj = np.asarray(tok.pb, dtype=object)
        self.pb_lens = tok.pb_lens
        self.clean_speckle_c8 = bool(clean_speckle_c8)
        if _HAS_PA:
            try:
                from itertools import accumulate
                import pyarrow.compute as _pc
                offsets = np.fromiter(accumulate(map(len, self.pb), initial=0), dtype=np.int64)
                self._pa = _pa
                self._pc = _pc
                self._pa_table = _pa.Array.from_buffers(
                    _pa.large_binary(),
                    len(self.pb),
                    [None, _pa.py_buffer(offsets), _pa.py_buffer(b"".join(self.pb))],
                )
            except Exception:
                self._pa = None
                self._pc = None
                self._pa_table = None
        else:
            self._pa = None
            self._pc = None
            self._pa_table = None
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    def _gather_raw_bytes(self, body_ids: np.ndarray):
        if self._pa_table is not None:
            idx = np.ascontiguousarray(body_ids, dtype=np.uint32)
            keys = self._pa.Array.from_buffers(self._pa.uint32(), len(idx), [None, self._pa.py_buffer(idx)])
            values = self._pc.take(self._pa_table, keys, boundscheck=False)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return memoryview(data)[:end], values
        return b"".join(self.pb_obj[body_ids].tolist()), None

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        asst_spans = []

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            b_all, _keep_ref = self._gather_raw_bytes(all_asst_ids)
            all_lens = pb_lens[all_asst_ids]
            all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
            all_cum[0] = 0
            np.cumsum(all_lens, out=all_cum[1:])
            tok_off = 0
            for c_start, body_end in asst_spans:
                n_t = body_end - c_start
                b0 = int(all_cum[tok_off])
                b1 = int(all_cum[tok_off + n_t])
                lens = all_lens[tok_off : tok_off + n_t]
                last_b = (all_cum[tok_off + 1 : tok_off + n_t + 1] - b0) - 1
                valid_tok = lens > 0

                pos = b0
                if b1 > b0 and b_all[b0] == 10:
                    pos = b0 + 1
                if b1 - pos >= 7 and b_all[pos : pos + 7] == b"<think>":
                    mt = _MP_THINK_B.match(b_all, pos, b1)
                    pos = mt.end() if mt else b1
                pos_loc = pos - b0

                body_cat = full_cat[c_start:body_end]
                body_cat[valid_tok & (last_b < pos_loc)] = 3

                tc_spans = [(m.start() - b0, m.end() - b0) for m in _MP_TOOL_B.finditer(b_all, pos, b1)]
                arg_spans = [(m.start(1) - b0, m.end(1) - b0) for m in _MP_ARGS_B.finditer(b_all, pos, b1)]
                is_sc = valid_tok & (last_b >= pos_loc)
                if tc_spans:
                    ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                    te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                    jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                    is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                    body_cat[is_tc] = 5
                if arg_spans:
                    s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                    e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                    j = np.searchsorted(s_arr, last_b, side="right") - 1
                    is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                    body_cat[is_arg] = 6
                tok_off += n_t
            del b_all, _keep_ref

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 20) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if self.clean_speckle_c8 and n_ids >= 3:
                is_arg_m = (full_cat[:n_ids] == 6) | (full_cat[:n_ids] == 7)
                in3 = is_arg_m[:-2] & is_arg_m[1:-1] & is_arg_m[2:]
                b3 = pb_lens[ids64[:-2]] + pb_lens[ids64[1:-1]] + pb_lens[ids64[2:]]
                i_arg3 = np.flatnonzero(in3 & (b3 >= 8))
                if len(i_arg3) > 0:
                    tg_canon = (canon_ids[:-2] << 40) | (canon_ids[1:-1] << 20) | canon_ids[2:]
                    uniq3, inv3 = np.unique(tg_canon[i_arg3], return_inverse=True)
                    U3 = len(uniq3)
                    last_i3 = np.full(U3, -1, dtype=np.int64)
                    np.maximum.at(last_i3, inv3, i_arg3)
                    idx3 = np.searchsorted(uniq3, tg_canon)
                    hit3 = (idx3 < U3) & (uniq3[np.minimum(idx3, U3 - 1)] == tg_canon)
                    q3 = np.flatnonzero(hit3)
                    if len(q3) > 0:
                        u3 = idx3[q3]
                        occ3 = np.bincount(u3, minlength=U3)
                        valid_q3 = q3[(q3 < last_i3[u3]) & (occ3[u3] <= 24)]
                        src_tok_mask[valid_q3] = True
                        src_tok_mask[valid_q3 + 1] = True
                        src_tok_mask[valid_q3 + 2] = True
            else:
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _deserialize_norm_spec(d: dict) -> dict:
    tool_renames = dict(d.get("tool_renames") or {})
    drop_tools = set(d.get("drop_tools") or ())
    renames_re = None
    if tool_renames:
        esc_names = "|".join(re.escape(k) for k in sorted(tool_renames, key=len, reverse=True))
        renames_re = re.compile(rf'(<tool_call>\s*\{{\s*"name"\s*:\s*")({esc_names})"')
    drop_emp_re = None
    if drop_tools:
        esc_drop = "|".join(re.escape(k) for k in sorted(drop_tools, key=len, reverse=True))
        drop_emp_re = re.compile(
            rf'\s*<tool_call>\s*\{{\s*"name"\s*:\s*"(?:{esc_drop})"\s*,\s*"arguments"\s*:\s*\{{\s*\}}\s*\}}\s*</tool_call>'
        )
    return {
        "tool_renames": tool_renames,
        "tool_renames_re": renames_re,
        "drop_tools": drop_tools,
        "drop_empty_tc_re": drop_emp_re,
        "align_sys_body": bool(d.get("align_sys_body", False)),
        "prim_sys_body": d.get("prim_sys_body"),
        "unwrap_tr_json_key": d.get("unwrap_tr_json_key"),
        "strip_tr_hdr_tmpl": d.get("strip_tr_hdr_tmpl"),
    }


def _run_extra_mp_worker(wcfg_path: str) -> None:
    with open(wcfg_path, "r", encoding="utf-8") as f:
        wcfg = json.load(f)
    ctok = _LiteCopyTikTok(wcfg["tok_path"])
    canon_lut = np.load(wcfg["lut_path"])
    _clean_c8 = bool(wcfg.get("clean_speckle_c8", False) or wcfg.get("dead_elide_3g", False))
    tagger = _LiteTagger(ctok, canon_lut, clean_speckle_c8=_clean_c8)
    norm_specs = {k: _deserialize_norm_spec(v) for k, v in (wcfg.get("norm_specs") or {}).items()}
    sched = list(wcfg["sched"])
    discovered_info = {
        "weights": [(s, 1) for s in dict.fromkeys(sched)],
        "paths": dict(wcfg["subset_paths"]),
        "lang_sorted": set(wcfg.get("lang_sorted_subs") or ()),
        "strip_stub": set(wcfg.get("strip_stub_subs") or ()),
        "norm_specs": norm_specs,
        "require_res1": bool(wcfg.get("require_res1", True)),
        "require_think": bool(wcfg.get("require_think", True)),
        "require_tool_call": bool(wcfg.get("require_tool_call", True)),
    }
    es = ExtraWindowStream(
        train_dir="",
        ctok=ctok,
        tagger=tagger,
        rank=int(wcfg["rank"]),
        world=int(wcfg["world"]),
        subsets="auto",
        discovered_info=discovered_info,
        exclude_repos_canon=set(wcfg.get("exclude_repos") or ()),
        target_T=int(wcfg["target_T"]),
        require_res1=bool(wcfg.get("require_res1", True)),
        require_think=bool(wcfg.get("require_think", True)),
        lang_sorted_stride=int(wcfg.get("lang_sorted_stride", 2)),
        n_workers=1,
        use_mp=False,
        schema_norm=bool(norm_specs),
        smooth_prefix_ramp=bool(wcfg.get("smooth_prefix_ramp", False)),
        argdense_gamma=float(wcfg.get("argdense_gamma", 0.0)),
        argdense_floor=float(wcfg.get("argdense_floor", 0.02)),
        ctx_warmup=int(wcfg.get("ctx_warmup", 2048)),
        win_scoped_copy=int(wcfg.get("win_scoped_copy", 0)),
        bos_crop_align=bool(wcfg.get("bos_crop_align", False)),
        clean_speckle_c8=_clean_c8,
        dead_elide_3g=bool(wcfg.get("dead_elide_3g", False)),
    )

    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    def _stdin_cmd_loop():
        try:
            while True:
                cmd = ExtraWindowStream._read_exact(stdin_buf, 8)
                if len(cmd) < 8:
                    es._stop_evt.set()
                    os._exit(0)
                magic, new_T = struct.unpack("<II", cmd)
                if magic == 0x54524754:
                    if new_T == 0:
                        es._stop_evt.set()
                        os._exit(0)
                    es._target_T = int(new_T)
        except BaseException:
            es._stop_evt.set()
            os._exit(0)

    threading.Thread(target=_stdin_cmd_loop, name="extra_mp_stdin", daemon=True).start()

    wid = int(wcfg["wid"])
    uniq_subs = sorted(set(sched))
    iters = {sub: es._iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (es.rank + wid) % len(sched)
    elig_dtype = np.uint8 if es.smooth_prefix_ramp else bool
    elig_full_val = 255 if es.smooth_prefix_ramp else True
    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    doc_seq = wid * 1000003
    prev_read = 0
    prev_kept = 0

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, es.bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=elig_dtype)
        pack_pos = 0
        pack_T = T

    def _send_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> bool:
        nonlocal prev_read, prev_kept
        w_T = int(len(ids_1d))
        if w_T <= 0 or w_T != int(es._target_T):
            return True
        d_read = max(0, int(es.docs_read) - prev_read)
        d_kept = max(0, int(es.docs_kept) - prev_kept)
        prev_read += d_read
        prev_kept += d_kept
        is_u8 = 1 if elig_1d.dtype == np.uint8 else 0
        hdr = struct.pack("<6I", 0x4558574E, w_T, d_read, d_kept, is_u8, 0)
        b_ids = np.ascontiguousarray(ids_1d, dtype=np.uint32).tobytes()
        b_cats = np.ascontiguousarray(cats_1d, dtype=np.uint8).tobytes()
        b_elig = np.ascontiguousarray(elig_1d, dtype=np.uint8).tobytes()
        try:
            stdout_buf.write(hdr)
            stdout_buf.write(b_ids)
            stdout_buf.write(b_cats)
            stdout_buf.write(b_elig)
            stdout_buf.flush()
            return True
        except BaseException:
            return False

    try:
        while not es._stop_evt.is_set():
            T = int(es._target_T)
            if pack_ids is None or pack_T != T:
                _reset_pack(T)
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue
            ids = es._encode_one(txt)
            if len(ids) < 64:
                continue
            doc_seq += 1
            full_cats = es._tag_full_doc(ids)
            if es.dead_elide_3g:
                ks = max(16, min(518, T // 32))
                ids, full_cats = _elide_dead_obs_1d(
                    ids, full_cats, ks, 3 * ks, getattr(es.tagger, "canon_lut", None)
                )
            L = len(ids)
            if L < 64:
                continue
            if L >= T:
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * es.rank) % 1.0
                    off = es._select_long_offset(full_cats, L, T, phase)
                if off > 0 and es.bos_crop_align and T >= 3:
                    w_ids = np.empty(T, dtype=ids.dtype)
                    w_cats = np.empty(T, dtype=np.uint8)
                    w_ids[0] = es.bos_id
                    w_cats[0] = 0
                    if off + T >= L and int(ids[off + T - 1]) == es.eos_id:
                        w_ids[1:T] = ids[off + 1 : off + T]
                        w_cats[1:T] = full_cats[off + 1 : off + T]
                    else:
                        w_ids[1:T] = ids[off : off + T - 1]
                        w_cats[1:T] = full_cats[off : off + T - 1]
                else:
                    w_ids = ids[off : off + T]
                    w_cats = full_cats[off : off + T]
                if es.win_scoped_copy and getattr(es.tagger, "canon_lut", None) is not None:
                    if es.win_scoped_copy >= 2 and L > T:
                        _sh = getattr(es.tagger, "sh_id", None)
                        w_cats = _retag_window_copy_1d(
                            w_ids, w_cats, es.tagger.canon_lut,
                            recal_c8=True, sh_id=(-1 if _sh is None else int(_sh)),
                            pb_lens=getattr(es.tagger, "pb_lens", None),
                            clean_speckle_c8=es.clean_speckle_c8,
                        )
                    elif off > 0:
                        w_cats = _retag_window_copy_1d(w_ids, w_cats, es.tagger.canon_lut)
                w_elig = _build_ramp_elig_1d(
                    T,
                    is_cont=(off > 0),
                    smooth_ramp=es.smooth_prefix_ramp,
                    w_cats=w_cats,
                    ctx_warmup=es.ctx_warmup,
                    bos_crop_align=es.bos_crop_align,
                )
                if not _send_window(w_ids, w_cats, w_elig):
                    break
            else:
                cats = full_cats
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, es.eos_id)
                    if not _send_window(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = elig_full_val
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, es.eos_id)
                    if not _send_window(pack_ids, pack_cats, pack_elig):
                        break
                    _reset_pack(T)
    except BaseException:
        pass
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--extra-mp-worker":
        _run_extra_mp_worker(sys.argv[2])

