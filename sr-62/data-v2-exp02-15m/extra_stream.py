"""Zero-stall async background `<train_dir>/extra/` streaming, runtime cross-harness schema alignment,
system-body macro normalization, arg-dense Weyl-QMC windowing & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, language lists, or dataset-specific thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split (optionally stratified across the full corpus via `primary_sample_texts`) and every `<train_dir>/extra/*`
  directory, automatically inferring:
    1. exact tool matches + 1-to-1 argument-keyset / terminal tool aliases (renaming & optional key projection),
    2. modal primary system-body normalization (collapsing alien system prompts into CopyTikTok's 1-token SystemBodyMacro),
    3. `<tool_response>` JSON-envelope unwrapping and recurring leading-line prefix stripping,
    4. runtime language-diversity upweighting (boosting subsets rich in non-dominant languages),
    5. language-sorted stride flags and terminal empty-arg stub stripping.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GIL contention & zero GPU startup stall: out-of-process `subprocess.Popen([sys.executable, "-I", ...])` workers
  (with zero CUDA/NCCL state and independent Python GILs) run gzip decompression, JSON parsing, UST schema rewriting,
  `CopyTikTok` encoding, and 9-category tagging, streaming binary `(ids, cats, elig)` frames over OS pipes into a bounded
  in-memory ring buffer; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if empty or during cooldown.
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import atexit
import gzip
import io
import json
import mmap
import os
import pickle
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter, defaultdict, deque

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
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_CTRL_STRUCT = struct.Struct("<qqq")
_FRAME_HDR = struct.Struct("<IIII")
_FRAME_MAGIC = 0x45585731
_TAG_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TAG_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_TAG_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_TOOL_RESP_BLOCK_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.S)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_CAMEL_BOUND_RE = re.compile(r"([a-z0-9])([A-Z])")
_KEY_STEM_NORM = {
    "string": "str",
    "strings": "str",
    "filepath": "path",
    "filename": "path",
    "directory": "dir",
    "command": "cmd",
    "message": "msg",
    "number": "num",
    "index": "idx",
}


def _key_stems(k: str) -> set:
    """Dataset-agnostic snake_case + camelCase key stemmer for cross-harness argument matching."""
    s = _CAMEL_BOUND_RE.sub(r"\1_\2", str(k)).lower()
    raw = [tok for tok in _NAME_TOKEN_SPLIT_RE.split(s) if len(tok) >= 2]
    return {_KEY_STEM_NORM.get(tok, tok) for tok in raw}


def _classify_val_type(v) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, list):
        if len(v) == 2 and all(isinstance(x, int) for x in v):
            return "int2"
        return "list"
    if isinstance(v, str):
        if "\n" in v or len(v) >= 80:
            return "text"
        if v.startswith("/") or ("/" in v and " " not in v and len(v) <= 256):
            return "path"
        return "str"
    return "other"


def _make_prefix_ramp_u8(L: int, off: int, ctx_warmup: int, ramp_end: int, ramp_floor: float) -> np.ndarray:
    """Build `uint8` (`0..255`) per-token loss-eligibility ramp for a window starting at `off`."""
    w = np.full(L, 255, dtype=np.uint8)
    if off <= 0:
        return w
    sf_zero = min(max(0, int(ctx_warmup)), L // 4, off)
    if sf_zero > 0:
        w[:sf_zero] = 0
    r_end = min(max(0, int(ramp_end)), L // 4, off)
    if r_end > sf_zero:
        fl = max(0.0, min(1.0, float(ramp_floor)))
        n_r = r_end - sf_zero
        ramp = np.linspace(fl * 255.0, 255.0, n_r, endpoint=False, dtype=np.float32)
        w[sf_zero:r_end] = np.clip(np.rint(ramp), 1, 255).astype(np.uint8)
    return w
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_NAME_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _canon_lang(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("type"):
        return "ts"
    if s.startswith("java") and "script" in s:
        return "js"
    if s.startswith("py"):
        return "python"
    return s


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


def _extract_system_body(txt: str):
    """Return `(body_start, body_end, body_str)` for the leading system turn, or None."""
    p_hdr = txt.find(_SYSTEM_HEADER, 0, 128)
    if p_hdr < 0:
        return None
    b0 = p_hdr + len(_SYSTEM_HEADER)
    b1 = txt.find(_EOT_TAG, b0, b0 + 40960)
    if b1 < 0:
        return None
    return b0, b1, txt[b0:b1]


def _replace_system_body(txt: str, target_body: str) -> str:
    if not target_body:
        return txt
    info = _extract_system_body(txt)
    if info is None:
        return txt
    b0, b1, cur_body = info
    if cur_body == target_body:
        return txt
    return txt[:b0] + target_body + txt[b1:]


def _profile_tool_calls_and_responses(texts: list, max_calls_per_doc: int = 24, max_resp_per_doc: int = 8) -> dict:
    """Collect runtime tool-call schemas, multi-command sub-variants, terminal rates, system bodies, and `<tool_response>` formats."""
    tool_counts = Counter()
    tool_key_counts = defaultdict(Counter)
    tool_last_counts = Counter()
    tool_key_vtypes = defaultdict(lambda: defaultdict(Counter))
    tool_str_vals = defaultdict(lambda: defaultdict(Counter))
    tool_raw_calls = defaultdict(list)
    sys_bodies = Counter()

    tr_tot = 0
    tr_json = 0
    tr_json_str_keys = Counter()
    tr_json_key_lens = defaultdict(list)
    tr_prefix_counts = Counter()

    for txt in texts:
        sb = _extract_system_body(txt)
        if sb is not None and 128 <= len(sb[2]) <= 32768:
            sys_bodies[sb[2]] += 1

        # Parse tool calls
        calls = []
        for m in _TOOL_CALL_BLOCK_RE.finditer(txt):
            raw_j = m.group(1)
            try:
                obj = json.loads(raw_j)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            args = obj.get("arguments")
            if not isinstance(name, str) or not name:
                continue
            if isinstance(args, dict):
                kset = frozenset(str(k) for k in args.keys())
                args_d = args
            else:
                kset = frozenset()
                args_d = {}
            calls.append((name, kset, args_d))
            if len(calls) >= max_calls_per_doc:
                break
        # Check true last call in tail if doc had more than max_calls_per_doc
        last_name = calls[-1][0] if calls else None
        if len(calls) >= max_calls_per_doc:
            tail_matches = list(_TOOL_CALL_BLOCK_RE.finditer(txt, max(0, len(txt) - 4096)))
            if tail_matches:
                try:
                    obj_last = json.loads(tail_matches[-1].group(1))
                    if isinstance(obj_last, dict) and isinstance(obj_last.get("name"), str):
                        last_name = obj_last["name"]
                except Exception:
                    pass
        for name, kset, args_d in calls:
            tool_counts[name] += 1
            tool_key_counts[name][kset] += 1
            if len(tool_raw_calls[name]) < 256:
                tool_raw_calls[name].append(args_d)
            for ak, av in args_d.items():
                ak_s = str(ak)
                vt = _classify_val_type(av)
                tool_key_vtypes[name][ak_s][vt] += 1
                if isinstance(av, str) and 1 <= len(av) <= 24 and " " not in av and "/" not in av and "\n" not in av:
                    tool_str_vals[name][ak_s][av] += 1
        if last_name is not None:
            tool_last_counts[last_name] += 1

        # Parse tool responses
        r_seen = 0
        for m in _TOOL_RESP_BLOCK_RE.finditer(txt):
            body = m.group(1)
            s_strip = body.strip()
            if not s_strip:
                continue
            tr_tot += 1
            r_seen += 1
            if s_strip.startswith("{") and s_strip.endswith("}"):
                try:
                    robj = json.loads(s_strip)
                    if isinstance(robj, dict):
                        tr_json += 1
                        for k, v in robj.items():
                            if isinstance(v, str):
                                tr_json_str_keys[str(k)] += 1
                                tr_json_key_lens[str(k)].append(len(v))
                except Exception:
                    pass
            else:
                s_lead = body.lstrip("\n")
                nl = s_lead.find("\n")
                if 2 <= nl <= 28:
                    first_ln = s_lead[: nl + 1]
                    if first_ln.rstrip("\n").endswith(":"):
                        tr_prefix_counts[first_ln] += 1
            if r_seen >= max_resp_per_doc:
                break

    tools = {}
    sub_variants = []
    for name, cnt in tool_counts.items():
        kc = tool_key_counts[name]
        modal_keys = kc.most_common(1)[0][0] if kc else frozenset()
        term_r = tool_last_counts[name] / max(1, cnt)
        key_vtypes = {
            ak: vtc.most_common(1)[0][0]
            for ak, vtc in tool_key_vtypes[name].items()
            if vtc
        }
        tools[name] = {
            "count": int(cnt),
            "modal_keys": modal_keys,
            "all_keysets": set(kc.keys()),
            "terminal_rate": float(term_r),
            "key_vtypes": key_vtypes,
        }
        # Runtime detection of multi-command primary tools (a key with 2..10 discrete short identifier values)
        if cnt >= 4:
            best_dk = None
            best_dk_cov = 0.0
            for ak, vc in tool_str_vals[name].items():
                if 2 <= len(vc) <= 10:
                    cov = sum(vc.values()) / max(1, cnt)
                    if cov >= 0.70 and cov > best_dk_cov:
                        best_dk = ak
                        best_dk_cov = cov
            if best_dk is not None:
                by_dv = defaultdict(list)
                for ad in tool_raw_calls[name]:
                    dv = ad.get(best_dk)
                    if isinstance(dv, str) and dv in tool_str_vals[name][best_dk]:
                        by_dv[dv].append(ad)
                for dv, ads in by_dv.items():
                    if len(ads) < 2:
                        continue
                    k_freq = Counter()
                    k_vt = defaultdict(Counter)
                    ks_cnt = Counter()
                    for ad in ads:
                        ks = frozenset(str(k) for k in ad.keys() if str(k) != best_dk)
                        ks_cnt[ks] += 1
                        for k, v in ad.items():
                            ks_s = str(k)
                            if ks_s != best_dk:
                                k_freq[ks_s] += 1
                                k_vt[ks_s][_classify_val_type(v)] += 1
                    req_keys = frozenset(k for k, c in k_freq.items() if c >= 0.75 * len(ads))
                    if not req_keys and ks_cnt:
                        req_keys = ks_cnt.most_common(1)[0][0]
                    if req_keys:
                        sub_variants.append({
                            "tool": name,
                            "disc_key": best_dk,
                            "disc_val": dv,
                            "count": len(ads),
                            "req_keys": req_keys,
                            "opt_keys": frozenset(k for k in k_freq if k not in req_keys),
                            "key_vtypes": {k: vtc.most_common(1)[0][0] for k, vtc in k_vt.items() if vtc},
                        })

    modal_sys = ""
    modal_sys_rate = 0.0
    if sys_bodies and texts:
        b_top, b_cnt = sys_bodies.most_common(1)[0]
        modal_sys_rate = b_cnt / max(1, len(texts))
        if modal_sys_rate >= 0.25:
            modal_sys = b_top

    tr_json_rate = tr_json / max(1, tr_tot) if tr_tot > 0 else 0.0
    tr_json_payload_key = ""
    if tr_json >= 4 and tr_json_str_keys:
        best_k = max(
            tr_json_str_keys.keys(),
            key=lambda k: (
                tr_json_str_keys[k] >= 0.70 * tr_json,
                float(np.median(tr_json_key_lens[k])) if tr_json_key_lens[k] else 0.0,
                tr_json_str_keys[k],
            ),
        )
        if tr_json_str_keys[best_k] >= 0.70 * tr_json:
            tr_json_payload_key = best_k

    tr_modal_prefix = ""
    tr_prefix_rate = 0.0
    if tr_prefix_counts and tr_tot > 0:
        p_top, p_cnt = tr_prefix_counts.most_common(1)[0]
        tr_prefix_rate = p_cnt / max(1, tr_tot)
        if tr_prefix_rate >= 0.60:
            tr_modal_prefix = p_top

    return {
        "tools": tools,
        "sub_variants": sub_variants,
        "modal_sys": modal_sys,
        "modal_sys_rate": float(modal_sys_rate),
        "tr_json_rate": float(tr_json_rate),
        "tr_json_payload_key": tr_json_payload_key,
        "tr_modal_prefix": tr_modal_prefix,
        "tr_prefix_rate": float(tr_prefix_rate),
    }


def _name_tokens(name: str) -> set:
    return {tok for tok in _NAME_TOKEN_SPLIT_RE.split(name.lower()) if len(tok) >= 2}


def _match_sub_variant(sinfo: dict, sub_variants: list):
    """Match an alien single-action tool to a multi-command primary sub-variant via key-stem & value-type similarity."""
    if not sub_variants:
        return None
    s_keys = sorted(sinfo["modal_keys"])
    s_vtypes = sinfo.get("key_vtypes") or {}
    if not s_keys:
        return None
    # Collect union of all keys observed across calls of this tool (so optional keys like limit/offset don't hide modal path)
    s_all_keys = sorted({k for ks in sinfo.get("all_keysets", ()) for k in ks} | set(s_keys))
    s_stems = {k: _key_stems(k) for k in s_all_keys}

    best_cand = None
    best_score = (-1, -1, -1)
    for sv in sub_variants:
        req = sorted(sv["req_keys"])
        if len(req) > len(s_all_keys):
            continue
        p_vt = sv["key_vtypes"]
        # Greedy bipartite matching from each required primary key to a distinct subset key
        used_s = set()
        kmap = {}
        stem_hits = 0
        type_hits = 0
        ok = True
        # Match keys with strongest stem overlap first
        for pk in sorted(req, key=lambda k: -len(_key_stems(k))):
            pst = _key_stems(pk)
            pvt = p_vt.get(pk, "")
            best_sk = None
            best_sc = (0, 0, 0)
            for sk in s_keys:
                if sk in used_s:
                    continue
                ov = len(pst & s_stems[sk])
                svt = s_vtypes.get(sk, "")
                # Path/text compatibility check
                vt_ok = (
                    (pvt == svt and pvt != "")
                    or (pvt in ("text", "str") and svt in ("text", "str"))
                    or (pvt == "path" and ("path" in s_stems[sk] or svt == "path"))
                )
                sc = (ov, int(vt_ok), int(sk in sinfo["modal_keys"]))
                if sc > best_sc:
                    best_sc = sc
                    best_sk = sk
            if best_sk is not None and (best_sc[0] >= 1 or (len(req) >= 2 and best_sc[1] >= 1 and p_vt.get(pk) in ("text", "str") and s_vtypes.get(best_sk) in ("text", "str"))):
                used_s.add(best_sk)
                kmap[best_sk] = pk
                if best_sc[0] >= 1:
                    stem_hits += 1
                if best_sc[1] >= 1:
                    type_hits += 1
            else:
                ok = False
                break
        if not ok:
            continue
        # Guard: for 1-key variants (e.g. path-only view), disallow tools whose extra modal keys carry long text/pattern/code
        extra_modal = [k for k in s_keys if k not in used_s]
        if len(req) == 1:
            if any(s_vtypes.get(k) in ("text", "str") for k in extra_modal):
                continue
            if stem_hits < 1:
                continue
        else:
            # Require at least 1 strong stem hit AND >= 50% stem hits across required keys
            if stem_hits < max(1, (len(req) + 1) // 2):
                continue
            # Disallow dropping another long-text key when matching a smaller variant
            if any(s_vtypes.get(k) == "text" for k in extra_modal):
                continue
        # Prefer larger matched required-key count (e.g. 3-key str_replace over 1-key view for Edit!)
        score = (len(req), stem_hits, type_hits, -len(extra_modal), sv["count"])
        if score > best_score:
            best_score = score
            best_cand = {
                "target": sv["tool"],
                "inject": {sv["disc_key"]: sv["disc_val"]},
                "rename": kmap,
            }
    return best_cand


def _infer_tool_alignment(
    prim_tools: dict,
    sub_tools: dict,
    prim_sub_variants: list = None,
    allow_project_alias: bool = True,
) -> dict:
    """Infer dataset-agnostic mapping `sub_tool -> alignment_spec` purely from runtime schemas."""
    if not prim_tools:
        return {s: {"target": s} for s in sub_tools}

    prim_by_keys = defaultdict(list)
    prim_terminals = []
    for pt, pinfo in prim_tools.items():
        mk = pinfo["modal_keys"]
        if len(mk) >= 1:
            prim_by_keys[mk].append(pt)
        if pinfo["terminal_rate"] >= 0.70 and pinfo["count"] >= 2:
            prim_terminals.append(pt)
    prim_sorted = sorted(prim_tools.keys(), key=lambda t: -prim_tools[t]["count"])

    mapping = {}
    for st, sinfo in sub_tools.items():
        # 1. Exact tool name match
        if st in prim_tools:
            mapping[st] = {"target": st}
            continue

        s_keys = sinfo["modal_keys"]
        s_toks = _name_tokens(st)

        # 2. Exact non-empty argument key-set match
        if len(s_keys) >= 1 and s_keys in prim_by_keys:
            cands = prim_by_keys[s_keys]
            tok_matches = [pt for pt in cands if s_toks and (s_toks & _name_tokens(pt))]
            if len(tok_matches) == 1:
                mapping[st] = {"target": tok_matches[0]}
                continue
            if len(cands) == 1:
                mapping[st] = {"target": cands[0]}
                continue

        # 3. Projecting key-superset alias (e.g. Bash{command,description} -> execute_bash{command})
        if allow_project_alias and len(s_keys) >= 2:
            proj_cands = []
            for pt in prim_sorted:
                p_keys = prim_tools[pt]["modal_keys"]
                if len(p_keys) >= 1 and p_keys < s_keys:
                    if s_toks and (s_toks & _name_tokens(pt)):
                        proj_cands.append((pt, sorted(p_keys)))
            if len(proj_cands) == 1:
                mapping[st] = {"target": proj_cands[0][0], "keep": proj_cands[0][1]}
                continue

        # 4. Terminal tool alias (e.g. submit{} -> finish{message} or finish{})
        if sinfo["terminal_rate"] >= 0.70 and len(prim_terminals) == 1:
            pt = prim_terminals[0]
            p_keys = prim_tools[pt]["modal_keys"]
            if len(s_keys) == 0 or s_keys == p_keys or p_keys <= s_keys:
                spec = {"target": pt}
                if len(p_keys) > 0 and p_keys < s_keys:
                    spec["keep"] = sorted(p_keys)
                mapping[st] = spec
                continue

        # 5. Universal Schema Translation (UST): single-action tool -> multi-command primary sub-variant
        if allow_project_alias and prim_sub_variants:
            ust = _match_sub_variant(sinfo, prim_sub_variants)
            if ust is not None:
                mapping[st] = ust
                continue

    return mapping


def _build_subset_rewriter(rule: dict):
    """Compile a fast zero-overhead text rewriter from a runtime-inferred alignment rule."""
    tool_map = rule.get("tool_map") or {}
    rename_only = {}
    complex_map = {}
    for s, spec in tool_map.items():
        if isinstance(spec, dict):
            pt = spec.get("target", s)
            if spec.get("keep") is None and not spec.get("inject") and not spec.get("rename"):
                if s != pt:
                    rename_only[s] = pt
            else:
                complex_map[s] = spec
        else:
            pt, kk = spec
            if kk is None:
                if s != pt:
                    rename_only[s] = pt
            else:
                complex_map[s] = {"target": pt, "keep": list(kk)}

    target_sys = rule.get("target_sys_body") or ""
    tr_json_key = rule.get("tr_json_key") or ""
    tr_strip_prefix = rule.get("tr_strip_prefix") or ""

    if not rename_only and not complex_map and not target_sys and not tr_json_key and not tr_strip_prefix:
        return None

    rename_re = None
    if rename_only:
        alt = "|".join(re.escape(k) for k in sorted(rename_only.keys(), key=len, reverse=True))
        rename_re = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")(' + alt + r')(")')

    def _sub_rename(m):
        return m.group(1) + rename_only[m.group(2)] + m.group(3)

    def _sub_complex(m):
        raw_j = m.group(1)
        try:
            obj = json.loads(raw_j)
        except Exception:
            return m.group(0)
        if not isinstance(obj, dict):
            return m.group(0)
        nm = obj.get("name")
        spec = complex_map.get(nm)
        if spec is None:
            return m.group(0)
        args = obj.get("arguments")
        new_args = {}
        if spec.get("inject"):
            new_args.update(spec["inject"])
        if isinstance(args, dict):
            ren = spec.get("rename")
            keep = spec.get("keep")
            if ren:
                for sk, pk in ren.items():
                    if sk in args:
                        new_args[pk] = args[sk]
            elif keep is not None:
                keep_s = set(keep)
                for k, v in args.items():
                    if k in keep_s:
                        new_args[k] = v
            else:
                new_args.update(args)
        obj["name"] = spec["target"]
        obj["arguments"] = new_args
        return "<tool_call>\n" + json.dumps(obj, ensure_ascii=False) + "\n</tool_call>"

    def _sub_tr_json(m):
        body = m.group(1)
        s_strip = body.strip()
        if not (s_strip.startswith("{") and s_strip.endswith("}")):
            return m.group(0)
        try:
            obj = json.loads(s_strip)
        except Exception:
            return m.group(0)
        if isinstance(obj, dict) and isinstance(obj.get(tr_json_key), str):
            lead_nl = "\n" if body.startswith("\n") else ""
            trail_nl = "\n" if body.endswith("\n") else ""
            return "<tool_response>" + lead_nl + obj[tr_json_key] + trail_nl + "</tool_response>"
        return m.group(0)

    def _rewrite(txt: str) -> str:
        if target_sys:
            txt = _replace_system_body(txt, target_sys)
        if rename_re is not None:
            txt = rename_re.sub(_sub_rename, txt)
        if complex_map:
            txt = _TOOL_CALL_BLOCK_RE.sub(_sub_complex, txt)
        if tr_json_key:
            txt = _TOOL_RESP_BLOCK_RE.sub(_sub_tr_json, txt)
        elif tr_strip_prefix:
            txt = txt.replace("<tool_response>\n" + tr_strip_prefix, "<tool_response>\n")
            txt = txt.replace("<tool_response>" + tr_strip_prefix, "<tool_response>")
        return txt

    return _rewrite


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    primary_sample_texts=None,
    enable_schema_align: bool = True,
    enable_sys_norm: bool = True,
    enable_tr_norm: bool = True,
    multilang_boost: float = 1.8,
) -> dict:
    """Dataset-agnostic runtime discovery + cross-harness schema alignment of `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers primary resolution availability, `<think>` / `<tool_call>` usage, modal system body, tool-name +
      argument-keyset schemas, `<tool_response>` formatting, and dominant language.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping exact-schema
      subsets AND (when `enable_schema_align=True`) alias-aligned subsets whose post-alignment tool-call coverage
      is `>= 0.80`.
    - Builds per-subset runtime rewriters (tool alias rename/projection, system-body macro normalization,
      `<tool_response>` JSON unwrapping / prefix stripping).
    - Computes integer schedule weights in `[1, 6]` from relative compressed byte share * eligible yield *
      alignment factor * runtime non-dominant-language diversity boost.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "align_rules": {},      # sub -> dict(tool_map, target_sys_body, tr_json_key, tr_strip_prefix, ...)
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
        "prim_sys_body": "",
        "prim_tools": {},
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_texts = []
    prim_langs = Counter()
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
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            lg = _canon_lang(obj.get("language") or "")
            if lg:
                prim_langs[lg] += 1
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

    # Optionally mix in stratified primary sample texts from full corpus (covers all sources/languages!)
    if primary_sample_texts:
        for txt in primary_sample_texts:
            if isinstance(txt, str) and len(txt) >= 256:
                prim_texts.append(txt)
                if prim_res1 == 0:
                    if "<think>" in txt:
                        prim_think += 1
                    if "<tool_call>" in txt:
                        prim_tc_docs += 1
                        if _EMPTY_ARGS_TC_RE.search(txt):
                            prim_empty += 1
        if prim_res1 == 0:
            prim_res1 = len(prim_texts)

    prim_prof = _profile_tool_calls_and_responses(prim_texts)
    prim_tools = prim_prof["tools"]
    prim_sub_variants = prim_prof.get("sub_variants") or []
    prim_sys_body = prim_prof["modal_sys"]
    prim_dom_lang = prim_langs.most_common(1)[0][0] if prim_langs else ""

    info["prim_sys_body"] = prim_sys_body
    info["prim_tools"] = {k: sorted(v["modal_keys"]) for k, v in prim_tools.items()}

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    # Read up to 3x subset_sample_lines raw lines concurrently (C zlib releases GIL -> ~2-3s across all subsets)
    raw_scan_cap = max(36, int(subset_sample_lines) * 3)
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

    if len(sub_entries) >= 2:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(6, len(sub_entries))) as pool:
            sampled_lists = list(pool.map(lambda it: _sample_gz_lines(it[1], raw_scan_cap), sub_entries))
    else:
        sampled_lists = [_sample_gz_lines(it[1], raw_scan_cap) for it in sub_entries]

    for (sub, gz_path), lines in zip(sub_entries, sampled_lists):
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        langs = []
        elig_langs = Counter()
        sub_texts = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = _canon_lang(obj.get("language") or "")
            if lg:
                langs.append(lg)
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if lg:
                elig_langs[lg] += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_clean = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                sub_texts.append(txt_clean)
            if n_elig >= 10:
                if info["require_think"] and (n_think / n_elig) < 0.15 * prim_think_rate:
                    break
                if info["require_tool_call"] and (n_tc_docs / n_elig) < 0.15 * prim_tc_rate:
                    break
            if n_elig >= subset_sample_lines:
                break
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        sub_prof = _profile_tool_calls_and_responses(sub_texts)
        sub_tools = sub_prof["tools"]
        tc_tot = sum(v["count"] for v in sub_tools.values())
        if prim_tools and tc_tot == 0:
            continue

        tc_exact = sum(v["count"] for k, v in sub_tools.items() if k in prim_tools)
        tm_exact_r = tc_exact / max(1, tc_tot) if tc_tot > 0 else 1.0

        if enable_schema_align:
            tool_map = _infer_tool_alignment(
                prim_tools, sub_tools, prim_sub_variants=prim_sub_variants, allow_project_alias=True
            )
            tc_mapped = sum(v["count"] for k, v in sub_tools.items() if k in tool_map)
            tm_mapped_r = tc_mapped / max(1, tc_tot) if tc_tot > 0 else 1.0
        else:
            tool_map = {k: {"target": k} for k in sub_tools if k in prim_tools}
            tm_mapped_r = tm_exact_r

        if prim_tools and tm_mapped_r < 0.80:
            continue

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        # Only mark language-sorted if multiple languages actually exist in the file
        lang_sorted = bool(len(set(langs)) >= 2 and adj_same >= 0.60)

        # System-body normalization (collapse alien subset system prompt into primary's SystemBodyMacro!)
        target_sys = ""
        if enable_sys_norm and prim_sys_body:
            if sub_prof["modal_sys"] != prim_sys_body:
                target_sys = prim_sys_body

        # `<tool_response>` normalization (JSON unwrap or recurring header prefix strip)
        tr_json_key = ""
        tr_strip_prefix = ""
        if enable_tr_norm:
            if prim_prof["tr_json_rate"] < 0.10 and sub_prof["tr_json_rate"] >= 0.60 and sub_prof["tr_json_payload_key"]:
                tr_json_key = sub_prof["tr_json_payload_key"]
            elif not prim_prof["tr_modal_prefix"] and sub_prof["tr_modal_prefix"] and sub_prof["tr_prefix_rate"] >= 0.60:
                tr_strip_prefix = sub_prof["tr_modal_prefix"]

        # Runtime non-dominant-language share (boosts multilingual subsets automatically, zero hardcoded names!)
        tot_el = sum(elig_langs.values())
        non_dom_frac = (
            sum(c for lg, c in elig_langs.items() if lg != prim_dom_lang) / max(1, tot_el)
            if (tot_el >= 4 and prim_dom_lang)
            else 0.0
        )
        # Runtime primary-tool diversity coverage: single-tool subsets get gentle 0.55x discount vs multi-tool subsets
        mapped_prim_tools = {v["target"] for v in tool_map.values()}
        n_prim_ref = max(1, min(len(prim_tools), 2))
        tool_cov = max(0.55, min(1.0, len(mapped_prim_tools) / float(n_prim_ref)))
        is_exact = bool(tm_exact_r >= 0.80)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot

        ser_tool_map = {
            k: v
            for k, v in tool_map.items()
            if k != v["target"] or v.get("keep") is not None or v.get("inject") or v.get("rename")
        }
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "is_exact": is_exact,
            "tm_exact_r": float(tm_exact_r),
            "tm_mapped_r": float(tm_mapped_r),
            "non_dom_frac": float(non_dom_frac),
            "tool_cov": float(tool_cov),
            "rule": {
                "tool_map": ser_tool_map,
                "target_sys_body": target_sys,
                "tr_json_key": tr_json_key,
                "tr_strip_prefix": tr_strip_prefix,
                "tm_exact_r": round(float(tm_exact_r), 3),
                "tm_mapped_r": round(float(tm_mapped_r), 3),
                "non_dom_frac": round(float(non_dom_frac), 3),
                "tool_cov": round(float(tool_cov), 2),
            },
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        align_mult = 1.00 if c["is_exact"] else 0.85
        lang_mult = float(multilang_boost) if (float(multilang_boost) > 1.0 and c["non_dom_frac"] >= 0.35) else 1.0
        # Dampen raw size exponent slightly (^0.70) so one massive single-tool subset cannot crowd out diverse subsets
        rel_sz = (c["sz"] / max(1.0, mean_sz)) ** 0.70
        c["eff"] = rel_sz * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0) * align_mult * lang_mult * c["tool_cov"]
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(6, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        info["align_rules"][sub] = c["rule"]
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
        max_queue: int = 64,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        argdense_gamma: float = 1.5,
        ctx_warmup: int = 128,
        prefix_ramp_end: int = 4096,
        prefix_ramp_floor: float = 0.25,
        use_subprocess: bool = True,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.use_subprocess = bool(use_subprocess)
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self._argdense_gamma = max(0.0, float(argdense_gamma))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.prefix_ramp_end = max(0, int(prefix_ramp_end))
        self.prefix_ramp_floor = max(0.0, min(1.0, float(prefix_ramp_floor)))
        self.exclude_repos = set(exclude_repos_canon or ())

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._align_rules = {}
        self._rewriters = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._align_rules = dict(info.get("align_rules", {}))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._align_rules = dict(info.get("align_rules", {}))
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

        # Compile fast per-subset rewriters
        for sub, rule in self._align_rules.items():
            rw = _build_subset_rewriter(rule)
            if rw is not None:
                self._rewriters[sub] = rw

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(16, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._ipc_dir = None
        self._ctrl_mm = None
        self._ctrl_fd = -1

    def _can_use_subprocess(self) -> bool:
        return (
            self.use_subprocess
            and hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.ctok, "pat_str")
            and hasattr(self.ctok, "special_tokens")
            and hasattr(self.tagger, "canon_lut")
            and os.path.isfile(os.path.abspath(__file__))
        )

    def _write_ctrl_state(self) -> None:
        mm = self._ctrl_mm
        if mm is not None:
            try:
                _CTRL_STRUCT.pack_into(
                    mm,
                    0,
                    int(self._target_T),
                    int(round(float(self._argdense_gamma) * 1_000_000.0)),
                    1 if self._stop_evt.is_set() else 0,
                )
            except Exception:
                pass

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
            r = self._align_rules.get(sub) or {}
            if r.get("tool_map"):
                flags += "A"
            if r.get("target_sys_body"):
                flags += "M"
            if r.get("tr_json_key"):
                flags += "J"
            elif r.get("tr_strip_prefix"):
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._can_use_subprocess():
            try:
                shm_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
                self._ipc_dir = tempfile.mkdtemp(prefix=f"nanotb_ex_r{self.rank}_", dir=shm_base)
                ctrl_path = os.path.join(self._ipc_dir, "ctrl.bin")
                self._ctrl_fd = os.open(ctrl_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                os.write(self._ctrl_fd, b"\x00" * _CTRL_STRUCT.size)
                self._ctrl_mm = mmap.mmap(self._ctrl_fd, _CTRL_STRUCT.size, access=mmap.ACCESS_WRITE)
                self._write_ctrl_state()

                cfg_path = os.path.join(self._ipc_dir, "cfg.pkl")
                resolved_info = {
                    "weights": list(self._subset_weights),
                    "paths": dict(self._subset_paths),
                    "lang_sorted": sorted(self._lang_sorted_subs),
                    "strip_stub": sorted(self._strip_stub_subs),
                    "align_rules": dict(self._align_rules),
                    "require_res1": bool(self.require_res1),
                    "require_think": bool(self.require_think),
                    "require_tool_call": bool(self.require_tool_call),
                }
                worker_cfg = {
                    "tok": {
                        "pat_str": self.ctok.pat_str,
                        "mergeable_ranks": dict(self.ctok.mergeable_ranks),
                        "special_tokens": dict(self.ctok.special_tokens),
                        "system_bodies": dict(getattr(self.ctok, "system_bodies", None) or {}),
                        "vocab_size": int(self.ctok.vocab_size),
                        "bos_id": int(self.bos_id),
                        "eos_id": int(self.eos_id),
                    },
                    "tag": {
                        "sh_id": self.tagger.sh_id,
                        "eh_id": self.tagger.eh_id,
                        "eot_id": self.tagger.eot_id,
                        "asst_ids": list(self.tagger.asst_ids),
                        "user_ids": list(self.tagger.user_ids),
                        "sys_ids": list(self.tagger.sys_ids),
                        "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
                        "enabled": bool(self.tagger.enabled),
                    },
                    "train_dir": self.train_dir,
                    "rank": int(self.rank),
                    "world": int(self.world),
                    "seed": int(self.seed),
                    "resolved_info": resolved_info,
                    "exclude_repos_canon": sorted(self.exclude_repos),
                    "target_T": int(self._target_T),
                    "require_res1": bool(self.require_res1),
                    "require_think": bool(self.require_think),
                    "lang_sorted_stride": int(self.lang_sorted_stride),
                    "argdense_gamma": float(self._argdense_gamma),
                    "ctx_warmup": int(self.ctx_warmup),
                    "prefix_ramp_end": int(self.prefix_ramp_end),
                    "prefix_ramp_floor": float(self.prefix_ramp_floor),
                    "buckets": buckets,
                    "ctrl_path": ctrl_path,
                }
                with open(cfg_path, "wb") as fp:
                    pickle.dump(worker_cfg, fp, protocol=pickle.HIGHEST_PROTOCOL)

                w_env = os.environ.copy()
                w_env["OMP_NUM_THREADS"] = "1"
                w_env["OPENBLAS_NUM_THREADS"] = "1"
                w_env["MKL_NUM_THREADS"] = "1"
                w_env["CUDA_VISIBLE_DEVICES"] = ""
                script_path = os.path.abspath(__file__)

                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    proc = subprocess.Popen(
                        [sys.executable, "-I", script_path, "--worker", cfg_path, str(wid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        env=w_env,
                    )
                    self._procs.append(proc)
                    t = threading.Thread(
                        target=self._pipe_reader_loop,
                        args=(wid, sched, proc),
                        name=f"extra_ipc_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)

                self_ref = weakref.ref(self)
                atexit.register(lambda: (self_ref() is not None and self_ref().stop()))
                return True
            except Exception:
                self._cleanup_ipc()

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

    def set_argdense_gamma(self, g: float) -> None:
        self._argdense_gamma = max(0.0, float(g))
        self._write_ctrl_state()

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            self._write_ctrl_state()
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

    def _cleanup_ipc(self) -> None:
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self._procs:
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None
        if self._ctrl_fd >= 0:
            try:
                os.close(self._ctrl_fd)
            except OSError:
                pass
            self._ctrl_fd = -1
        if self._ipc_dir is not None:
            shutil.rmtree(self._ipc_dir, ignore_errors=True)
            self._ipc_dir = None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._write_ctrl_state()
        self._cleanup_ipc()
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
        rewriter = self._rewriters.get(sub)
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
                if rewriter is not None:
                    txt = rewriter(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _pick_qmc_offset(self, ids: np.ndarray, full_cats: np.ndarray, T: int, doc_seq: int, gamma: float) -> int:
        L = len(ids)
        max_lo = L - T
        if max_lo <= 0:
            return 0
        S = max(1, T // 2)
        n_win = (L - T + S - 1) // S + 1
        u = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
        if gamma <= 0.0 or n_win <= 1:
            w_idx = int(u * n_win) % n_win
            return 0 if w_idx == 0 else (max_lo if w_idx == n_win - 1 else w_idx * S)
        # O(L) prefix sum of scored `<tool_args>` tokens (cats 6 & 7) across eval-aligned windows
        is_arg = ((full_cats == 6) | (full_cats == 7)).astype(np.int32)
        cs = np.empty(L + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(is_arg, out=cs[1:])
        offs = np.empty(n_win, dtype=np.int64)
        cnts = np.empty(n_win, dtype=np.float64)
        sf_probe = min(max(0, self.ctx_warmup), T // 4)
        for w_i in range(n_win):
            off = 0 if w_i == 0 else (max_lo if w_i == n_win - 1 else w_i * S)
            offs[w_i] = off
            sf = min(sf_probe, off) if off > 0 else 0
            cnts[w_i] = float(cs[off + T] - cs[off + sf])
        pw = np.power(cnts, gamma)
        mean_pw = float(pw.mean())
        w = pw + (0.02 * mean_pw if mean_pw > 0.0 else 1.0)
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        sel = int(np.searchsorted(cdf, u, side="right"))
        if sel >= n_win:
            sel = n_win - 1
        return int(offs[sel])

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
                    gamma = float(self._argdense_gamma)
                    if L == T:
                        off = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif gamma > 0.0:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        off = self._pick_qmc_offset(ids, full_cats, T, doc_seq, gamma)
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T].copy()
                    w_elig = _make_prefix_ramp_u8(
                        T, off, self.ctx_warmup, self.prefix_ramp_end, self.prefix_ramp_floor
                    )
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

    def _pipe_reader_loop(self, wid: int, sched: list, proc: subprocess.Popen) -> None:
        got_any = False
        try:
            if proc.stdout is None:
                return
            fd = proc.stdout.fileno()
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.015)
                    continue
                hdr_b = _read_exact_fd(fd, _FRAME_HDR.size)
                if hdr_b is None:
                    break
                magic, frame_T, d_read, d_kept = _FRAME_HDR.unpack(hdr_b)
                if magic != _FRAME_MAGIC or frame_T <= 0 or frame_T > 262144:
                    break
                n_bytes = 6 * frame_T
                pay_b = _read_exact_fd(fd, n_bytes)
                if pay_b is None:
                    break
                got_any = True
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                if frame_T != int(self._target_T):
                    continue
                ids = np.frombuffer(pay_b, dtype=np.uint32, count=frame_T, offset=0).astype(np.int64)
                cats = np.frombuffer(pay_b, dtype=np.uint8, count=frame_T, offset=4 * frame_T).copy()
                elig = np.frombuffer(pay_b, dtype=np.uint8, count=frame_T, offset=5 * frame_T).copy()
                with self._lock:
                    if frame_T == int(self._target_T):
                        self._win_q.append((ids, cats, elig))
                        self.wins_produced += 1
        except BaseException:
            pass
        if not got_any and not self._stop_evt.is_set():
            self._producer_loop(wid, sched)

    def _worker_stdout_loop(self, wid: int, sched: list, ctrl_mm, out_buf) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003
        last_read = 0
        last_kept = 0

        def _sync_ctrl() -> bool:
            t_ctrl, g_x1e6, stop_flag = _CTRL_STRUCT.unpack_from(ctrl_mm, 0)
            if stop_flag != 0:
                self._stop_evt.set()
                return False
            if t_ctrl > 0:
                self._target_T = int(t_ctrl)
            self._argdense_gamma = max(0.0, float(g_x1e6) * 1e-6)
            return True

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=np.uint8)
            pack_pos = 0
            pack_T = T

        def _emit_ipc(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int) -> bool:
            nonlocal last_read, last_kept
            if not _sync_ctrl():
                return False
            d_read = max(0, int(self.docs_read - last_read))
            d_kept = max(0, int(self.docs_kept - last_kept))
            last_read = int(self.docs_read)
            last_kept = int(self.docs_kept)
            hdr = _FRAME_HDR.pack(_FRAME_MAGIC, int(T), d_read, d_kept)
            out_buf.write(hdr)
            out_buf.write(ids_1d.astype(np.uint32, copy=False).tobytes())
            out_buf.write(cats_1d.tobytes())
            out_buf.write(elig_1d.tobytes())
            out_buf.flush()
            return True

        try:
            while _sync_ctrl():
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                if not _sync_ctrl():
                    break
                T = int(self._target_T)
                if pack_T != T:
                    _reset_pack(T)

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    gamma = float(self._argdense_gamma)
                    if L == T:
                        off = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif gamma > 0.0:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        off = self._pick_qmc_offset(ids, full_cats, T, doc_seq, gamma)
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T].copy()
                    w_elig = _make_prefix_ramp_u8(
                        T, off, self.ctx_warmup, self.prefix_ramp_end, self.prefix_ramp_floor
                    )
                    if not _emit_ipc(w_ids, w_cats, w_elig, T):
                        break
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        if not _emit_ipc(pack_ids, pack_cats, pack_elig, T):
                            break
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = 255
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        if not _emit_ipc(pack_ids, pack_cats, pack_elig, T):
                            break
                        _reset_pack(T)
        except BaseException:
            return


def _read_exact_fd(fd: int, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        try:
            chunk = os.read(fd, n - got)
        except InterruptedError:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        c_len = len(chunk)
        mv[got : got + c_len] = chunk
        got += c_len
    return buf


class _FastTikTok:
    """CUDA-free, torch-free exact replica of `CopyTikTok` for isolated worker subprocesses."""

    def __init__(self, tok_cfg: dict):
        import tiktoken

        self.pat_str = tok_cfg["pat_str"]
        self.mergeable_ranks = tok_cfg["mergeable_ranks"]
        self.system_bodies = {str(k): int(v) for k, v in (tok_cfg.get("system_bodies") or {}).items()}
        self.special_tokens = dict(tok_cfg["special_tokens"])
        self.bos_id = int(tok_cfg["bos_id"])
        self.eos_id = int(tok_cfg["eos_id"])
        self.vocab_size = int(tok_cfg["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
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


class _FastTokenTagger:
    """Bit-exact torch-free replica of `ToolArgsTokenTagger.tag_session_slice` for worker subprocesses."""

    def __init__(self, tok: _FastTikTok, tag_cfg: dict):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tag_cfg["sh_id"]
        self.eh_id = tag_cfg["eh_id"]
        self.eot_id = tag_cfg["eot_id"]
        self.asst_ids = list(tag_cfg["asst_ids"])
        self.user_ids = list(tag_cfg["user_ids"])
        self.sys_ids = list(tag_cfg["sys_ids"])
        self.canon_lut = np.asarray(tag_cfg["canon_lut"], dtype=np.int64)
        self.enabled = bool(tag_cfg["enabled"])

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
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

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
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = _TAG_THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TAG_TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _TAG_ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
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

                full_cat[c_start : q + 1] = loc_cat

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

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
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

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _set_pdeathsig() -> None:
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(1, int(signal.SIGTERM), 0, 0, 0)
        except Exception:
            pass


def _run_subprocess_worker(cfg_path: str, wid: int) -> None:
    _set_pdeathsig()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with open(cfg_path, "rb") as fp:
        cfg = pickle.load(fp)
    buckets = cfg["buckets"]
    if wid < 0 or wid >= len(buckets) or not buckets[wid]:
        return
    ctrl_fd = os.open(cfg["ctrl_path"], os.O_RDONLY)
    ctrl_mm = mmap.mmap(ctrl_fd, _CTRL_STRUCT.size, access=mmap.ACCESS_READ)
    try:
        tok = _FastTikTok(cfg["tok"])
        tag = _FastTokenTagger(tok, cfg["tag"])
        stream = ExtraWindowStream(
            train_dir=cfg["train_dir"],
            ctok=tok,
            tagger=tag,
            rank=cfg["rank"],
            world=cfg["world"],
            seed=cfg["seed"],
            subsets="auto",
            discovered_info=cfg["resolved_info"],
            exclude_repos_canon=cfg["exclude_repos_canon"],
            max_queue=16,
            target_T=cfg["target_T"],
            require_res1=cfg["require_res1"],
            require_think=cfg["require_think"],
            lang_sorted_stride=cfg["lang_sorted_stride"],
            n_workers=1,
            argdense_gamma=cfg["argdense_gamma"],
            ctx_warmup=cfg["ctx_warmup"],
            prefix_ramp_end=cfg["prefix_ramp_end"],
            prefix_ramp_floor=cfg["prefix_ramp_floor"],
            use_subprocess=False,
        )
        stream._worker_stdout_loop(wid, buckets[wid], ctrl_mm, sys.stdout.buffer)
    finally:
        try:
            ctrl_mm.close()
        except Exception:
            pass
        try:
            os.close(ctrl_fd)
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _run_subprocess_worker(sys.argv[2], int(sys.argv[3]))

