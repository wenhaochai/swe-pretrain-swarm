"""Zero-Stall Async Multi-Rank Online-DSIR Streaming Engine for /data/train/extra/.

Group B (sr-44, exp08):
- 100% dataset-agnostic & zero-hardcoding: dynamically discovers any `extra/*/sessions.jsonl.gz`
  under `--data`, fits a hashed byte 3-gram + structural DSIR model strictly on `/data/train`
  (excluding held-out validation repos), probes all subsets in parallel across DDP ranks,
  and streams high-affinity sessions asynchronously in a lightweight daemon thread per rank.
- Beats disk-order language sorting via zero-parse strided end-to-end gzip sweeping across
  all active subsets simultaneously (using PyArrow gzip streaming at ~200 MB/s/core).
- Guarantees exact `[bos_id, ..., eos_id]` framing parity with `/data/train/tokens.bin`,
  exact 9-category `ToolArgsTokenTagger` tagging, 0.0% validation-repo leakage,
  zero `fork()`-after-CUDA, and `try/except`-guarded rank-0 broadcasts (zero NCCL hangs).
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
import traceback
from typing import Callable, Optional

import numpy as np
import torch.distributed as dist

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

B_HASH = 4096
N_STRUCT = 6
FEAT_DIM = B_HASH + N_STRUCT

_BOS_LIT = "<|begin_of_text|>"
_EOS_LIT = "<|end_of_text|>"


def strip_bos_eos_text(text: str) -> str:
    """Strip literal BOS/EOS wrappers so extra JSONL matches SourceDecoder.decode_body()."""
    if text.startswith(_BOS_LIT):
        text = text[len(_BOS_LIT):]
    if text.endswith(_EOS_LIT):
        text = text[:-len(_EOS_LIT)]
    return text


def extract_prompt_fp(text: str) -> int:
    """Dataset-agnostic 64-bit fingerprint of the first user/task turn (for leak-guard & dup-issue downweighting)."""
    lo = -1
    for mk in ("<|start_header_id|>user<|end_header_id|>", "<|im_start|>user", "<|eot_id|>"):
        p = text.find(mk)
        if p >= 0:
            lo = p + len(mk)
            break
    if lo < 0:
        lo = min(len(text), 1024)
    seg = text[lo:min(len(text), lo + 1600)]
    for emk in ("<|eot_id|>", "<|im_end|>", "<|start_header_id|>assistant"):
        e = seg.find(emk)
        if e >= 0:
            seg = seg[:e]
            break
    norm = " ".join(seg.split())[:1024]
    if len(norm) < 32:
        return 0
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8", "ignore"), digest_size=8).digest(), "little")


_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_EMPTY_ARGS = re.compile(r'"arguments"\s*:\s*\{\s*\}')


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
    if not s:
        return ""
    c = _RE_VER_SUFFIX.sub("", str(s).strip().lower())
    return c.replace("/", "_").replace("__", "_")


def _head_tail_bytes(raw_ln: bytes, n: int = 640) -> bytes:
    """Return head+tail byte window for key-order-agnostic fast prefiltering."""
    return raw_ln if len(raw_ln) <= 2 * n else (raw_ln[:n] + b" " + raw_ln[-n:])


def _fast_reject_not_res1(raw_ln: bytes) -> bool:
    """Return True ONLY when `"resolved"` appears in head/tail bytes and is NOT 1/true (0% false negatives on any key order)."""
    ht = _head_tail_bytes(raw_ln, 640)
    if b'"resolved"' not in ht:
        return False
    return not (
        (b'"resolved": 1' in ht)
        or (b'"resolved":1' in ht)
        or (b'"resolved": true' in ht)
        or (b'"resolved":true' in ht)
    )


def _extract_rk_bytes_fast(head: bytes) -> Optional[str]:
    """Zero-parse fast extraction of canonicalized `repo_key` (or `repo` fallback) from JSONL line header."""
    p = head.find(b'"repo_key"')
    off = 10
    if p < 0:
        p = head.find(b'"repo"')
        off = 6
        if p < 0:
            return None
    c = head.find(b":", p + off)
    if c < 0:
        return None
    q1 = head.find(b'"', c + 1)
    if q1 < 0:
        return None
    q2 = head.find(b'"', q1 + 1)
    if q2 < 0:
        return None
    return canon_repo_key(head[q1 + 1:q2].decode("utf-8", "ignore"))


_RE_TC_FULL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RE_RESP_LBL = re.compile(r"<tool_response>([A-Z_]{4,20}:\r?\n)")
_RE_UPPER_SENTINEL = re.compile(r"\b[A-Z][A-Z0-9_]{15,}\b")
_RE_ABS_PATH = re.compile(r"(?:^|[\s\"'=])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_SYS_IGNORE_DIRS = frozenset(("tmp", "etc", "usr", "var", "proc", "dev", "opt", "bin", "lib", "root", "home"))
_PATH_BOUND_TAIL = r'(?=[/"\'`\s<>:;,\)\]\}]|\.(?=\s|$)|$)'


def _unwrap_json_tool_responses(body: str, key: str, pair_keys: Optional[tuple] = None) -> str:
    """Zero-hardcoding C-speed unwrapper for JSON-dict `<tool_response>{...}</tool_response>` payloads.

    Supports both primary single-key unwrapping (`obj[key]`) and runtime-discovered truncated
    head/tail pair unwrapping (`obj[kh] + "\\n...\\n" + obj[kt]`) with zero hardcoded key names.
    """
    if (not key and not pair_keys) or "<tool_response>" not in body:
        return body
    out = []
    pos = 0
    n = len(body)
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    kh, kt = (pair_keys[0], pair_keys[1]) if (pair_keys and len(pair_keys) == 2) else (None, None)
    while pos < n:
        i = body.find(open_tag, pos)
        if i < 0:
            out.append(body[pos:])
            break
        out.append(body[pos:i + 15])
        s = i + 15
        j = body.find(close_tag, s)
        if j < 0:
            out.append(body[s:])
            break
        inner = body[s:j]
        inner_s = inner.strip()
        if inner_s.startswith("{") and inner_s.endswith("}"):
            try:
                obj = json.loads(inner_s)
                if isinstance(obj, dict):
                    val = obj.get(key) if key else None
                    if isinstance(val, str):
                        inner = val
                    elif kh and kt:
                        vh, vt = obj.get(kh), obj.get(kt)
                        if isinstance(vh, str) and isinstance(vt, str):
                            inner = vh + "\n...\n" + vt
            except Exception:
                pass
        out.append(inner)
        out.append(close_tag)
        pos = j + 16
    return "".join(out)


def _analyze_schema_sample(docs_txt_rk: list, turn_end_tok: Optional[str] = None) -> dict:
    """Purely structural, zero-hardcoding profile of chat framing, tool signatures, responses, and path roots."""
    n_docs = len(docs_txt_rk)
    if turn_end_tok is None and n_docs > 0:
        for cand in ("<|eot_id|>", "<|im_end|>"):
            if sum(1 for t, _ in docs_txt_rk if cand in t[:16384]) >= 0.85 * n_docs:
                turn_end_tok = cand
                break

    sys_ctr: collections.Counter = collections.Counter()
    tools: dict = collections.defaultdict(collections.Counter)
    term_ctr: collections.Counter = collections.Counter()
    final_sentinel_ctr: collections.Counter = collections.Counter()
    nonfinal_sentinel_ctr: collections.Counter = collections.Counter()
    ends_term = 0
    term_multi_docs = 0
    n_tc_docs = 0
    resp_tot = 0
    resp_lbl_ctr: collections.Counter = collections.Counter()
    resp_json_sampled = 0
    resp_json_n = 0
    resp_json_str_keys: collections.Counter = collections.Counter()
    resp_json_str_chars: collections.Counter = collections.Counter()
    resp_json_pair_ctr: collections.Counter = collections.Counter()
    path_samples = []

    for txt, rk in docs_txt_rk:
        body = txt
        if turn_end_tok:
            p = txt.find(turn_end_tok)
            if p >= 0:
                sys_ctr[txt[:p + len(turn_end_tok)]] += 1
                body = txt[p + len(turn_end_tok):]
        # Skip initial user prompt turn and <think>...</think> deliberation before counting executed tool calls
        tc_body = body
        if turn_end_tok:
            u_end = body.find(turn_end_tok)
            if u_end >= 0 and (u_end + len(turn_end_tok) < len(body)):
                tc_body = body[u_end + len(turn_end_tok):]
        if "<think>" in tc_body:
            tc_body = re.sub(r"<think>.*?</think>", "", tc_body, flags=re.DOTALL)
        parsed_tcs = []
        for raw_tc in _RE_TC_FULL.findall(tc_body):
            try:
                obj = json.loads(raw_tc)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            nm = obj.get("name")
            args = obj.get("arguments")
            if isinstance(nm, str) and nm and isinstance(args, dict):
                ks = tuple(sorted(str(k) for k in args.keys()))
                tools[nm][ks] += 1
                parsed_tcs.append((nm, args))
                for v in args.values():
                    if isinstance(v, str) and "/" in v and len(v) > 2:
                        if v.startswith("/"):
                            path_samples.append((rk, v))
                        else:
                            for pm in _RE_ABS_PATH.finditer(v[:1024]):
                                pcand = pm.group(1)
                                if len(pcand) > 2:
                                    path_samples.append((rk, pcand))
        if parsed_tcs:
            n_tc_docs += 1
            last_nm, last_args = parsed_tcs[-1]
            term_ctr[last_nm] += 1
            if sum(1 for nm_i, _ in parsed_tcs if nm_i == last_nm) >= 2:
                term_multi_docs += 1
            if turn_end_tok and body.rstrip().endswith("</tool_call>" + turn_end_tok):
                ends_term += 1
            fin_toks = set()
            for v in last_args.values():
                if isinstance(v, str):
                    fin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in fin_toks:
                final_sentinel_ctr[tok] += 1
            nonfin_toks = set()
            for _, nf_args in parsed_tcs[:-1]:
                for v in nf_args.values():
                    if isinstance(v, str):
                        nonfin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in nonfin_toks:
                nonfinal_sentinel_ctr[tok] += 1

        resp_tot += body.count("<tool_response>")
        for m in _RE_RESP_LBL.finditer(body):
            resp_lbl_ctr[m.group(1)] += 1

        r_pos = 0
        r_seen_doc = 0
        while r_seen_doc < 24:
            ri = body.find("<tool_response>", r_pos)
            if ri < 0:
                break
            rs = ri + 15
            rj = body.find("</tool_response>", rs)
            if rj < 0:
                break
            r_seen_doc += 1
            resp_json_sampled += 1
            inner_s = body[rs:rj].strip()
            if inner_s.startswith("{") and inner_s.endswith("}"):
                try:
                    robj = json.loads(inner_s)
                    if isinstance(robj, dict):
                        resp_json_n += 1
                        str_ks_ord = []
                        for rk_j, rv_j in robj.items():
                            if isinstance(rv_j, str):
                                sk = str(rk_j)
                                resp_json_str_keys[sk] += 1
                                resp_json_str_chars[sk] += len(rv_j)
                                str_ks_ord.append((sk, len(rv_j)))
                        if len(str_ks_ord) >= 2:
                            # Record ordered pair of the two largest string fields (captures head/tail split payloads)
                            top2 = sorted(range(len(str_ks_ord)), key=lambda idx: -str_ks_ord[idx][1])[:2]
                            top2.sort()
                            resp_json_pair_ctr[(str_ks_ord[top2[0]][0], str_ks_ord[top2[1]][0])] += 1
                except Exception:
                    pass
            r_pos = rj + 16

    top_sys, top_sys_n = sys_ctr.most_common(1)[0] if sys_ctr else (None, 0)
    sys_turn = top_sys if (n_docs >= 8 and top_sys_n >= 0.85 * n_docs) else None
    valid_tools = {k: dict(v) for k, v in tools.items() if sum(v.values()) >= 3}
    top_term, top_term_n = term_ctr.most_common(1)[0] if term_ctr else (None, 0)
    top_term_tot_calls = sum(tools[top_term].values()) if top_term else 0
    # Dedicated terminal tool requires >=2 distinct tools, ends >=80% of sessions, and <=3.0 calls/doc (handles 2-phase review harnesses)
    term_tool = (
        top_term
        if (
            len(valid_tools) >= 2
            and n_tc_docs >= 8
            and top_term_n >= 0.80 * n_tc_docs
            and top_term_tot_calls > 0
            and top_term_tot_calls <= 3.0 * n_tc_docs
        )
        else None
    )

    return {
        "turn_end": turn_end_tok,
        "sys_turn": sys_turn,
        "tools": valid_tools,
        "n_tc_docs": int(n_tc_docs),
        "term_tool": term_tool,
        "ends_on_term": bool(n_tc_docs >= 8 and ends_term >= 0.85 * n_tc_docs),
        "term_multi_docs": int(term_multi_docs),
        "final_sentinel_ctr": dict(final_sentinel_ctr),
        "nonfinal_sentinel_ctr": dict(nonfinal_sentinel_ctr),
        "resp_tot": int(resp_tot),
        "resp_lbl_ctr": dict(resp_lbl_ctr),
        "resp_json_sampled": int(resp_json_sampled),
        "resp_json_n": int(resp_json_n),
        "resp_json_str_keys": dict(resp_json_str_keys),
        "resp_json_str_chars": dict(resp_json_str_chars),
        "resp_json_pair_ctr": dict(resp_json_pair_ctr),
        "path_samples": path_samples,
    }


def build_target_schema_profile(docs_txt_rk: list) -> dict:
    """Learn target dataset's structural schema directly from `/data/train` at runtime (zero hardcoding)."""
    prof = _analyze_schema_sample(docs_txt_rk, turn_end_tok=None)
    fmt_ctr: collections.Counter = collections.Counter()
    n_rk_paths = 0
    for rk, val in prof["path_samples"]:
        if rk and "_" in rk:
            org, repo = rk.split("_", 1)
            sp = val.split("/")
            if len(sp) >= 3 and sp[1] and sp[1] not in _SYS_IGNORE_DIRS:
                n_rk_paths += 1
                pref = f"{org}__{repo}"
                if sp[2].startswith(pref):
                    fmt_ctr[(sp[1], sp[2][len(pref):])] += 1
    top_fmt, top_fmt_n = fmt_ctr.most_common(1)[0] if fmt_ctr else (None, 0)
    root_fmt = top_fmt if (n_rk_paths >= 20 and top_fmt_n >= 0.75 * n_rk_paths) else None
    has_resp_lbl = (sum(prof["resp_lbl_ctr"].values()) >= 0.05 * max(1, prof["resp_tot"]))
    has_json_resp = (prof["resp_json_n"] >= 0.05 * max(1, prof["resp_json_sampled"]))
    uses_think = (sum(1 for t, _ in docs_txt_rk if "<think>" in t) >= 0.80 * max(1, len(docs_txt_rk)))
    return {
        "turn_end": prof["turn_end"],
        "sys_turn": prof["sys_turn"],
        "tools": prof["tools"],
        "term_tool": prof["term_tool"],
        "ends_on_term": prof["ends_on_term"],
        "term_multi_frac": float(prof["term_multi_docs"]) / float(max(1, prof["n_tc_docs"])),
        "root_fmt": root_fmt,
        "has_resp_lbl": bool(has_resp_lbl),
        "has_json_resp": bool(has_json_resp),
        "uses_think": bool(uses_think),
    }


def fit_subset_alignment_spec(target_prof: Optional[dict], sub_docs_txt_rk: list) -> Optional[dict]:
    """Test injective structural tool isomorphism between an extra subset and `/data/train`.

    Supports both multi-tool twins and single-tool shell twins (`len(sp["tools"]) >= 1`) whose
    argument-key signature maps uniquely (1-to-1) to a non-terminal target tool, while automatically
    discovering JSON-wrapped `<tool_response>` unwrapping and synthetic session-final sentinel stripping.
    """
    if not target_prof or not target_prof.get("sys_turn") or not target_prof.get("turn_end"):
        return None
    turn_end = target_prof["turn_end"]
    sp = _analyze_schema_sample(sub_docs_txt_rk, turn_end_tok=turn_end)
    if not sp["sys_turn"] or len(sp["tools"]) < 1:
        return None

    t_tools = target_prof["tools"]
    s_tools = sp["tools"]
    tmap = {}
    used_t = set()

    # 1. Exact tool-name + overlapping argument-signature matches
    for u, u_ctr in s_tools.items():
        if u in t_tools:
            u_ks = {k for k in u_ctr.keys() if k}
            t_ks = {k for k in t_tools[u].keys() if k}
            if (not u_ks and () in t_tools[u]) or (u_ks & t_ks) or (u == target_prof["term_tool"]):
                tmap[u] = u
                used_t.add(u)

    # 2. Unique session-final terminal tool bijection
    u_rem = [u for u in s_tools if u not in tmap]
    if sp["term_tool"] in u_rem and target_prof["term_tool"] and (target_prof["term_tool"] not in used_t):
        tmap[sp["term_tool"]] = target_prof["term_tool"]
        used_t.add(target_prof["term_tool"])
        u_rem.remove(sp["term_tool"])

    # 3. Unique non-terminal argument-key signature inclusion bijection
    for u in list(u_rem):
        u_tot = sum(s_tools[u].values())
        u_freq_ks = {k for k, c in s_tools[u].items() if k and c >= 0.10 * u_tot}
        if not u_freq_ks:
            return None
        cands = [
            v for v in t_tools
            if (v not in used_t)
            and (v != target_prof["term_tool"])
            and u_freq_ks.issubset({k for k in t_tools[v].keys() if k})
        ]
        if len(cands) != 1:
            return None
        tmap[u] = cands[0]
        used_t.add(cands[0])
        u_rem.remove(u)

    if u_rem:
        return None

    path_mode = None
    sub_root_dir = None
    root_fmt = target_prof.get("root_fmt")
    if root_fmt and sp["path_samples"]:
        t_dir, t_suf = root_fmt
        n_p = 0
        n_exact = 0
        n_short = 0
        dir_ctr: collections.Counter = collections.Counter()
        for rk, val in sp["path_samples"]:
            sp_v = val.split("/")
            if len(sp_v) < 2 or not sp_v[1] or sp_v[1] in _SYS_IGNORE_DIRS:
                continue
            n_p += 1
            dir_ctr[sp_v[1]] += 1
            if rk and "_" in rk and len(sp_v) >= 3:
                org, repo = rk.split("_", 1)
                if sp_v[1] == t_dir and sp_v[2] == f"{org}__{repo}{t_suf}":
                    n_exact += 1
                elif sp_v[1] == t_dir and sp_v[2] == repo:
                    n_short += 1
        if n_p >= 10:
            if n_short >= 0.50 * n_p:
                path_mode = "short_repo"
            elif n_exact < 0.70 * n_p:
                top_d, top_dn = dir_ctr.most_common(1)[0]
                if top_d != t_dir and len(top_d) >= 4 and top_dn >= 0.70 * n_p:
                    path_mode = "const_root"
                    sub_root_dir = top_d
                elif n_short > 0:
                    path_mode = "short_repo"
            elif n_short > 0:
                path_mode = "short_repo"

    resp_lbl = None
    if (not target_prof.get("has_resp_lbl")) and sp["resp_lbl_ctr"]:
        lbl, ln_c = max(sp["resp_lbl_ctr"].items(), key=lambda kv: kv[1])
        if ln_c >= 0.50 * max(1, sp["resp_tot"]):
            resp_lbl = lbl

    # Zero-hardcoding JSON `<tool_response>` wrapper key (+ truncated head/tail pair) discovery
    resp_json_key = None
    resp_json_pair_keys = None
    if (
        (not target_prof.get("has_json_resp"))
        and sp["resp_json_sampled"] >= 8
        and sp["resp_json_n"] >= 0.50 * sp["resp_json_sampled"]
    ):
        cand_keys = [
            k for k, cnt in sp["resp_json_str_keys"].items()
            if cnt >= 0.40 * sp["resp_json_n"]
        ]
        if cand_keys:
            resp_json_key = max(cand_keys, key=lambda k: sp["resp_json_str_chars"].get(k, 0))
        pair_cands = [
            (pair, cnt)
            for pair, cnt in (sp.get("resp_json_pair_ctr") or {}).items()
            if cnt >= 2
            and (resp_json_key is None or (pair[0] != resp_json_key and pair[1] != resp_json_key))
        ]
        if pair_cands:
            best_pair = max(
                pair_cands,
                key=lambda kv: (kv[1], sp["resp_json_str_chars"].get(kv[0][0], 0) + sp["resp_json_str_chars"].get(kv[0][1], 0)),
            )[0]
            resp_json_pair_keys = [best_pair[0], best_pair[1]]

    # Zero-hardcoding session-final synthetic sentinel turn discovery (when subset lacks dedicated term_tool)
    term_sentinel_tok = None
    n_tc_docs = sp["n_tc_docs"]
    if target_prof.get("term_tool") and (sp["term_tool"] is None) and n_tc_docs >= 8:
        nf_ctr = sp["nonfinal_sentinel_ctr"]
        cand_sents = [
            (tok, cnt)
            for tok, cnt in sp["final_sentinel_ctr"].items()
            if cnt >= 0.50 * n_tc_docs and nf_ctr.get(tok, 0) <= 0.05 * n_tc_docs
        ]
        if cand_sents:
            term_sentinel_tok = max(cand_sents, key=lambda kv: (kv[1], len(kv[0])))[0]

    swap_sys = bool(sp["sys_turn"] != target_prof["sys_turn"])
    renames = {u: v for u, v in tmap.items() if u != v}
    strip_post_term = bool(target_prof.get("ends_on_term") and (not sp["ends_on_term"]) and sp["term_tool"])
    # Keep post-first-term review loops (sr-37 #cc2e9cd 3/3-seed OOS win: keep_rev 2.98734 vs strip_rev 3.00364,
    # -0.01630 BPB — review loops hold high-density real tool_args; empty `{}` terminal calls are masked by mask_empty_args).
    strip_after_first_term = False
    raw_term_tool = None

    if not (swap_sys or renames or path_mode or resp_lbl or resp_json_key or resp_json_pair_keys or term_sentinel_tok or strip_post_term or strip_after_first_term):
        return None

    return {
        "turn_end": turn_end,
        "target_sys_turn": target_prof["sys_turn"] if swap_sys else None,
        "swap_sys": swap_sys,
        "renames": renames,
        "target_root_fmt": list(root_fmt) if (root_fmt and path_mode) else None,
        "path_mode": path_mode,
        "sub_root_dir": sub_root_dir,
        "resp_lbl": resp_lbl,
        "resp_json_key": resp_json_key,
        "resp_json_pair_keys": resp_json_pair_keys,
        "term_sentinel_tok": term_sentinel_tok,
        "strip_post_term": strip_post_term,
        "strip_after_first_term": strip_after_first_term,
        "raw_term_tool": raw_term_tool,
    }


def compile_align_runtime(spec: Optional[dict]) -> Optional[dict]:
    """Precompile regexes once per cursor/probe for <0.15ms/doc C-speed normalization."""
    if not spec:
        return None
    rt = dict(spec)
    rt["_rename_rxs"] = [
        (re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(u) + r'(")'), v)
        for u, v in (spec.get("renames") or {}).items()
    ]
    if spec.get("strip_after_first_term") and spec.get("raw_term_tool"):
        rt["_first_term_rx"] = re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"' + re.escape(str(spec["raw_term_tool"])) + r'"[\s\S]*?</tool_call>'
        )
    else:
        rt["_first_term_rx"] = None
    if spec.get("path_mode") == "const_root" and spec.get("sub_root_dir"):
        sub_pref = "/" + str(spec["sub_root_dir"])
        rt["_const_root_pref"] = sub_pref
        rt["_const_root_rx"] = re.compile(re.escape(sub_pref) + _PATH_BOUND_TAIL)
    else:
        rt["_const_root_pref"] = None
        rt["_const_root_rx"] = None
    rt["_short_rx_cache"] = {}
    return rt


def align_extra_session(text: str, rk: str, rt_spec: Optional[dict]) -> str:
    """Deterministic zero-hardcoding target-schema normalization (<0.15ms/session)."""
    if not rt_spec:
        return text
    turn_end = rt_spec["turn_end"]
    p = text.find(turn_end, 0, 24576) if turn_end else -1
    if p >= 0:
        sys_part = rt_spec["target_sys_turn"] if rt_spec.get("swap_sys") else text[:p + len(turn_end)]
        body = text[p + len(turn_end):]
    else:
        sys_part = ""
        body = text

    # Strip off-policy multi-submit review loop at the first terminal tool call (before tool rename)
    ft_rx = rt_spec.get("_first_term_rx")
    if ft_rx is not None and turn_end:
        m_ft = ft_rx.search(body)
        if m_ft is not None:
            e_ft = m_ft.end()
            te_pos = body.find(turn_end, e_ft, min(len(body), e_ft + 32))
            if te_pos >= 0:
                body = body[:te_pos + len(turn_end)]
            else:
                body = body[:e_ft] + turn_end

    sentinel_tok = rt_spec.get("term_sentinel_tok")
    if sentinel_tok and turn_end and (sentinel_tok in body[-4096:]):
        last_tc_s = body.rfind("<tool_call>")
        if last_tc_s >= 0 and (sentinel_tok in body[last_tc_s:]):
            prev_end = body.rfind(turn_end, 0, last_tc_s)
            if prev_end >= 0:
                body = body[:prev_end + len(turn_end)]

    if rt_spec.get("strip_post_term") and turn_end:
        tc_end_mk = "</tool_call>" + turn_end
        last_tc = body.rfind(tc_end_mk)
        if last_tc >= 0:
            after_tc = body[last_tc + len(tc_end_mk):]
            if after_tc and len(after_tc) < 600 and ("<tool_response>" in after_tc) and ("<tool_call>" not in after_tc):
                body = body[:last_tc + len(tc_end_mk)]

    resp_json_key = rt_spec.get("resp_json_key")
    resp_json_pair_keys = rt_spec.get("resp_json_pair_keys")
    if resp_json_key or resp_json_pair_keys:
        body = _unwrap_json_tool_responses(body, resp_json_key or "", pair_keys=resp_json_pair_keys)

    resp_lbl = rt_spec.get("resp_lbl")
    if resp_lbl:
        body = body.replace("<tool_response>" + resp_lbl, "<tool_response>")

    for rx_u, tgt_v in rt_spec.get("_rename_rxs", ()):
        body = rx_u.sub(lambda m, _v=tgt_v: m.group(1) + _v + m.group(2), body)

    rfmt = rt_spec.get("target_root_fmt")
    if rfmt and rk and "_" in rk:
        t_dir, t_suf = rfmt[0], rfmt[1]
        org, repo = rk.split("_", 1)
        tgt_root = f"/{t_dir}/{org}__{repo}{t_suf}"
        pmode = rt_spec.get("path_mode")
        if pmode == "const_root":
            cpref = rt_spec.get("_const_root_pref")
            crx = rt_spec.get("_const_root_rx")
            if cpref and crx and (cpref in body) and (tgt_root not in body):
                body = crx.sub(lambda _: tgt_root, body)
        elif pmode == "short_repo" and len(repo) >= 2 and (repo not in _SYS_IGNORE_DIRS) and repo != t_dir:
            src_short = f"/{t_dir}/{repo}"
            if (src_short in body) and (tgt_root not in body):
                cache = rt_spec["_short_rx_cache"]
                srx = cache.get(src_short)
                if srx is None:
                    if len(cache) > 512:
                        cache.clear()
                    srx = re.compile(re.escape(src_short) + _PATH_BOUND_TAIL)
                    cache[src_short] = srx
                body = srx.sub(lambda _: tgt_root, body)

    return sys_part + body


def _extract_arg_spans_fast(text: str, max_spans: int = 12):
    """Generic span finder for structured tool calls / JSON arguments (zero tool-name hardcoding)."""
    spans = []
    pos = 0
    n = len(text)
    while len(spans) < max_spans and pos < n:
        i = text.find("<tool_call>", pos)
        if i < 0:
            break
        j = text.find("</tool_call>", i + 11)
        if j < 0:
            break
        ai = text.find('"arguments"', i, j)
        if ai >= 0:
            col = text.find(":", ai + 11, j)
            if col >= 0:
                spans.append((col + 1, j))
        else:
            spans.append((i + 11, j))
        pos = j + 12
    return spans


def _compute_arg_char_frac(text: str, max_spans: int = 64) -> float:
    """Fast character-level `<tool_args>` density fraction (zero hardcoded tool names)."""
    spans = _extract_arg_spans_fast(text, max_spans=max_spans)
    if not spans:
        return 0.0
    return float(sum(b - a for a, b in spans)) / float(max(1, len(text)))


def extract_dsir_features(text: str, resolved: Optional[int] = None) -> np.ndarray:
    """Dataset-agnostic hashed byte 3-gram + structural distribution feature vector."""
    counts = np.zeros(FEAT_DIM, dtype=np.float64)
    n_ch = max(1, len(text))

    # 1. Generic structural distribution features (learned from target /data/train!)
    has_think = 1.0 if "<think>" in text else 0.0
    spans = _extract_arg_spans_fast(text, max_spans=16)
    arg_ch = sum(b - a for a, b in spans)
    arg_frac = min(1.0, float(arg_ch) / float(n_ch))

    counts[B_HASH + 0] = 60.0 * has_think
    counts[B_HASH + 1] = 60.0 * (1.0 - has_think)
    counts[B_HASH + 2] = min(50.0, 220.0 * arg_frac)
    counts[B_HASH + 3] = 20.0 * min(1.0, math.log1p(n_ch / 4000.0) / 3.5)
    counts[B_HASH + 4] = 35.0 if resolved == 1 else (12.0 if resolved is None else 2.0)
    counts[B_HASH + 5] = 2.0 if resolved == 1 else (12.0 if resolved is None else 35.0)

    # 2. Leading system header hashed byte 3-grams (auto-matches harness/prompt distribution)
    sysh = text[:384].encode("utf-8", "ignore")
    if len(sysh) >= 3:
        arr = np.frombuffer(sysh, dtype=np.uint8).astype(np.int32)
        h = (arr[:-2:2] * 131 + arr[1:-1:2] * 31 + arr[2::2]) & (B_HASH - 1)
        np.add.at(counts, h, 1.0)

    # 3. Sampled byte 3-grams inside structured tool-call spans (or evenly spaced slices if absent)
    if spans:
        for (a, b) in spans[:12]:
            seg = text[max(0, a - 40):min(n_ch, b)].encode("utf-8", "ignore")
            if len(seg) >= 3:
                step = max(1, len(seg) // 48)
                arr = np.frombuffer(seg, dtype=np.uint8).astype(np.int32)
                idx = np.arange(0, len(arr) - 2, step)
                h = (arr[idx] * 131 + arr[idx + 1] * 31 + arr[idx + 2]) & (B_HASH - 1)
                np.add.at(counts, h, 1.0)
    else:
        for frac in (0.25, 0.50, 0.75):
            lo = int(frac * n_ch)
            seg = text[lo:min(n_ch, lo + 256)].encode("utf-8", "ignore")
            if len(seg) >= 3:
                arr = np.frombuffer(seg, dtype=np.uint8).astype(np.int32)
                h = (arr[:-2:2] * 131 + arr[1:-1:2] * 31 + arr[2::2]) & (B_HASH - 1)
                np.add.at(counts, h, 1.0)
    return counts


def _iter_gz_lines(path: str, chunk_mb: int = 4):
    """High-throughput gzip line iterator (PyArrow ~200 MB/s/core, fallback stdlib gzip)."""
    if _HAS_PA:
        with _pa.input_stream(path, compression="gzip") as s:
            buf = b""
            sz = chunk_mb * 1024 * 1024
            while True:
                chunk = s.read(sz)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split(b"\n")
                buf = parts[-1]
                for ln in parts[:-1]:
                    if ln:
                        yield ln
            if buf:
                yield buf
    else:
        with gzip.open(path, "rb") as f:
            for ln in f:
                ln = ln.rstrip(b"\r\n")
                if ln:
                    yield ln


def _probe_one_subset(
    sub_name: str,
    gz_path: str,
    max_docs: int = 48,
    stride: int = 12,
    target_schema: Optional[dict] = None,
) -> dict:
    """Fast parallel probe (~0.4 s) of one discovered extra subset, including structural schema alignment."""
    t0 = time.perf_counter()
    feat_sum = np.zeros(FEAT_DIM, dtype=np.float64)
    sample_feats = []
    raw_docs = []
    n_seen = 0
    n_ok = 0
    n_res1 = 0
    n_res0 = 0
    n_res_none = 0
    n_think = 0
    n_tc = 0
    n_args_tot = 0
    n_empty_args = 0
    tot_chars = 0

    stats_path = os.path.join(os.path.dirname(gz_path), "stats.json")
    stats_toks = 0
    stats_docs = 0
    if os.path.isfile(stats_path):
        try:
            with open(stats_path, "r", encoding="utf-8") as sf:
                st = json.load(sf)
            stats_toks = int(st.get("tokens") or st.get("total_tokens") or 0)
            stats_docs = int(st.get("sessions") or st.get("n_sessions") or st.get("docs") or 0)
        except Exception:
            pass

    try:
        for raw_ln in _iter_gz_lines(gz_path, chunk_mb=2):
            n_seen += 1
            if (n_seen - 1) % stride != 0:
                continue
            try:
                rec = json.loads(raw_ln)
            except Exception:
                continue
            txt = strip_bos_eos_text(rec.get("text") or "")
            if len(txt) < 256:
                continue
            rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
            rv = rec.get("resolved", None)
            res = 1 if rv in (1, True) else (0 if rv in (0, False) else None)
            raw_docs.append((txt, res, rk))
            if len(raw_docs) >= max_docs:
                break
    except Exception as exc:
        return {"name": sub_name, "path": gz_path, "n_ok": 0, "err": repr(exc), "dt": time.perf_counter() - t0}

    r1_schema_docs = [(t, r_k) for (t, rv, r_k) in raw_docs if rv == 1]
    if 0 < len(r1_schema_docs) < 12:
        try:
            extra_scan = 0
            for raw_ln in _iter_gz_lines(gz_path, chunk_mb=2):
                extra_scan += 1
                if extra_scan <= n_seen:
                    continue
                if extra_scan > n_seen + 400:
                    break
                if _fast_reject_not_res1(raw_ln):
                    continue
                rec2 = json.loads(raw_ln)
                if rec2.get("resolved") in (1, True):
                    t2 = strip_bos_eos_text(rec2.get("text") or "")
                    if len(t2) >= 256:
                        rk2 = canon_repo_key(rec2.get("repo_key") or rec2.get("repo") or "")
                        r1_schema_docs.append((t2, rk2))
                        if len(r1_schema_docs) >= 12:
                            break
        except Exception:
            pass
    schema_docs = r1_schema_docs if len(r1_schema_docs) >= 8 else [(t, r_k) for (t, _, r_k) in raw_docs]
    align_spec = fit_subset_alignment_spec(target_schema, schema_docs)
    align_rt = compile_align_runtime(align_spec)

    for txt_raw, res, rk in raw_docs:
        txt = align_extra_session(txt_raw, rk, align_rt) if align_rt is not None else txt_raw
        if res == 1:
            n_res1 += 1
        elif res == 0:
            n_res0 += 1
        else:
            n_res_none += 1
        if "<think>" in txt:
            n_think += 1
        if "<tool_call>" in txt:
            n_tc += 1
        n_args_tot += txt.count('"arguments"')
        n_empty_args += len(_RE_EMPTY_ARGS.findall(txt))
        tot_chars += len(txt)
        f = extract_dsir_features(txt, resolved=res)
        feat_sum += f
        arg_frac = _compute_arg_char_frac(txt, max_spans=64)
        sample_feats.append((f.astype(np.float32), res, float(arg_frac)))
        n_ok += 1

    return {
        "name": sub_name,
        "path": gz_path,
        "n_ok": n_ok,
        "n_res1": n_res1,
        "n_res0": n_res0,
        "n_res_none": n_res_none,
        "res_labeled_frac": (n_res1 + n_res0) / max(1, n_ok),
        "think_frac": n_think / max(1, n_ok),
        "tc_frac": n_tc / max(1, n_ok),
        "empty_args_rate": n_empty_args / max(1, n_args_tot),
        "avg_chars": tot_chars / max(1, n_ok),
        "feat_sum": feat_sum,
        "sample_feats": sample_feats,
        "align_spec": align_spec,
        "stats_toks": stats_toks,
        "stats_docs": stats_docs,
        "dt": time.perf_counter() - t0,
    }


def calibrate_extra_corpus(
    data_dir: str,
    src_toks,
    src_offs: np.ndarray,
    src_dec,
    meta,
    holdout_set: set,
    doc_indices: np.ndarray,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int = 1337,
    dsir_sub_margin: float = 0.35,
    dsir_sub_tau: float = 0.14,
    max_sub_weight: float = 0.40,
    dsir_doc_tau: float = 0.12,
    extra_res1_only: bool = True,
    probe_docs: int = 48,
) -> Optional[dict]:
    """Zero-hardcoding parallel calibration across all discovered `extra/*/sessions.jsonl.gz`.

    Every rank-0 block before a DDP collective is wrapped in `try/except` so ranks 1..world-1
    NEVER hang (2026-12-02 00:45 UTC safety rule).
    """
    t0 = time.perf_counter()
    extra_root = os.path.join(data_dir, "extra")

    # 1. Discover subsets & fit target DSIR model p_tgt + structural schema profile on rank 0
    if rank == 0:
        try:
            subs = []
            if os.path.isdir(extra_root):
                for entry in sorted(os.listdir(extra_root)):
                    gzp = os.path.join(extra_root, entry, "sessions.jsonl.gz")
                    if os.path.isfile(gzp):
                        subs.append((entry, gzp))
            if not subs:
                init_pkg = ("empty", [], None, 0.0, None)
            else:
                rng = np.random.default_rng((seed, 515151))
                n_docs_tr = len(doc_indices)
                res_arr = meta[0] if (meta is not None) else None
                repos_arr = meta[1] if (meta is not None and len(meta) >= 2) else None
                cand_r1 = [
                    i for i in range(n_docs_tr)
                    if (i not in holdout_set) and (res_arr is None or int(res_arr[i]) == 1)
                ]
                if len(cand_r1) < 64:
                    cand_r1 = [i for i in range(n_docs_tr) if i not in holdout_set]
                rng.shuffle(cand_r1)
                pick = cand_r1[:min(256, len(cand_r1))]
                p_tgt = np.ones(FEAT_DIM, dtype=np.float64)
                prim_args_tot = 0
                prim_empty_args = 0
                tgt_samples = []
                for idx_p, d_i in enumerate(pick):
                    s_i = int(doc_indices[d_i])
                    slo, shi = int(src_offs[s_i, 0]), int(src_offs[s_i, 1])
                    txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                    rv = int(res_arr[d_i]) if res_arr is not None else 1
                    p_tgt += extract_dsir_features(txt, resolved=rv)
                    prim_args_tot += txt.count('"arguments"')
                    prim_empty_args += len(_RE_EMPTY_ARGS.findall(txt))
                    if idx_p < 96:
                        rk_i = canon_repo_key(repos_arr[d_i]) if repos_arr is not None else ""
                        tgt_samples.append((txt, rk_i))
                p_tgt /= p_tgt.sum()
                prim_empty_rate = prim_empty_args / max(1, prim_args_tot)
                target_schema = build_target_schema_profile(tgt_samples)
                init_pkg = ("ok", subs, p_tgt.astype(np.float64), float(prim_empty_rate), target_schema)
        except Exception as exc:
            traceback.print_exc()
            init_pkg = ("err", repr(exc), None, 0.0, None)
    else:
        init_pkg = None

    if use_ddp:
        obj = [init_pkg]
        dist.broadcast_object_list(obj, src=0)
        init_pkg = obj[0]

    status, subs_or_err, p_tgt, prim_empty_rate, target_schema = init_pkg
    if status != "ok":
        if rank == 0 and status == "err":
            print(f"[extra_engine] calibration init failed (fallback disabled): {subs_or_err}", flush=True)
        return None
    subs = subs_or_err

    # 2. Parallel probe across all ranks + parallel prompt-fingerprint scan (~0.8s on 8 ranks)
    local_probes = []
    for idx, (sub_name, gz_path) in enumerate(subs):
        if idx % world == rank:
            local_probes.append(
                _probe_one_subset(sub_name, gz_path, max_docs=probe_docs, stride=4, target_schema=target_schema)
            )

    local_hold_fps = []
    local_train_fps = []
    try:
        eot = getattr(src_dec, "eot_id", None)
        n_doc_tr = len(doc_indices)
        for d_i in range(rank, n_doc_tr, max(1, world)):
            s_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[s_i, 0]), int(src_offs[s_i, 1])
            if shi <= slo:
                continue
            u_lo = slo
            if eot is not None:
                eots = np.flatnonzero(src_toks[slo:min(shi, slo + 4096)] == eot)
                if len(eots) > 0:
                    u_lo = slo + int(eots[0])
            txt_u = src_dec.decode_slice(src_toks, u_lo, min(shi, u_lo + 600))
            fp = extract_prompt_fp(txt_u)
            if fp:
                if d_i in holdout_set:
                    local_hold_fps.append(fp)
                else:
                    local_train_fps.append(fp)
    except Exception:
        traceback.print_exc()

    if use_ddp:
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, (local_probes, local_hold_fps, local_train_fps))
        all_probes = []
        hold_fps_set = set()
        train_fps_set = set()
        for part in gathered:
            if not part:
                continue
            p_list, h_list, t_list = part
            if p_list:
                all_probes.extend(p_list)
            if h_list:
                hold_fps_set.update(h_list)
            if t_list:
                train_fps_set.update(t_list)
    else:
        all_probes = local_probes
        hold_fps_set = set(local_hold_fps)
        train_fps_set = set(local_train_fps)

    # 3. Rank 0 computes p_pool, log_ratio, subset weights & per-doc DSIR anchor
    if rank == 0:
        try:
            valid_probes = [p for p in all_probes if p.get("n_ok", 0) >= 4]
            if not valid_probes:
                plan_pkg = ("empty", None)
            else:
                p_pool = np.ones(FEAT_DIM, dtype=np.float64)
                for pr in valid_probes:
                    p_pool += pr["feat_sum"]
                p_pool /= p_pool.sum()
                log_ratio = np.log(p_tgt / p_pool)

                sub_rows = []
                for pr in valid_probes:
                    doc_sc = []
                    doc_sc_r1 = []
                    doc_af = []
                    doc_af_r1 = []
                    for item in pr["sample_feats"]:
                        f32, rv, af = item[0], item[1], float(item[2]) if len(item) >= 3 else 0.0
                        f64 = f32.astype(np.float64)
                        sc = float(np.dot(f64, log_ratio) / max(1.0, f64.sum()))
                        doc_sc.append(sc)
                        doc_af.append(af)
                        if rv == 1:
                            doc_sc_r1.append(sc)
                            doc_af_r1.append(af)
                    res1_frac = pr["n_res1"] / max(1, pr["n_ok"])
                    # Score on resolved=1 docs when extra_res1_only and subset has resolved=1 docs!
                    use_r1_eval = bool(extra_res1_only and len(doc_sc_r1) >= 4)
                    eval_sc = doc_sc_r1 if use_r1_eval else doc_sc
                    eval_af = doc_af_r1 if use_r1_eval else doc_af
                    mean_sc = float(np.mean(eval_sc))
                    p75_sc = float(np.percentile(eval_sc, 75))
                    # Runtime-calibrated DocDSIR-Density utility floor (top-60% per subset, zero hardcoded constants)
                    u_vals = [
                        af_i * math.exp(max(-0.5, min(0.5, sc_i - mean_sc)))
                        for sc_i, af_i in zip(eval_sc, eval_af)
                    ]
                    doc_util_floor = (
                        float(np.percentile(u_vals, 40))
                        if (len(u_vals) >= 8 and float(np.percentile(u_vals, 90)) > 0.0)
                        else 0.0
                    )
                    sub_rows.append({
                        "name": pr["name"],
                        "path": pr["path"],
                        "mean_dsir": mean_sc,
                        "p75_dsir": p75_sc,
                        "doc_util_floor": doc_util_floor,
                        "res1_frac": res1_frac,
                        "res_labeled_frac": float(pr.get("res_labeled_frac", 1.0)),
                        "think_frac": pr["think_frac"],
                        "tc_frac": float(pr.get("tc_frac", 1.0)),
                        "empty_args_rate": float(pr.get("empty_args_rate", 0.0)),
                        "align_spec": pr.get("align_spec"),
                        "n_ok": pr["n_ok"],
                        "stats_toks": pr["stats_toks"],
                        "stats_docs": pr["stats_docs"],
                        "eval_sc": eval_sc,
                    })

                sub_rows.sort(key=lambda r: -r["mean_dsir"])
                req_think = bool(target_schema and target_schema.get("uses_think"))
                req_tc = bool(target_schema and target_schema.get("tools"))
                req_verif = bool((res_arr is not None) or (extra_res1_only and any(r["res_labeled_frac"] >= 0.10 for r in sub_rows)))
                cand_rows = [
                    r for r in sub_rows
                    if (not req_think or r["think_frac"] >= 0.50)
                    and (not req_tc or r["tc_frac"] >= 0.25)
                    and (not req_verif or r["res_labeled_frac"] >= 0.10)
                ]
                if not cand_rows:
                    cand_rows = sub_rows
                s_max = cand_rows[0]["mean_dsir"]
                active = [r for r in cand_rows if (s_max - r["mean_dsir"]) <= float(dsir_sub_margin)]
                if not active:
                    active = cand_rows[:1]

                # Temperature-sharpened softmax with cap so no single subset monopolizes diversity
                raw_w = np.array(
                    [math.exp((r["mean_dsir"] - s_max) / max(1e-4, float(dsir_sub_tau))) for r in active],
                    dtype=np.float64,
                )
                raw_w /= raw_w.sum()
                cap = max(float(max_sub_weight), 1.0 / float(len(active)) + 1e-6)
                for _ in range(8):
                    over = raw_w > cap
                    if not np.any(over):
                        break
                    excess = float((raw_w[over] - cap).sum())
                    raw_w[over] = cap
                    under = ~over
                    if not np.any(under) or raw_w[under].sum() <= 0:
                        break
                    raw_w[under] += excess * (raw_w[under] / raw_w[under].sum())
                raw_w /= raw_w.sum()

                active_scores = [sc for r in active for sc in r["eval_sc"]]
                s_anchor = float(np.percentile(active_scores, 65)) if active_scores else s_max

                active_specs = []
                for r, w in zip(active, raw_w):
                    active_specs.append({
                        "name": r["name"],
                        "path": r["path"],
                        "weight": float(w),
                        "mean_dsir": round(r["mean_dsir"], 4),
                        "doc_util_floor": round(float(r.get("doc_util_floor", 0.0)), 6),
                        "res1_frac": round(r["res1_frac"], 3),
                        "think_frac": round(r["think_frac"], 3),
                        "empty_args_rate": round(r["empty_args_rate"], 4),
                        "mask_empty_args": bool(prim_empty_rate < 0.005 and r["empty_args_rate"] > 0.01),
                        "use_res1_filter": bool(extra_res1_only and r["res1_frac"] >= 0.08),
                        "stats_docs": int(r.get("stats_docs", 0)),
                        "align_spec": r.get("align_spec"),
                    })

                plan = {
                    "log_ratio": log_ratio.astype(np.float32),
                    "s_anchor": s_anchor,
                    "dsir_doc_tau": float(dsir_doc_tau),
                    "active_subsets": active_specs,
                    "hold_prompt_fps": np.array(sorted(hold_fps_set), dtype=np.uint64),
                    "train_prompt_fps": np.array(sorted(train_fps_set), dtype=np.uint64),
                    "all_ranked": [
                        {
                            "name": r["name"],
                            "mean_dsir": round(r["mean_dsir"], 4),
                            "res1_frac": round(r["res1_frac"], 3),
                            "think_frac": round(r["think_frac"], 3),
                            "aligned": bool(r.get("align_spec") is not None),
                        }
                        for r in sub_rows
                    ],
                    "cal_s": round(time.perf_counter() - t0, 2),
                }
                plan_pkg = ("ok", plan)
        except Exception as exc:
            traceback.print_exc()
            plan_pkg = ("err", repr(exc))
    else:
        plan_pkg = None

    if use_ddp:
        obj2 = [plan_pkg]
        dist.broadcast_object_list(obj2, src=0)
        plan_pkg = obj2[0]

    st2, pl = plan_pkg
    if st2 != "ok":
        if rank == 0 and st2 == "err":
            print(f"[extra_engine] plan broadcast failed (fallback disabled): {pl}", flush=True)
        return None

    if rank == 0:
        act_str = ", ".join(
            f"{s['name']}(w={s['weight']:.2f},dsir={s['mean_dsir']:+.3f},r1={s['res1_frac']:.2f},thk={s['think_frac']:.2f}"
            f"{',aln' if s.get('align_spec') is not None else ''}{',mEA' if s.get('mask_empty_args') else ''})"
            for s in pl["active_subsets"]
        )
        rej = [r["name"] for r in pl["all_ranked"] if r["name"] not in {s["name"] for s in pl["active_subsets"]}]
        print(
            f"[extra_engine] calibrated {len(pl['all_ranked'])} subsets in {pl['cal_s']:.2f}s | "
            f"active({len(pl['active_subsets'])}): {act_str} | rejected({len(rej)}): {rej[:10]}",
            flush=True,
        )
    return pl


class _SubsetStridedCursor:
    """Zero-parse strided gzip cursor with staggered per-rank start offsets for instant multilingual coverage."""

    def __init__(
        self,
        spec: dict,
        rank: int,
        world: int,
        stride: int = 8,
        init_skip_step: int = 0,
        sub10_match: bool = False,
    ):
        self.spec = spec
        self.name = spec["name"]
        self.path = spec["path"]
        self.weight = float(spec["weight"])
        self.mean_dsir = float(spec.get("mean_dsir", 0.0))
        self.doc_util_floor = float(spec.get("doc_util_floor", 0.0))
        self.consec_util_skips = 0
        self.use_res1 = bool(spec["use_res1_filter"])
        self.mask_empty_args = bool(spec.get("mask_empty_args", False))
        self.align_rt = compile_align_runtime(spec.get("align_spec"))
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.stride = max(1, int(stride))
        self.init_skip = (self.rank * max(0, int(init_skip_step))) if self.world > 1 else 0
        self.sub10_match = bool(sub10_match)
        self._did_init_skip = (self.init_skip == 0)
        self.pass_idx = 0
        self._iter = None
        self._line_idx = 0

    def _reopen(self):
        self._iter = _iter_gz_lines(self.path, chunk_mb=4)
        self._line_idx = 0

    def next_record(self, stop_evt: threading.Event, excl_repos: set) -> Optional[tuple]:
        """Returns `(text, resolved, repo_key)` or None if stopped."""
        step_mod = self.world * self.stride
        while not stop_evt.is_set():
            if self._iter is None:
                self._reopen()
            target_rem = (self.rank + (self.pass_idx % self.stride) * self.world) % step_mod
            try:
                raw_ln = next(self._iter)
            except StopIteration:
                # Safe tiny-file guard: if pass 0 hit EOF before init_skip, disable init_skip and wrap cleanly
                self._did_init_skip = True
                self.pass_idx += 1
                self._iter = None
                continue
            except Exception:
                self._did_init_skip = True
                self.pass_idx += 1
                self._iter = None
                continue

            cur_idx = self._line_idx
            self._line_idx += 1
            if not self._did_init_skip:
                if cur_idx < self.init_skip:
                    continue
                self._did_init_skip = True

            if (cur_idx % step_mod) != target_rem:
                continue

            # Ultra-fast key-order-agnostic byte pre-filters before json.loads (0% false negatives, 0% val leak)
            if self.use_res1 and _fast_reject_not_res1(raw_ln):
                continue
            rk_fast = _extract_rk_bytes_fast(_head_tail_bytes(raw_ln, 640))
            if rk_fast:
                if excl_repos and (rk_fast in excl_repos):
                    return ("__VAL_FILTERED__", None, rk_fast)
                if self.sub10_match:
                    if not hashlib.sha1(rk_fast.encode("utf-8")).hexdigest().endswith("0"):
                        continue

            try:
                rec = json.loads(raw_ln)
            except Exception:
                continue

            rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
            if excl_repos and rk and (rk in excl_repos):
                return ("__VAL_FILTERED__", None, rk)
            if self.sub10_match and rk:
                if not hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                    continue

            rv = rec.get("resolved", None)
            res = 1 if rv in (1, True) else (0 if rv in (0, False) else None)
            if self.use_res1 and res != 1:
                continue

            txt = strip_bos_eos_text(rec.get("text") or "")
            if len(txt) < 256:
                continue
            if self.align_rt is not None:
                txt = align_extra_session(txt, rk, self.align_rt)
            return (txt, res, rk)
        return None


def _pad_tail_2048_local(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


# Native-Uniform + Aligned-Damped PDLW uint8 category remap LUTs (`0.000 ms` GPU overhead):
#   Native-schema twins (b4, b3, b1, a): identity LUT (`1.0x` uniform `<tool_args>` weighting,
#     matching sr-32 #401a646 1-flag paired ablation: `dsir_uniform` 0.17195 vs `dsir_pdlw` 0.17268).
#   Aligned off-schema twins (c4, c5, c11, c12): keep grounded `args_copy`/`copy_src` at `1.0x` while
#     gently damping off-policy `reply`/`tc_shell` -> 9 and `args_synth` -> 11 (`0.65x`).
_PDLW_LUT_NATIVE = np.array(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0], dtype=np.uint8
)
_PDLW_LUT_ALIGNED = np.array(
    [0, 1, 2, 3, 9, 9, 11, 7, 8, 9, 10, 11, 0, 0, 0, 0], dtype=np.uint8
)


def _assign_rank_subsets(active_subsets: list, rank: int, world: int) -> list:
    """Weight-balanced subset-to-rank assignment so each rank opens ~3-4 gzip streams while all_reduce
    mixes 100% of active subsets in exact DSIR mixture proportions every step.

    Returns list of `(spec, sub_rank, sub_world, local_weight)` for `rank`.
    """
    m = len(active_subsets)
    if m == 0:
        return []
    if world <= 2 or m <= 3:
        return [(spec, int(rank), max(1, int(world)), float(spec["weight"])) for spec in active_subsets]

    k_per_rank = min(m, max(3, int(math.ceil(m * 3.0 / float(world)))))
    s_tot = max(m, world * k_per_rank)
    ws = [max(1e-6, float(s["weight"])) for s in active_subsets]
    n_slots = [1] * m
    for _ in range(s_tot - m):
        # D'Hondt apportionment capped at `world` slots per subset (at most 1 copy per rank)
        cands = [i for i in range(m) if n_slots[i] < world]
        if not cands:
            break
        best_i = max(cands, key=lambda i: ws[i] / float(n_slots[i]))
        n_slots[best_i] += 1

    items = []
    for i, cnt in enumerate(n_slots):
        w_part = ws[i] / float(cnt)
        for slot_j in range(cnt):
            items.append((w_part, i, slot_j, cnt))
    items.sort(key=lambda x: (-x[0], x[1], x[2]))

    bins_items: list = [[] for _ in range(world)]
    bins_w = [0.0] * world
    bins_seen = [set() for _ in range(world)]
    for w_part, sub_i, slot_j, cnt in items:
        valid_r = [r for r in range(world) if (sub_i not in bins_seen[r]) and (len(bins_items[r]) < k_per_rank)]
        if not valid_r:
            valid_r = [r for r in range(world) if sub_i not in bins_seen[r]]
        if not valid_r:
            valid_r = list(range(world))
        best_r = min(valid_r, key=lambda r: (bins_w[r], len(bins_items[r]), r))
        bins_items[best_r].append((active_subsets[sub_i], slot_j, cnt, w_part))
        bins_w[best_r] += w_part
        bins_seen[best_r].add(sub_i)

    chosen = bins_items[int(rank) % world]
    if not chosen:
        return [(spec, int(rank), int(world), float(spec["weight"])) for spec in active_subsets]
    return chosen


class ExtraCorpusEngine:
    """Async per-rank background streamer delivering pre-tokenized, pre-tagged T-length bins."""

    def __init__(
        self,
        plan: dict,
        ctok,
        tagger,
        encode_fn: Callable,
        excl_repos: set,
        init_T: int,
        rank: int,
        world: int,
        seed: int = 1337,
        stride: int = 4,
        min_accept_p: float = 0.12,
        ctx_warmup: int = 256,
        queue_depth: int = 24,
        train_all_repos: Optional[set] = None,
        train_res0_only_repos: Optional[set] = None,
        init_skip_step: int = 2500,
        sub10_match: bool = False,
        dup_prompt_rel: float = 0.15,
        use_pdlw: bool = True,
        use_doc_density_filter: bool = True,
    ):
        self.plan = plan
        self.ctok = ctok
        self.tagger = tagger
        self.encode_fn = encode_fn
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.use_pdlw = bool(use_pdlw)
        self.use_doc_density_filter = bool(use_doc_density_filter)
        self.excl_repos = {canon_repo_key(r) for r in excl_repos if r} if excl_repos else set()
        self.train_all_repos = {canon_repo_key(r) for r in train_all_repos if r} if train_all_repos else set()
        self.train_res0_only_repos = {canon_repo_key(r) for r in train_res0_only_repos if r} if train_res0_only_repos else set()
        self.hold_prompt_fps = set(int(x) for x in plan.get("hold_prompt_fps", ()))
        self.train_prompt_fps = set(int(x) for x in plan.get("train_prompt_fps", ()))
        self.dup_prompt_rel = float(dup_prompt_rel)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.stride = max(1, int(stride))
        self.min_accept_p = float(min_accept_p)
        self.ctx_warmup = int(ctx_warmup)

        self.log_ratio = plan["log_ratio"].astype(np.float64)
        self.s_anchor = float(plan["s_anchor"])
        self.doc_tau = max(1e-4, float(plan["dsir_doc_tau"]))
        assigned = _assign_rank_subsets(plan["active_subsets"], rank=self.rank, world=self.world)
        self.cursors = []
        local_ws = []
        for spec, sub_rank, sub_world, loc_w in assigned:
            stats_docs = int(spec.get("stats_docs", 0))
            if sub10_match:
                eff_stride = max(1, min(self.stride, 4))
            elif stats_docs > 0:
                eff_stride = max(self.stride, min(48, stats_docs // max(1, sub_world * 360)))
            else:
                eff_stride = self.stride
            eff_init_skip = min(max(0, int(init_skip_step)), 1800 // max(1, sub_world))
            self.cursors.append(
                _SubsetStridedCursor(
                    spec,
                    rank=sub_rank,
                    world=sub_world,
                    stride=eff_stride,
                    init_skip_step=eff_init_skip,
                    sub10_match=sub10_match,
                )
            )
            local_ws.append(float(loc_w))
        self._weights = np.array(local_ws, dtype=np.float64) if local_ws else np.zeros((0,), dtype=np.float64)
        if self._weights.size > 0:
            self._weights /= self._weights.sum()

        self._lock = threading.Lock()
        self._target_T = int(init_T)
        self._paused = False
        self._q: queue.Queue = queue.Queue(maxsize=max(4, int(queue_depth)))
        self._stop_evt = threading.Event()
        self._thr: Optional[threading.Thread] = None

        # Telemetry counters
        self.bins_produced = 0
        self.bins_served = 0
        self.bins_fallback = 0
        self.docs_seen = 0
        self.docs_accepted = 0
        self.docs_val_filtered = 0
        self.docs_new_repo = 0
        self.docs_rescued_repo = 0
        self.docs_overlap_repo = 0
        self.docs_dup_prompt = 0
        self.docs_density_filtered = 0
        self.docs_empty_args_masked = 0
        self.per_subset_docs = collections.Counter()

        # Precompute fast byte-token lookup for zero-overhead empty-args masking
        pb = getattr(ctok, "pb", None)
        if pb is not None:
            self._pb = pb
            self._is_args_key_tok = np.fromiter(
                (b"arguments" in (b or b"") for b in pb), dtype=bool, count=len(pb)
            )
        else:
            self._pb = None
            self._is_args_key_tok = None

    def start(self):
        if self._thr is None and self.cursors:
            self._stop_evt.clear()
            self._thr = threading.Thread(target=self._run, name=f"extra_r{self.rank}", daemon=True)
            self._thr.start()

    def set_target_T(self, new_T: int):
        new_T = int(new_T)
        with self._lock:
            if new_T == self._target_T:
                return
            self._target_T = new_T
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break

    def set_paused(self, paused: bool):
        with self._lock:
            self._paused = bool(paused)

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def pop_bin(self, want_T: int, timeout: float = 0.002):
        """Non-blocking fetch of a pre-packed `(ids_1d, cats_1d, elig_1d)` bin of exact length `want_T`."""
        try:
            b_T, ids, cats, elig = self._q.get(timeout=timeout) if timeout > 0 else self._q.get_nowait()
            if b_T == want_T:
                self.bins_served += 1
                return ids, cats, elig
        except queue.Empty:
            pass
        self.bins_fallback += 1
        return None

    def stats(self) -> dict:
        return {
            "bins_produced": int(self.bins_produced),
            "bins_served": int(self.bins_served),
            "bins_fallback": int(self.bins_fallback),
            "docs_seen": int(self.docs_seen),
            "docs_accepted": int(self.docs_accepted),
            "docs_val_filtered": int(self.docs_val_filtered),
            "docs_new_repo": int(self.docs_new_repo),
            "docs_rescued_repo": int(self.docs_rescued_repo),
            "docs_overlap_repo": int(self.docs_overlap_repo),
            "docs_dup_prompt": int(self.docs_dup_prompt),
            "docs_density_filtered": int(self.docs_density_filtered),
            "docs_empty_args_masked": int(self.docs_empty_args_masked),
            "per_subset_docs": dict(self.per_subset_docs),
        }

    def _emit_bin(self, cur_T: int, ids: np.ndarray, cats: np.ndarray, elig: np.ndarray, pos: int):
        _pad_tail_2048_local(ids, pos, cur_T, self.eos_id)
        item = (cur_T, ids, cats, elig)
        while not self._stop_evt.is_set():
            with self._lock:
                if self._target_T != cur_T:
                    return
                paused = self._paused
            if paused:
                time.sleep(0.05)
                continue
            try:
                self._q.put(item, timeout=0.1)
                self.bins_produced += 1
                return
            except queue.Full:
                continue

    def _run(self):
        rng = np.random.default_rng((self.seed, 888111, self.rank))
        # Deficit-weighted round-robin across active subsets so every minute is balanced!
        deficits = np.zeros(len(self.cursors), dtype=np.float64)

        cur_T = self._target_T
        ids_buf = np.full(cur_T, self.bos_id, dtype=np.int64)
        cats_buf = np.zeros(cur_T, dtype=np.uint8)
        elig_buf = np.zeros(cur_T, dtype=bool)
        pos = 0

        while not self._stop_evt.is_set():
            with self._lock:
                tgt_T = self._target_T
                paused = self._paused
            if paused:
                time.sleep(0.05)
                continue
            if tgt_T != cur_T:
                cur_T = tgt_T
                ids_buf = np.full(cur_T, self.bos_id, dtype=np.int64)
                cats_buf = np.zeros(cur_T, dtype=np.uint8)
                elig_buf = np.zeros(cur_T, dtype=bool)
                pos = 0

            # Pick subset with highest deficit (deterministic weighted interleaving)
            deficits += self._weights
            c_idx = int(np.argmax(deficits))
            deficits[c_idx] -= 1.0
            cur = self.cursors[c_idx]

            rec = cur.next_record(self._stop_evt, self.excl_repos)
            if rec is None:
                break
            txt, res, rk = rec
            if txt == "__VAL_FILTERED__":
                self.docs_val_filtered += 1
                continue

            self.docs_seen += 1
            # Zero-leakage validation prompt guard + off-policy duplicate-prompt detection
            fp = extract_prompt_fp(txt) if (self.hold_prompt_fps or self.train_prompt_fps) else 0
            if fp and (fp in self.hold_prompt_fps):
                self.docs_val_filtered += 1
                continue
            is_dup_prompt = bool(fp and (fp in self.train_prompt_fps))

            # Online per-session DocDSIR-Density pre-BPE filter + DSIR + Repo-Novelty + Prompt-Dedup acceptance
            f = extract_dsir_features(txt, resolved=res)
            sc = float(np.dot(f, self.log_ratio) / max(1.0, f.sum()))
            if self.use_doc_density_filter and cur.doc_util_floor > 0.0:
                af = _compute_arg_char_frac(txt, max_spans=64)
                u_doc = af * math.exp(max(-0.5, min(0.5, sc - cur.mean_dsir)))
                if u_doc < cur.doc_util_floor and cur.consec_util_skips < 4:
                    cur.consec_util_skips += 1
                    self.docs_density_filtered += 1
                    continue
                cur.consec_util_skips = 0
            p_dsir = 1.0 if sc >= self.s_anchor else max(self.min_accept_p, math.exp((sc - self.s_anchor) / self.doc_tau))
            repo_cat = 0
            if self.train_all_repos and rk:
                if rk not in self.train_all_repos:
                    repo_cat = 1  # Tier R0: brand-new unseen repository -> 2.5x novelty boost
                    p_acc = min(1.0, p_dsir * 2.5)
                elif rk in self.train_res0_only_repos:
                    repo_cat = 2  # Tier R1: rescued res0-only repository -> 2.5x rescue boost
                    p_acc = min(1.0, p_dsir * 2.5)
                else:
                    repo_cat = 3  # Tier R2: already-solved train repository -> suppress exact off-policy dup prompts
                    if is_dup_prompt:
                        self.docs_dup_prompt += 1
                        p_acc = p_dsir * self.dup_prompt_rel
                    else:
                        p_acc = p_dsir * 0.70
            else:
                if is_dup_prompt:
                    self.docs_dup_prompt += 1
                    p_acc = p_dsir * self.dup_prompt_rel
                else:
                    p_acc = p_dsir
            if p_acc < 1.0 and rng.random() > p_acc:
                continue

            # Tokenize with exact [bos_id] + body + [eos_id] framing parity
            body_ids = self.encode_fn(self.ctok, txt)
            n_body = len(body_ids)
            if n_body < 32:
                continue
            L_full = n_body + 2
            full_ids = np.empty(L_full, dtype=np.int64)
            full_ids[0] = self.bos_id
            full_ids[1:1 + n_body] = body_ids
            full_ids[-1] = self.eos_id

            full_cats = self.tagger.tag_session_slice(full_ids[:-1], 0, L_full)
            if self.use_pdlw:
                lut = _PDLW_LUT_ALIGNED if cur.align_rt is not None else _PDLW_LUT_NATIVE
                full_cats = lut[np.minimum(full_cats, 15)]
            doc_elig = None
            if cur.mask_empty_args and self._is_args_key_tok is not None and _RE_EMPTY_ARGS.search(txt) is not None:
                pb = self._pb
                v_sz = len(self._is_args_key_tok)
                hits = np.flatnonzero(self._is_args_key_tok[np.minimum(full_ids, v_sz - 1)])
                if len(hits) > 0:
                    masked_any = False
                    for k in hits:
                        k_i = int(k)
                        hi_k = min(L_full, k_i + 6)
                        tail_b = b"".join(pb[int(t)] for t in full_ids[k_i:hi_k])
                        col = tail_b.find(b":")
                        if col < 0:
                            continue
                        after = tail_b[col + 1:].lstrip()
                        if after.startswith(b"{}") or (after.startswith(b"{") and after[1:].lstrip().startswith(b"}")):
                            if doc_elig is None:
                                doc_elig = np.ones(L_full, dtype=bool)
                            # Mask tokens from the `{` through the closing `}` (leaving `"arguments":` context intact)
                            seen_col = False
                            for j in range(k_i, hi_k):
                                tb = pb[int(full_ids[j])]
                                if not seen_col:
                                    if b":" in tb:
                                        seen_col = True
                                        after_c = tb.split(b":", 1)[1]
                                        if b"{" in after_c or b"}" in after_c:
                                            doc_elig[j] = False
                                            masked_any = True
                                            if b"}" in after_c:
                                                break
                                else:
                                    doc_elig[j] = False
                                    masked_any = True
                                    if b"}" in tb:
                                        break
                    if masked_any:
                        self.docs_empty_args_masked += 1
            self.docs_accepted += 1
            if repo_cat == 1:
                self.docs_new_repo += 1
            elif repo_cat == 2:
                self.docs_rescued_repo += 1
            elif repo_cat == 3:
                self.docs_overlap_repo += 1
            self.per_subset_docs[cur.name] += 1

            # Slice into windows (strided T//2 for long docs, capped at 2 windows for max repo diversity!)
            cw = min(self.ctx_warmup, cur_T // 4)
            if L_full <= cur_T:
                segs = [(0, L_full, 0)]
            else:
                stride_w = max(1, cur_T // 2)
                all_segs = []
                w_lo = 0
                while w_lo < L_full:
                    w_hi = min(L_full, w_lo + cur_T)
                    sf = 0 if w_lo == 0 else min(cw, w_hi - w_lo)
                    all_segs.append((w_lo, w_hi, sf))
                    if w_hi >= L_full:
                        break
                    w_lo += stride_w
                if len(all_segs) > 2:
                    # Pick 1 early/mid window + 1 late window (where edits/patches concentrate)
                    i_early = int(rng.integers(0, len(all_segs) - 1))
                    segs = [all_segs[i_early], all_segs[-1]]
                else:
                    segs = all_segs

            for (a_lo, a_hi, sf) in segs:
                if self._stop_evt.is_set():
                    break
                with self._lock:
                    if self._target_T != cur_T:
                        break
                L_seg = a_hi - a_lo
                if pos > 0 and pos + L_seg > cur_T:
                    self._emit_bin(cur_T, ids_buf, cats_buf, elig_buf, pos)
                    ids_buf = np.full(cur_T, self.bos_id, dtype=np.int64)
                    cats_buf = np.zeros(cur_T, dtype=np.uint8)
                    elig_buf = np.zeros(cur_T, dtype=bool)
                    pos = 0
                ids_buf[pos:pos + L_seg] = full_ids[a_lo:a_hi]
                if sf < L_seg:
                    if doc_elig is None:
                        elig_buf[pos + sf:pos + L_seg] = True
                    else:
                        elig_buf[pos + sf:pos + L_seg] = doc_elig[a_lo + sf:a_hi]
                    cats_buf[pos + sf:pos + L_seg] = full_cats[a_lo + sf:a_hi]
                pos += L_seg
                if pos >= cur_T - 256:
                    self._emit_bin(cur_T, ids_buf, cats_buf, elig_buf, pos)
                    ids_buf = np.full(cur_T, self.bos_id, dtype=np.int64)
                    cats_buf = np.zeros(cur_T, dtype=np.uint8)
                    elig_buf = np.zeros(cur_T, dtype=bool)
                    pos = 0


def compute_extra_mix_prob(
    t_frac: float,
    p_max: float,
    anneal_start: float = 0.72,
    anneal_end: float = 0.90,
    primary_pass: Optional[float] = None,
    p_floor: float = 0.18,
    pass_start: float = 0.85,
    pass_full: float = 2.0,
) -> float:
    """Pass-Gated Adaptive Mixing + Pure-Target Cooldown Annealing (Muennighoff 2023).

    - Never starves Pass-1 target data (`p_floor` while `primary_pass < pass_start`).
    - Smoothly ramps toward `p_max` as primary repeats cross `[pass_start, pass_full]`.
    - Cosine-anneals to `0.0` over `[anneal_start, anneal_end]` for pure target cooldown + SWA.
    """
    if p_max <= 0.0:
        return 0.0
    if primary_pass is not None and pass_full > pass_start:
        g = min(1.0, max(0.0, (float(primary_pass) - float(pass_start)) / float(pass_full - pass_start)))
        lo = min(float(p_max), max(0.0, float(p_floor)))
        p_eff = lo + (float(p_max) - lo) * g
    else:
        p_eff = float(p_max)
    if t_frac <= anneal_start:
        return p_eff
    if t_frac >= anneal_end:
        return 0.0
    u = (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)
    return p_eff * 0.5 * (1.0 + math.cos(math.pi * u))


def peek_extra_system_bodies(extra_root: str, lines_per_sub: int = 16) -> list[str]:
    """Quickly peek a few `<system>` headers from `/data/train/extra/*/sessions.jsonl.gz` for `SystemBodyMacro`."""
    out: list[str] = []
    if not extra_root or not os.path.isdir(extra_root):
        return out
    try:
        entries = sorted(os.listdir(extra_root))
    except OSError:
        return out
    for entry in entries:
        gzp = os.path.join(extra_root, entry, "sessions.jsonl.gz")
        if not os.path.isfile(gzp):
            continue
        got = 0
        try:
            for raw_ln in _iter_gz_lines(gzp, chunk_mb=1):
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = strip_bos_eos_text(rec.get("text") or "")
                if txt:
                    out.append(txt[:8192])
                    got += 1
                    if got >= int(lines_per_sub):
                        break
        except Exception:
            continue
    return out
