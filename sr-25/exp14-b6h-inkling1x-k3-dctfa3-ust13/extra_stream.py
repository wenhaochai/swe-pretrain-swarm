"""Dynamic §1.2 Off-Policy Corpus Discovery, Zero-Hardcoding Universal Schema Transduction (`UST v3`),
`AgentBOS-CTRL` Sink Routing, and Per-Rank Streaming Pool.

Grounded in:
- Keskar et al. 2019 (*CTRL*, arXiv:1909.05858) & Korbak et al. 2023 (*Pretraining LMs with Human Preferences*, ICML 2023, arXiv:2302.08582):
  Conditioning heterogeneous/off-policy trajectories on source-specific prefix control tokens (`<CTRL_res0>`, `<CTRL_extra_1..K>`)
  learns full representation + `<tool_args>` synthesis structure without polluting the Bayes posterior under `<CTRL_target_res1>` (`bos_id`).
- Xiao et al. 2024 (*StreamingLLM*, ICLR 2024, arXiv:2309.17453):
  Combined with `InteriorSinkBOS` + `EvalSinkBOS`, position-0 of 100% of training and evaluation windows carries the segment's
  control sink token (`sink_global=True`), then `strip_ctrl_embed_rows()` compiles `embed` back to `[V, D]` (`0.000 s` eval cost).

Strict compliance invariants (`README.md §1.2`):
- Zero hardcoded subset names, tool names, argument field names, or workspace root paths (`os.listdir(os.path.join(train_dir, "extra"))`
  discovered dynamically at runtime; graceful no-op when `extra/` is absent).
- Strictly train-split only (`os.path.join(train_dir, "extra")`); never touches non-train directories.
- Hard holdout-repo exclusion (`repo_key not in holdout_repo_keys`) so `val_unseen` remains 100% uncontaminated.
- Bounded per-rank RAM reservoir (`0 B` `/dev/shm`) + clean subprocess/thread teardown in `stop()`.
"""
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import threading
import time
import zlib

import numpy as np

import packing_loader as PL

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_ASST_THINK_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\s*<think>")
_TR_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_ ]{2,20}:\r?\n)")
_EMPTY_ARGS_BYTES_RE = re.compile(rb'"arguments"\s*:\s*\{\s*\}')
_REPO_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_REPO_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"\\]{1,160})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"\\]{1,48})"')
_RES1_PATTERNS = (b'"resolved": 1', b'"resolved":1', b'"resolved": true', b'"resolved":true')
_RES_ANY_PATTERNS = _RES1_PATTERNS + (b'"resolved": 0', b'"resolved":0', b'"resolved": false', b'"resolved":false')
_SYS_OPEN_STR = "<|start_header_id|>system<|end_header_id|>"
_USR_OPEN_STR = "<|start_header_id|>user<|end_header_id|>"
_ASST_OPEN_STR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_TAG_STR = "<|eot_id|>"
_BOS_TAG_STR = "<|begin_of_text|>"

_RE_ABS_PATH = re.compile(r"(?:^|[\s\"'=])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_SYS_IGNORE_DIRS = frozenset(("tmp", "etc", "usr", "var", "proc", "dev", "opt", "bin", "lib", "root", "home"))
_PATH_BOUND_TAIL = r'(?=[/"\'`\s<>:;,\)\]\}]|\.(?=\s|$)|$)'
_RE_IDENT_DISC = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_RE_PATH_LIKE = re.compile(r"^/[A-Za-z0-9_./~-]+$")
_RE_NUM_LINE = re.compile(r"^(\s*)(\d+)(\t|: )(.*)$")
_RE_XML_CLOSE = re.compile(r"</([a-zA-Z_][a-zA-Z0-9_-]*)>\s*$")
_RE_THINK = re.compile(r"<think>[\s\S]*?</think>")
_RE_SHELL_SYNTAX = re.compile(
    r"(&&|\|\||[|;<>`]|2>&1|\s--?[a-zA-Z0-9]|\./|/[a-zA-Z0-9_.-]+|\$\(|\$[A-Z_]|==|\n)"
)


def canon_repo_key(rk: str) -> str:
    """Dataset-agnostic canonical repository key (`owner__repo__ver` / URL / `owner/repo` -> `owner_repo`)."""
    if not rk:
        return ""
    s = str(rk).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    for pref in ("https://github.com/", "http://github.com/", "github.com/"):
        if s.startswith(pref):
            s = s[len(pref):]
            break
    if s.endswith(".git"):
        s = s[:-4]
    s = _REPO_VER_SUFFIX_RE.sub("", s.strip("/"))
    s = s.replace("__", "/")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[-2]}_{parts[-1]}"
    return s


def _open_fast_gzip_reader(gz_path: str, buf_size: int = 262144):
    """Opens `gz_path` using C++ `pyarrow.input_stream(..., compression='gzip')` (~15x faster than Python `gzip`)."""
    if _HAS_PA:
        return io.BufferedReader(_pa.input_stream(gz_path, compression="gzip"), buffer_size=buf_size)
    return gzip.open(gz_path, "rb")


def _extract_sys_body(text: str) -> str:
    pos = len(_BOS_TAG_STR) if text.startswith(_BOS_TAG_STR) else 0
    if not text.startswith(_SYS_OPEN_STR, pos):
        return ""
    b0 = pos + len(_SYS_OPEN_STR)
    b1 = text.find(_EOT_TAG_STR, b0, b0 + 36864)
    if b1 <= b0:
        return ""
    return text[b0:b1]


_USER_OPEN_STR = "<|start_header_id|>user<|end_header_id|>"


def _extract_first_user_fp(text: str) -> int:
    """Computes a whitespace-normalized 64-bit fingerprint of the first `<|start_header_id|>user` turn (`0` if absent)."""
    u0 = text.find(_USER_OPEN_STR, 0, 49152)
    if u0 < 0:
        return 0
    b0 = u0 + len(_USER_OPEN_STR)
    b1 = text.find(_EOT_TAG_STR, b0, b0 + 16384)
    sub = text[b0:b1] if b1 > b0 else text[b0 : b0 + 4096]
    norm = " ".join(sub[:4096].split())
    if len(norm) < 24:
        return 0
    h = int.from_bytes(hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")
    return h if h != 0 else 1


def build_primary_prompt_fps(
    toks,
    offs: np.ndarray,
    ctok_or_dec,
    max_head_toks: int = 4096,
    rank: int = 0,
    world: int = 1,
) -> set:
    """Extracts 64-bit first-user-prompt fingerprints across primary `/data/train` docs (`~1.0s` 8-rank sharded in-RAM)."""
    fps = set()
    n_docs = int(len(offs))
    if n_docs == 0:
        return fps
    step = max(1, int(world))
    if hasattr(ctok_or_dec, "pb") and hasattr(ctok_or_dec, "token_to_id"):
        pb_no_sys = list(ctok_or_dec.pb)
        for sys_tid in getattr(ctok_or_dec, "system_bodies", {}).values():
            if 0 <= int(sys_tid) < len(pb_no_sys):
                pb_no_sys[int(sys_tid)] = b""
        eot_tid = ctok_or_dec.token_to_id(_EOT_TAG_STR)
        eot_i = int(eot_tid) if eot_tid is not None else -1
        for i in range(int(rank), n_docs, step):
            slo, shi = int(offs[i, 0]), int(offs[i, 1])
            if shi - slo <= 6:
                continue
            sl = np.asarray(toks[slo : min(shi, slo + int(max_head_toks))])
            if eot_i >= 0:
                eots = np.flatnonzero(sl == eot_i)
                if len(eots) >= 2:
                    sl = sl[: int(eots[1]) + 1]
            txt = b"".join(map(pb_no_sys.__getitem__, sl.tolist())).decode("utf-8", errors="replace")
            if txt:
                fp = _extract_first_user_fp(txt)
                if fp:
                    fps.add(fp)
        return fps
    for i in range(int(rank), n_docs, step):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo <= 8:
            continue
        txt = ctok_or_dec.decode_body(toks, slo, min(shi, slo + int(max_head_toks)))[0]
        if txt:
            fp = _extract_first_user_fp(txt)
            if fp:
                fps.add(fp)
    return fps


def _is_path_val(v) -> bool:
    if not isinstance(v, str) or len(v) < 2 or len(v) > 512 or "\n" in v or " " in v:
        return False
    return bool(_RE_PATH_LIKE.match(v))


def _is_range_pair(v) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 2
        and isinstance(v[0], int) and not isinstance(v[0], bool)
        and isinstance(v[1], int) and not isinstance(v[1], bool)
        and v[0] >= 1
        and (v[1] >= v[0] or v[1] == -1)
    )


def _is_shell_cmd(v) -> bool:
    if not isinstance(v, str) or not v.strip() or _is_path_val(v):
        return False
    return bool(_RE_SHELL_SYNTAX.search(v))


def _collect_arg_paths(args_d: dict, rk_c: str, out_list: list, cap: int = 96):
    if len(out_list) >= cap or not rk_c:
        return
    for v in args_d.values():
        if isinstance(v, str) and "/" in v and len(v) > 2:
            if v.startswith("/") and " " not in v and "\n" not in v:
                out_list.append((rk_c, v))
            else:
                for pm in _RE_ABS_PATH.finditer(v[:1024]):
                    pcand = pm.group(1)
                    if len(pcand) > 2:
                        out_list.append((rk_c, pcand))
                        if len(out_list) >= cap:
                            return


def _probe_tool_call_stats(text: str, rk_c: str = "", path_samples: list = None, max_calls: int = 32):
    """Extracts `(tool_counts, shell_tool_counts, sig_counts, empty_args_by_tool, total_parsed)` with zero hardcoded keys."""
    tool_counts = collections.Counter()
    shell_tool_counts = collections.Counter()
    sig_counts = collections.Counter()
    empty_by_tool = collections.Counter()
    n_parsed = 0
    # Skip `<think>...</think>` blocks when probing executed tool calls
    clean = _RE_THINK.sub("", text) if "<think>" in text else text
    for m in _TC_BLOCK_RE.finditer(clean):
        if n_parsed >= max_calls:
            break
        raw_j = m.group(1)
        try:
            obj = json.loads(raw_j)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        tn = obj.get("name")
        args_d = obj.get("arguments")
        if not isinstance(tn, str) or not tn or not isinstance(args_d, dict):
            continue
        n_parsed += 1
        tool_counts[tn] += 1
        if len(args_d) == 0:
            empty_by_tool[tn] += 1
        else:
            sig = tuple(sorted(str(k) for k in args_d.keys()))
            sig_counts[(tn, sig)] += 1
            if len(args_d) == 1:
                v0 = next(iter(args_d.values()))
                if isinstance(v0, str) and _is_shell_cmd(v0):
                    shell_tool_counts[tn] += 1
            if path_samples is not None:
                _collect_arg_paths(args_d, rk_c, path_samples)
    return tool_counts, shell_tool_counts, sig_counts, empty_by_tool, n_parsed


def _probe_json_tr_stats(
    text: str,
    str_key_counts: collections.Counter = None,
    str_key_chars: collections.Counter = None,
    pair_counts: collections.Counter = None,
    max_blocks: int = 8,
) -> tuple:
    """Dataset-agnostic check for JSON-wrapped `<tool_response>` envelopes, payload keys, and uppercase prefixes."""
    n_tr = 0
    n_json_obj = 0
    prefix_counts = collections.Counter()
    pos = 0
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    while n_tr < max_blocks:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            break
        b0 = i0 + len(open_tag)
        i1 = text.find(close_tag, b0)
        if i1 < 0:
            break
        n_tr += 1
        raw_body = text[b0:i1]
        mp = _TR_PREFIX_RE.match(raw_body.lstrip("\r\n"))
        if mp:
            prefix_counts[mp.group(1)] += 1
        body = raw_body.strip()
        if body.startswith("{") and body.endswith("}"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    str_ord = [(str(k), len(v)) for k, v in obj.items() if isinstance(v, str)]
                    if str_ord:
                        n_json_obj += 1
                        if str_key_counts is not None and str_key_chars is not None:
                            for sk, slen in str_ord:
                                str_key_counts[sk] += 1
                                str_key_chars[sk] += slen
                        if pair_counts is not None and len(str_ord) >= 2:
                            top2 = sorted(range(len(str_ord)), key=lambda idx: -str_ord[idx][1])[:2]
                            top2.sort()
                            pair_counts[(str_ord[top2[0]][0], str_ord[top2[1]][0])] += 1
            except Exception:
                pass
        pos = i1 + len(close_tag)
    return n_tr, n_json_obj, prefix_counts


def _unwrap_json_tool_responses(text: str, key: str = "", pair_keys: tuple = None) -> str:
    """Zero-hardcoding unwrapper for `<tool_response>{...}</tool_response>` JSON envelopes
    (using runtime-discovered `key` and truncated `pair_keys`, with longest-string fallback)."""
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    if open_tag not in text:
        return text
    out = []
    pos = 0
    changed = False
    kh, kt = (pair_keys[0], pair_keys[1]) if (pair_keys and len(pair_keys) == 2) else ("", "")
    while True:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            out.append(text[pos:])
            break
        b0 = i0 + len(open_tag)
        i1 = text.find(close_tag, b0)
        if i1 < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:b0])
        body = text[b0:i1]
        bs = body.strip()
        replaced = False
        if bs.startswith("{") and bs.endswith("}"):
            try:
                obj = json.loads(bs)
                if isinstance(obj, dict):
                    if key and isinstance(obj.get(key), str):
                        out.append(obj[key])
                        replaced = True
                        changed = True
                    elif kh and kt and isinstance(obj.get(kh), str) and isinstance(obj.get(kt), str):
                        out.append(obj[kh] + "\n...\n" + obj[kt])
                        replaced = True
                        changed = True
                    else:
                        str_vals = [v for v in obj.values() if isinstance(v, str) and len(v) > 0]
                        if len(str_vals) == 1:
                            out.append(str_vals[0])
                            replaced = True
                            changed = True
                        elif len(str_vals) >= 2:
                            best_v = max(str_vals, key=len)
                            if len(best_v) >= 32:
                                out.append(best_v)
                                replaced = True
                                changed = True
            except Exception:
                pass
        if not replaced:
            out.append(body)
        out.append(close_tag)
        pos = i1 + len(close_tag)
    return "".join(out) if changed else text


def _parse_numbered_resp(resp: str):
    """Detects numbered file-view responses (e.g. `cat -n` tab gutter or `1: ` colon gutter)."""
    if not resp or "\n" not in resp:
        return None
    lines = resp.splitlines()
    first_idx = -1
    first_ln = -1
    sep = None
    widths = []
    n_num = 0
    for i, ln in enumerate(lines[:60]):
        m = _RE_NUM_LINE.match(ln)
        if m:
            if first_idx < 0:
                first_idx = i
                first_ln = int(m.group(2))
                sep = m.group(3)
            if m.group(3) == sep:
                n_num += 1
                widths.append(len(m.group(1)) + len(m.group(2)))
        elif first_idx >= 0 and n_num >= 2:
            break
        elif i >= 12 and first_idx < 0:
            return None
    if n_num < 2:
        return None
    pre_lines = lines[:first_idx]
    pad_w = int(statistics.median(widths)) if (widths and any(w > len(str(first_ln)) for w in widths)) else 0
    return {
        "first_idx": first_idx,
        "first_ln": first_ln,
        "n_num": n_num,
        "sep": sep,
        "pad_w": pad_w,
        "pre_lines": pre_lines,
    }


def _diff_lines_hit_prior(a_str: str, b_str: str, prior_blob: str) -> tuple:
    """Compares ONLY lines unique to `a_str` vs `b_str` against prior `<tool_response>` context."""
    a_lines = [ln.strip() for ln in a_str.splitlines() if len(ln.strip()) >= 8]
    b_lines = [ln.strip() for ln in b_str.splitlines() if len(ln.strip()) >= 8]
    a_set, b_set = set(a_lines), set(b_lines)
    a_only = [ln for ln in a_lines if ln not in b_set]
    b_only = [ln for ln in b_lines if ln not in a_set]
    ae = 1 if a_only else 0
    ah = 1 if (a_only and any(ln in prior_blob for ln in a_only[:4])) else 0
    be = 1 if b_only else 0
    bh = 1 if (b_only and any(ln in prior_blob for ln in b_only[:4])) else 0
    return ae, ah, be, bh


def _profile_role_ops(docs_txt: list, turn_end: str = _EOT_TAG_STR) -> dict:
    """Zero-hardcoding functional-role discovery (`shell_exec`, `file_view`, `file_edit`, `file_create`)."""
    calls_by_tool = collections.defaultdict(list)
    tc_wrap_ctr = collections.Counter()
    json_sep_ctr = collections.Counter()
    total_calls = 0
    non_empty_calls = 0

    for txt in docs_txt:
        turns = txt.split(turn_end) if turn_end else [txt]
        prior_resps = []
        start_ti = 1 if len(turns) > 1 else 0
        for ti in range(start_ti, len(turns)):
            t_cur = turns[ti]
            t_clean = _RE_THINK.sub("", t_cur) if "<think>" in t_cur else t_cur
            tcs = []
            if "<tool_call>" in t_clean:
                pos_c = 0
                n_tc = len(t_clean)
                while pos_c < n_tc:
                    i_c = t_clean.find("<tool_call>", pos_c)
                    if i_c < 0:
                        break
                    j_c = t_clean.find("</tool_call>", i_c + 11)
                    if j_c < 0:
                        break
                    inner_c = t_clean[i_c + 11:j_c]
                    b0 = inner_c.find("{")
                    b1 = inner_c.rfind("}")
                    if b0 >= 0 and b1 > b0:
                        raw_js = inner_c[b0:b1 + 1]
                        try:
                            o = json.loads(raw_js)
                        except Exception:
                            o = None
                        if isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("arguments"), dict):
                            tc_wrap_ctr[(inner_c[:b0], inner_c[b1 + 1:])] += 1
                            json_sep_ctr[(", ", ": ") if '": ' in raw_js else (",", ":")] += 1
                            tcs.append((o["name"], o["arguments"]))
                    pos_c = j_c + 12
            if tcs:
                trs = []
                look = ti + 1
                while look < len(turns) and len(trs) < len(tcs) and "<tool_response>" in turns[look]:
                    t_r = turns[look]
                    pos_r = 0
                    while len(trs) < len(tcs):
                        i_r = t_r.find("<tool_response>", pos_r)
                        if i_r < 0:
                            break
                        j_r = t_r.find("</tool_response>", i_r + 15)
                        if j_r < 0:
                            break
                        trs.append(t_r[i_r + 15:j_r])
                        pos_r = j_r + 16
                    look += 1
                paired = trs if len(trs) == len(tcs) else [None] * len(tcs)
                prior_blob = "\n".join(prior_resps[-20:])
                for (nm, args), resp in zip(tcs, paired):
                    total_calls += 1
                    if len(args) > 0:
                        non_empty_calls += 1
                        calls_by_tool[nm].append((args, resp, prior_blob))
                for r in trs:
                    if r:
                        prior_resps.append(r[:16384])
            elif "<tool_response>" in t_cur:
                pos_r = 0
                while True:
                    i_r = t_cur.find("<tool_response>", pos_r)
                    if i_r < 0:
                        break
                    j_r = t_cur.find("</tool_response>", i_r + 15)
                    if j_r < 0:
                        break
                    r_txt = t_cur[i_r + 15:j_r]
                    if r_txt:
                        prior_resps.append(r_txt[:16384])
                    pos_r = j_r + 16

    atomic_calls = {}
    for nm, clist in calls_by_tool.items():
        if len(clist) < 3:
            continue
        key_vals = collections.defaultdict(list)
        for args, _, _ in clist:
            for k, v in args.items():
                key_vals[k].append(v)
        disc_key = None
        for k, vs in key_vals.items():
            if len(vs) < 0.85 * len(clist):
                continue
            str_ok = [v for v in vs if isinstance(v, str) and _RE_IDENT_DISC.match(v)]
            if len(str_ok) < 0.95 * len(vs):
                continue
            uniq = set(str_ok)
            if 2 <= len(uniq) <= 12:
                sigs_by_val = {}
                for args, _, _ in clist:
                    dv = args.get(k)
                    if isinstance(dv, str):
                        rem = tuple(sorted(ak for ak in args.keys() if ak != k))
                        sigs_by_val.setdefault(dv, collections.Counter())[rem] += 1
                dom_sigs = {ctr.most_common(1)[0][0] for ctr in sigs_by_val.values() if ctr}
                if len(dom_sigs) >= 2:
                    disc_key = k
                    break
        if disc_key is not None:
            by_dv = collections.defaultdict(list)
            for args, resp, pb in clist:
                dv = args.get(disc_key)
                if isinstance(dv, str):
                    by_dv[dv].append((args, resp, pb))
            for dv, dlist in by_dv.items():
                if len(dlist) >= 2:
                    atomic_calls[(nm, disc_key, dv)] = dlist
        else:
            atomic_calls[(nm, None, None)] = clist

    role_ops = {}
    for op_id, clist in atomic_calls.items():
        nm, disc_key, disc_val = op_id
        n = len(clist)
        kstats = collections.defaultdict(lambda: {
            "n": 0, "path": 0, "range_pair": 0, "int": 0, "int_vals": [],
            "bool": 0, "str": 0, "lens": [], "multi": 0, "shell": 0,
            "ln0_elig": 0, "ln0_hit": 0,
        })
        key_order_ctr = collections.Counter()
        num_resps = []
        resp_hdr_cands = collections.Counter()
        resp_xml_cands = collections.Counter()
        resp_suffix_cands = collections.Counter()
        resp_total = 0

        for args, resp, _prior_blob in clist:
            key_order_ctr[tuple(args.keys())] += 1
            parsed_r = _parse_numbered_resp(resp) if resp else None
            if resp is not None:
                resp_total += 1
                if parsed_r:
                    num_resps.append(parsed_r)
                    m_xc = _RE_XML_CLOSE.search(resp)
                    if m_xc and parsed_r["pre_lines"]:
                        tag = m_xc.group(1)
                        if any(f"<{tag}>" in pl for pl in parsed_r["pre_lines"]):
                            resp_xml_cands[tag] += 1
                rs = resp.rstrip()
                if rs.endswith(")"):
                    lp = rs.rfind(" (")
                    if lp > 0 and 15 <= len(rs) - lp <= 120:
                        resp_suffix_cands[rs[lp:]] += 1

            call_paths = [v for k, v in args.items() if k != disc_key and _is_path_val(v)]
            if parsed_r and call_paths and parsed_r["pre_lines"]:
                p0 = call_paths[0]
                pre_txt = "\n".join(parsed_r["pre_lines"]) + "\n"
                idx_p = pre_txt.find(p0)
                if idx_p >= 0 and "<" not in pre_txt[:idx_p]:
                    resp_hdr_cands[(pre_txt[:idx_p], pre_txt[idx_p + len(p0):])] += 1

            for k, v in args.items():
                if k == disc_key:
                    continue
                st = kstats[k]
                st["n"] += 1
                if isinstance(v, bool):
                    st["bool"] += 1
                elif isinstance(v, int):
                    st["int"] += 1
                    st["int_vals"].append(v)
                    if parsed_r:
                        st["ln0_elig"] += 1
                        if v == parsed_r["first_ln"]:
                            st["ln0_hit"] += 1
                elif _is_range_pair(v):
                    st["range_pair"] += 1
                elif isinstance(v, str):
                    st["str"] += 1
                    st["lens"].append(len(v))
                    if "\n" in v:
                        st["multi"] += 1
                    if _is_path_val(v):
                        st["path"] += 1
                    elif _is_shell_cmd(v):
                        st["shell"] += 1

        keys_info = {}
        for k, st in kstats.items():
            kn = max(1, st["n"])
            keys_info[k] = {
                "pres": st["n"] / n,
                "path_r": st["path"] / kn,
                "range_r": st["range_pair"] / kn,
                "int_r": st["int"] / kn,
                "int_med": float(statistics.median(st["int_vals"])) if st["int_vals"] else 0.0,
                "bool_r": st["bool"] / kn,
                "str_r": st["str"] / kn,
                "med_len": float(statistics.median(st["lens"])) if st["lens"] else 0.0,
                "multi_r": st["multi"] / kn,
                "shell_r": st["shell"] / kn,
                "ln0_r": st["ln0_hit"] / max(1, st["ln0_elig"]),
            }

        path_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["path_r"] >= 0.70]
        range_ks = [k for k, ki in keys_info.items() if ki["range_r"] >= 0.70]
        int_ks = [k for k, ki in keys_info.items() if ki["int_r"] >= 0.70]
        code_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["str_r"] >= 0.80 and ki["path_r"] < 0.30]
        shell_ks = sorted(
            [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["shell_r"] >= 0.55 and ki["path_r"] < 0.30],
            key=lambda k: -keys_info[k]["shell_r"],
        )

        num_resp_rate = len(num_resps) / max(1, resp_total)
        role = None
        role_meta = {}

        if len(path_ks) == 1 and len(code_ks) == 2:
            k1, k2 = code_ks[0], code_ks[1]
            e1 = h1 = e2 = h2 = 0
            for args, _, pb in clist:
                v1, v2 = args.get(k1), args.get(k2)
                if isinstance(v1, str) and isinstance(v2, str) and pb:
                    ae, ah, be, bh = _diff_lines_hit_prior(v1, v2, pb)
                    e1 += ae
                    h1 += ah
                    e2 += be
                    h2 += bh
            r1 = h1 / max(1, e1)
            r2 = h2 / max(1, e2)
            if abs(r1 - r2) >= 0.15 and max(r1, r2) >= 0.30:
                role = "file_edit"
                old_k, new_k = (k1, k2) if r1 > r2 else (k2, k1)
                role_meta = {"path_k": path_ks[0], "old_k": old_k, "new_k": new_k}
        elif len(path_ks) == 1 and len(code_ks) == 0:
            if range_ks or int_ks or num_resp_rate >= 0.30:
                role = "file_view"
                off_k, lim_k = None, None
                if len(int_ks) >= 2:
                    ranked = sorted(int_ks, key=lambda k: (-keys_info[k]["ln0_r"], -keys_info[k]["int_med"]))
                    off_k, lim_k = ranked[0], ranked[1]
                elif len(int_ks) == 1:
                    if keys_info[int_ks[0]]["ln0_r"] >= 0.40:
                        off_k = int_ks[0]
                    else:
                        lim_k = int_ks[0]
                role_meta = {
                    "path_k": path_ks[0],
                    "range_k": range_ks[0] if range_ks else None,
                    "offset_k": off_k,
                    "limit_k": lim_k,
                }
        elif len(path_ks) == 1 and len(code_ks) == 1:
            ck = code_ks[0]
            if keys_info[ck]["multi_r"] >= 0.30 or keys_info[ck]["med_len"] >= 40:
                role = "file_create"
                role_meta = {"path_k": path_ks[0], "text_k": ck}
        elif disc_key is None and len(shell_ks) >= 1 and len(path_ks) == 0:
            if len(shell_ks) == 1 or (keys_info[shell_ks[0]]["shell_r"] - keys_info[shell_ks[1]]["shell_r"] >= 0.25):
                ck = shell_ks[0]
                wd_ks = [k for k, ki in keys_info.items() if k != ck and ki["path_r"] >= 0.70]
                role = "shell_exec"
                role_meta = {
                    "cmd_k": ck,
                    "timeout_k": int_ks[0] if int_ks else None,
                    "timeout_med": keys_info[int_ks[0]]["int_med"] if int_ks else 0.0,
                    "workdir_k": wd_ks[0] if wd_ks else None,
                }

        if not role:
            continue

        all_role_keys = [k for k in (disc_key, *role_meta.values()) if isinstance(k, str) and (k in kstats or k == disc_key)]
        best_order = list(key_order_ctr.most_common(1)[0][0]) if key_order_ctr else list(all_role_keys)
        for tup, _cnt in key_order_ctr.most_common(8):
            if all(rk_i in tup for rk_i in all_role_keys):
                best_order = list(tup)
                break
        for rk_i in all_role_keys:
            if rk_i not in best_order:
                best_order.append(rk_i)

        hdr_tpl = None
        if resp_hdr_cands:
            ht, hc = resp_hdr_cands.most_common(1)[0]
            if hc >= 0.50 * max(1, len(num_resps)):
                hdr_tpl = [ht[0], ht[1]]
        gutter_sep = collections.Counter(r["sep"] for r in num_resps).most_common(1)[0][0] if num_resps else None
        gutter_w = int(statistics.median(r["pad_w"] for r in num_resps)) if num_resps else 0
        xml_tag = None
        if resp_xml_cands:
            xt, xc = resp_xml_cands.most_common(1)[0]
            if xc >= 0.50 * max(1, len(num_resps)):
                xml_tag = xt
        strip_suf = None
        if resp_suffix_cands:
            sf, sc = resp_suffix_cands.most_common(1)[0]
            if sc >= 0.40 * max(1, resp_total):
                strip_suf = sf

        prof = {
            "op_id": [nm, disc_key, disc_val],
            "n_calls": int(n),
            "role": role,
            "role_meta": role_meta,
            "key_order": best_order,
            "hdr_tpl": hdr_tpl,
            "gutter_sep": gutter_sep,
            "gutter_w": int(gutter_w),
            "xml_tag": xml_tag,
            "strip_suf": strip_suf,
        }
        if role not in role_ops or n > role_ops[role]["n_calls"]:
            role_ops[role] = prof

    tc_wrap = list(tc_wrap_ctr.most_common(1)[0][0]) if tc_wrap_ctr else ["\n", "\n"]
    json_seps = list(json_sep_ctr.most_common(1)[0][0]) if json_sep_ctr else [", ", ": "]
    return {
        "total_calls": int(total_calls),
        "non_empty_calls": int(non_empty_calls),
        "role_ops": role_ops,
        "tc_wrap": tc_wrap,
        "json_seps": json_seps,
    }


def _compile_role_runtime(role_trans: dict):
    """Precompiles regexes for `<0.5 ms/doc` turn-paired role transduction."""
    if not role_trans or not role_trans.get("rules"):
        return None
    by_name = {}
    by_disc = {}
    strip_sufs = []
    for raw_rule in role_trans["rules"]:
        rule = dict(raw_rule)
        s_nm, s_dk, s_dv = rule["src_op"]
        if rule["role"] == "file_view":
            s_sep = rule.get("src_gutter_sep")
            t_sep = rule.get("tgt_gutter_sep")
            t_w = int(rule.get("tgt_gutter_w", 0))
            if s_sep and t_sep and (s_sep != t_sep or t_w > 0):
                rule["_src_gutter_rx"] = re.compile(
                    r"^([ \t]*)(\d+)" + re.escape(s_sep) + r"(.*)$",
                    re.MULTILINE,
                )
            else:
                rule["_src_gutter_rx"] = None
            rule["_do_view_resp"] = bool(
                rule.get("src_xml_tag") or rule.get("tgt_hdr_tpl") or rule.get("_src_gutter_rx")
            )
        else:
            rule["_src_gutter_rx"] = None
            rule["_do_view_resp"] = False
        if rule.get("src_strip_suf"):
            strip_sufs.append(rule["src_strip_suf"])
        if s_dk is not None and s_dv is not None:
            if s_nm not in by_disc:
                by_disc[s_nm] = (s_dk, {})
            by_disc[s_nm][1][s_dv] = rule
        else:
            by_name[s_nm] = rule
    return {
        "tc_wrap": role_trans.get("tc_wrap") or ["\n", "\n"],
        "json_seps": role_trans.get("json_seps") or [", ", ": "],
        "_by_name": by_name,
        "_by_disc": by_disc,
        "_strip_sufs": tuple(strip_sufs),
    }


def _reformat_file_view_resp(resp: str, path_val: str, rule: dict) -> str:
    """Reformats a numbered file-view `<tool_response>` into target header + gutter format."""
    if not resp:
        return resp
    xml_tag = rule.get("src_xml_tag")
    body = resp
    if xml_tag:
        o_tag = f"<{xml_tag}>"
        c_tag = f"</{xml_tag}>"
        i0 = resp.find(o_tag)
        if i0 < 0:
            return resp
        i1 = resp.rfind(c_tag)
        if i1 <= i0:
            return resp
        body = resp[i0 + len(o_tag):i1]
    elif rule.get("tgt_hdr_tpl") is not None or rule.get("_src_gutter_rx") is not None:
        pr = _parse_numbered_resp(resp)
        if pr is None:
            return resp
        lines = resp.splitlines()
        body = "\n".join(lines[pr["first_idx"]:])

    g_rx = rule.get("_src_gutter_rx")
    tgt_sep = rule.get("tgt_gutter_sep")
    tgt_w = int(rule.get("tgt_gutter_w", 0))
    if g_rx is not None and tgt_sep is not None:
        if tgt_w > 0:
            def _sub_ln(m, _w=tgt_w, _s=tgt_sep):
                return f"{int(m.group(2)):>{_w}d}{_s}{m.group(3)}"
        else:
            def _sub_ln(m, _s=tgt_sep):
                return f"{m.group(2)}{_s}{m.group(3)}"
        body = g_rx.sub(_sub_ln, body)

    if body.startswith("\n"):
        body = body[1:]
    hdr = rule.get("tgt_hdr_tpl")
    if hdr and path_val:
        return f"{hdr[0]}{path_val}{hdr[1]}{body}"
    return body


def _transduce_role_turns(body: str, turn_end: str, rt_role: dict) -> str:
    """Turn-paired C-speed zero-hardcoding `<tool_call>` + `<tool_response>` functional transduction."""
    if "<tool_call>" not in body:
        return body
    turns = body.split(turn_end) if turn_end else [body]
    by_name = rt_role["_by_name"]
    by_disc = rt_role["_by_disc"]
    pre_ws, post_ws = rt_role["tc_wrap"][0], rt_role["tc_wrap"][1]
    j_seps = (rt_role["json_seps"][0], rt_role["json_seps"][1])
    any_strip_sufs = rt_role["_strip_sufs"]
    n_turns = len(turns)
    pending_queue = collections.deque()

    for ti in range(n_turns):
        t_cur = turns[ti]
        if "<tool_response>" in t_cur:
            out_r = []
            pos_r = 0
            changed_r = False
            n_tr_len = len(t_cur)
            while pos_r < n_tr_len:
                i_r = t_cur.find("<tool_response>", pos_r)
                if i_r < 0:
                    break
                s_r = i_r + 15
                j_r = t_cur.find("</tool_response>", s_r)
                if j_r < 0:
                    break
                inner = t_cur[s_r:j_r]
                new_inner = inner
                if pending_queue:
                    rule_r, path_r = pending_queue.popleft()
                    if rule_r is not None:
                        if rule_r["role"] == "file_view" and rule_r.get("_do_view_resp"):
                            new_inner = _reformat_file_view_resp(new_inner, path_r, rule_r)
                        ssuf = rule_r.get("src_strip_suf")
                        if ssuf and new_inner.rstrip().endswith(ssuf):
                            rs = new_inner.rstrip()
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                elif any_strip_sufs:
                    rs = new_inner.rstrip()
                    for ssuf in any_strip_sufs:
                        if rs.endswith(ssuf):
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                            break
                if new_inner is not inner:
                    out_r.append(t_cur[pos_r:s_r])
                    out_r.append(new_inner)
                    pos_r = j_r
                    changed_r = True
                else:
                    pos_r = j_r + 16
            if changed_r:
                out_r.append(t_cur[pos_r:])
                turns[ti] = "".join(out_r)
            continue

        if pending_queue:
            pending_queue.clear()

        if "<tool_call>" not in t_cur:
            continue
        think_end = t_cur.rfind("</think>")
        search_from = think_end + 8 if think_end >= 0 else 0
        if t_cur.find("<tool_call>", search_from) < 0:
            continue

        out_c = []
        pos_c = 0
        scan_c = search_from
        n_c = len(t_cur)
        call_pairs = []
        changed_c = False
        while scan_c < n_c:
            i_c = t_cur.find("<tool_call>", scan_c)
            if i_c < 0:
                break
            j_c = t_cur.find("</tool_call>", i_c + 11)
            if j_c < 0:
                break
            scan_c = j_c + 12
            inner_c = t_cur[i_c + 11:j_c]
            b0 = inner_c.find("{")
            b1 = inner_c.rfind("}")
            if b0 < 0 or b1 <= b0:
                call_pairs.append((None, ""))
                continue
            try:
                obj = json.loads(inner_c[b0:b1 + 1])
            except Exception:
                call_pairs.append((None, ""))
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
                call_pairs.append((None, ""))
                continue
            nm = obj["name"]
            args = obj["arguments"]
            rule = None
            if nm in by_disc:
                dk, dv_map = by_disc[nm]
                dv = args.get(dk)
                if isinstance(dv, str):
                    rule = dv_map.get(dv)
            if rule is None:
                rule = by_name.get(nm)
            if rule is None:
                call_pairs.append((None, ""))
                continue

            role = rule["role"]
            sm = rule["src_meta"]
            tm = rule["tgt_meta"]
            new_args = {}
            path_val = ""
            if rule.get("tgt_disc_key") and rule.get("tgt_disc_val") is not None:
                new_args[rule["tgt_disc_key"]] = rule["tgt_disc_val"]

            ok_map = True
            if role == "shell_exec":
                cmd_v = args.get(sm["cmd_k"])
                if not isinstance(cmd_v, str):
                    ok_map = False
                else:
                    new_args[tm["cmd_k"]] = cmd_v
                    if tm.get("timeout_k") and sm.get("timeout_k") and sm["timeout_k"] in args:
                        tv = args[sm["timeout_k"]]
                        if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                            scale = float(rule.get("timeout_scale", 1.0))
                            new_args[tm["timeout_k"]] = max(1, int(round(tv * scale)))
                    if tm.get("workdir_k") and sm.get("workdir_k") and isinstance(args.get(sm["workdir_k"]), str):
                        new_args[tm["workdir_k"]] = args[sm["workdir_k"]]
            elif role == "file_view":
                pv = args.get(sm["path_k"])
                if not isinstance(pv, str):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    if tm.get("range_k"):
                        if sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                            new_args[tm["range_k"]] = args[sm["range_k"]]
                        else:
                            off_v = args.get(sm["offset_k"]) if sm.get("offset_k") else None
                            lim_v = args.get(sm["limit_k"]) if sm.get("limit_k") else None
                            has_off = isinstance(off_v, int) and not isinstance(off_v, bool) and off_v >= 1
                            has_lim = isinstance(lim_v, int) and not isinstance(lim_v, bool) and lim_v >= 1
                            if has_off and has_lim:
                                new_args[tm["range_k"]] = [off_v, off_v + lim_v - 1]
                            elif has_off and off_v > 1:
                                new_args[tm["range_k"]] = [off_v, -1]
                            elif has_lim:
                                new_args[tm["range_k"]] = [1, lim_v]
                    elif sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                        r0, r1 = args[sm["range_k"]]
                        if tm.get("offset_k"):
                            new_args[tm["offset_k"]] = r0
                        if tm.get("limit_k") and r1 >= r0:
                            new_args[tm["limit_k"]] = r1 - r0 + 1
            elif role == "file_edit":
                pv = args.get(sm["path_k"])
                ov = args.get(sm["old_k"])
                nv = args.get(sm["new_k"])
                if not (isinstance(pv, str) and isinstance(ov, str) and isinstance(nv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["old_k"]] = ov
                    new_args[tm["new_k"]] = nv
            elif role == "file_create":
                pv = args.get(sm["path_k"])
                tv = args.get(sm["text_k"])
                if not (isinstance(pv, str) and isinstance(tv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["text_k"]] = tv
            else:
                ok_map = False

            if not ok_map:
                call_pairs.append((None, ""))
                continue

            ord_args = {}
            for k_ord in rule["tgt_key_order"]:
                if k_ord in new_args:
                    ord_args[k_ord] = new_args[k_ord]
            for k_rem, v_rem in new_args.items():
                if k_rem not in ord_args:
                    ord_args[k_rem] = v_rem

            new_js = json.dumps(
                {"name": rule["tgt_name"], "arguments": ord_args},
                ensure_ascii=False,
                separators=j_seps,
            )
            out_c.append(t_cur[pos_c:i_c])
            out_c.append(f"<tool_call>{pre_ws}{new_js}{post_ws}</tool_call>")
            pos_c = j_c + 12
            changed_c = True
            call_pairs.append((rule, path_val))

        if changed_c:
            out_c.append(t_cur[pos_c:])
            turns[ti] = "".join(out_c)
        if call_pairs:
            pending_queue = collections.deque(call_pairs)

    return turn_end.join(turns) if turn_end else turns[0]


def _extract_framing_shingles(text: str, max_per_doc: int = 24) -> set:
    """Dataset-agnostic structural framing shingles right after role headers and tool responses."""
    out = set()
    pos = 0
    tag_eh = "<|end_header_id|>\n"
    while len(out) < max_per_doc:
        idx = text.find(tag_eh, pos)
        if idx < 0:
            break
        s = idx + len(tag_eh)
        snip = text[s:s + 36]
        if len(snip) >= 12:
            out.add(("eh", snip[:16]))
        pos = s + 16
    pos = 0
    tag_tr = "<tool_response>"
    while len(out) < max_per_doc + 12:
        idx = text.find(tag_tr, pos)
        if idx < 0:
            break
        s = idx + len(tag_tr)
        snip = text[s:s + 24]
        if len(snip) >= 8:
            out.add(("tr", snip[:12]))
        pos = s + 16
    return out


def _probe_gzip_member_offsets(gz_path: str, max_probes: int = 5) -> list:
    """Finds valid mid-file multi-member gzip boundaries (`\\x1f\\x8b\\x08`) for O(1) parallel rank seeking."""
    offsets = [0]
    try:
        fsize = os.path.getsize(gz_path)
    except OSError:
        return offsets
    if fsize < (32 << 20):
        return offsets

    fracs = [i / float(max_probes + 1) for i in range(1, max_probes + 1)]
    try:
        with open(gz_path, "rb") as f:
            for fr in fracs:
                pos0 = int(fsize * fr)
                f.seek(pos0)
                buf = f.read(131072)
                idx = 0
                while True:
                    hit = buf.find(b"\x1f\x8b\x08", idx)
                    if hit < 0 or hit + 16 >= len(buf):
                        break
                    flg = buf[hit + 3]
                    if flg in (0, 8):
                        cand = pos0 + hit
                        try:
                            f.seek(cand)
                            comp = f.read(16384)
                            dec = zlib.decompressobj(31).decompress(comp, 8192)
                            if b'{"' in dec[:256] or b'\n{"' in dec:
                                if cand - offsets[-1] >= (8 << 20):
                                    offsets.append(cand)
                                break
                        except Exception:
                            pass
                    idx = hit + 3
    except OSError:
        pass
    return offsets


def _read_primary_sample_repo_keys(train_dir: str, sample_idxs: np.ndarray) -> dict:
    """Reads `repo_key` only up to line 32 from `sessions.jsonl.gz` if present (`~0.25 s`), graceful empty fallback."""
    out = {}
    if len(sample_idxs) == 0:
        return out
    gz_path = os.path.join(train_dir, "sessions.jsonl.gz")
    if not os.path.isfile(gz_path):
        return out
    want = {int(i) for i in sample_idxs if int(i) <= 32}
    if not want:
        return out
    max_idx = max(want)
    try:
        with _open_fast_gzip_reader(gz_path, buf_size=262144) as f:
            for ln_i in range(max_idx + 1):
                ln = f.readline()
                if not ln:
                    break
                if ln_i in want:
                    m = _REPO_BYTES_RE.search(ln[:640] if len(ln) <= 1280 else (ln[:640] + b"\n" + ln[-640:]))
                    if m:
                        out[ln_i] = canon_repo_key(m.group(1).decode("utf-8", errors="ignore"))
    except Exception:
        pass
    return out


def _infer_primary_root_fmt(path_samples: list):
    """Learns `(root_dir, repo_ver_suffix)` dynamically from `(canon_rk, path)` pairs on primary `/data/train`."""
    fmt_ctr = collections.Counter()
    n_rk_paths = 0
    for rk_c, val in path_samples:
        if rk_c and "_" in rk_c:
            org, repo = rk_c.split("_", 1)
            sp = val.split("/")
            if len(sp) >= 3 and sp[1] and sp[1] not in _SYS_IGNORE_DIRS:
                n_rk_paths += 1
                pref = f"{org}__{repo}"
                if sp[2].startswith(pref):
                    fmt_ctr[(sp[1], sp[2][len(pref):])] += 1
    if n_rk_paths >= 12 and fmt_ctr:
        top_fmt, top_n = fmt_ctr.most_common(1)[0]
        if top_n >= 0.70 * n_rk_paths:
            return [top_fmt[0], top_fmt[1]]
    return None


def _detect_subset_path_mode(root_fmt, sub_path_samples: list) -> tuple:
    """Detects `('const_root', sub_root_dir)` or `('short_repo', '')` vs `(None, '')` with zero hardcoded dir names."""
    if not root_fmt or not sub_path_samples:
        return None, ""
    t_dir, t_suf = root_fmt[0], root_fmt[1]
    n_p = 0
    n_exact = 0
    n_short = 0
    dir_ctr = collections.Counter()
    for rk_c, val in sub_path_samples:
        sp_v = val.split("/")
        if len(sp_v) < 2 or not sp_v[1] or sp_v[1] in _SYS_IGNORE_DIRS:
            continue
        n_p += 1
        dir_ctr[sp_v[1]] += 1
        if rk_c and "_" in rk_c and len(sp_v) >= 3:
            org, repo = rk_c.split("_", 1)
            if sp_v[1] == t_dir and sp_v[2] == f"{org}__{repo}{t_suf}":
                n_exact += 1
            elif sp_v[1] == t_dir and sp_v[2] == repo:
                n_short += 1
    if n_p >= 6:
        if n_short >= 0.50 * n_p:
            return "short_repo", ""
        if n_exact < 0.70 * n_p and dir_ctr:
            top_d, top_dn = dir_ctr.most_common(1)[0]
            if top_d != t_dir and len(top_d) >= 4 and top_dn >= 0.70 * n_p:
                return "const_root", str(top_d)
            if n_short > 0:
                return "short_repo", ""
    return None, ""


def discover_extra_corpora(
    train_dir: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    bos_id: int,
    base_vocab: int,
    n_ctrl_bos: int = 8,
    agent_bos_ctrl: bool = True,
    seed: int = 1337,
    probe_lines: int = 24,
    min_compat: float = 0.55,
    pri_modal_sys: str = "",
) -> dict:
    """Dynamically probes `os.path.join(train_dir, 'extra')` on Rank 0 (`~0.9 s` via PyArrow gzip, zero hardcoding)."""
    t0 = time.perf_counter()
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return {
            "enabled": False,
            "reason": "no_extra_dir",
            "sources": [],
            "rejected": [],
            "dominant_cmd_tool": "",
            "discover_s": round(time.perf_counter() - t0, 3),
        }

    # 1. Profile primary `/data/train` tool schema, `<think>` rate, functional roles, and workspace path format
    n_pri = len(src_offs)
    rng = np.random.default_rng(seed + 31415)
    head_k = min(24, n_pri)
    if n_pri > 64:
        tail_choices = rng.choice(np.arange(head_k, n_pri), size=min(40, n_pri - head_k), replace=False)
        pri_idxs = np.concatenate([np.arange(head_k), tail_choices])
    else:
        pri_idxs = np.arange(n_pri)
    pri_rk_map = _read_primary_sample_repo_keys(train_dir, pri_idxs)

    pri_tools = collections.Counter()
    pri_cmd_tools = collections.Counter()
    pri_sig_counts = collections.Counter()
    pri_empty_args = 0
    pri_total_tc = 0
    pri_shingle_counts = collections.Counter()
    pri_tr_prefixes = collections.Counter()
    pri_sys_counts = collections.Counter()
    pri_path_samples = []
    pri_docs_for_roles = []
    pri_think_hits = 0
    pri_valid_docs = 0
    pri_tr_tot = 0
    pri_tr_json = 0

    for idx in pri_idxs:
        idx_i = int(idx)
        slo, shi = int(src_offs[idx_i, 0]), int(src_offs[idx_i, 1])
        if shi - slo <= 8:
            continue
        head_end = min(shi, slo + 10240)
        txt = src_dec.decode_body(src_toks, slo, head_end)[0]
        if not txt:
            continue
        tail_txt = src_dec.decode_body(src_toks, max(head_end, shi - 6144), shi)[0] if shi > head_end else ""
        tc_probe_pri = (txt + "\n" + tail_txt) if tail_txt else txt
        role_doc_pri = (txt + _EOT_TAG_STR + tail_txt) if tail_txt else txt
        pri_valid_docs += 1
        pri_docs_for_roles.append(role_doc_pri)
        if _ASST_THINK_RE.search(txt) is not None:
            pri_think_hits += 1
        sb = _extract_sys_body(txt)
        if len(sb) >= 64:
            pri_sys_counts[sb] += 1
        ntr, njs, pref_c = _probe_json_tr_stats(txt)
        pri_tr_tot += ntr
        pri_tr_json += njs
        pri_tr_prefixes.update(pref_c)
        for sh in _extract_framing_shingles(txt):
            pri_shingle_counts[sh] += 1
        tc_c, cmd_c, sig_c, emp_c, n_tc = _probe_tool_call_stats(
            tc_probe_pri, rk_c=pri_rk_map.get(idx_i, ""), path_samples=pri_path_samples
        )
        pri_tools.update(tc_c)
        pri_cmd_tools.update(cmd_c)
        pri_sig_counts.update(sig_c)
        pri_empty_args += sum(emp_c.values())
        pri_total_tc += n_tc

    pri_think_rate = float(pri_think_hits) / float(max(1, pri_valid_docs))
    pri_json_tr_rate = float(pri_tr_json) / float(max(1, pri_tr_tot)) if pri_tr_tot > 0 else 0.0
    pri_empty_args_rate = float(pri_empty_args) / float(max(1, pri_total_tc))
    target_tool_set = {t for t, c in pri_tools.items() if c >= 2} or set(pri_tools.keys())
    dominant_cmd_tool = pri_cmd_tools.most_common(1)[0][0] if pri_cmd_tools else ""
    primary_shingles = {sh for sh, c in pri_shingle_counts.most_common(64) if c >= 2}
    if not pri_modal_sys and pri_sys_counts:
        top_sb, top_sb_cnt = pri_sys_counts.most_common(1)[0]
        if top_sb_cnt >= max(4, pri_valid_docs // 3):
            pri_modal_sys = top_sb

    pri_root_fmt = _infer_primary_root_fmt(pri_path_samples)
    pri_role_prof = _profile_role_ops(pri_docs_for_roles, turn_end=_EOT_TAG_STR)
    pri_role_ops = pri_role_prof.get("role_ops") or {}

    sig_by_key = collections.defaultdict(collections.Counter)
    for (tn, sig), cnt in pri_sig_counts.items():
        if tn in target_tool_set and len(sig) >= 1:
            sig_by_key[sig][tn] += cnt
    pri_sig_to_tool = {}
    for sig, tc_map in sig_by_key.items():
        tot_s = sum(tc_map.values())
        top_tn, top_c = tc_map.most_common(1)[0]
        if top_c >= 2 and float(top_c) / float(max(1, tot_s)) >= 0.75:
            pri_sig_to_tool[sig] = top_tn

    # 2. Scan candidate subdirectories under `extra/` in parallel via PyArrow C++ gzip
    try:
        cand_names = sorted(os.listdir(extra_root))
    except OSError:
        cand_names = []

    def _probe_one_candidate(name: str):
        sub_dir = os.path.join(extra_root, name)
        gz_path = os.path.join(sub_dir, "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            return None
        lines_read = 0
        valid_hits = 0
        think_hits = 0
        res_field_hits = 0
        res1_hits = 0
        tr_tot = 0
        tr_json = 0
        tr_prefixes = collections.Counter()
        tr_json_keys = collections.Counter()
        tr_json_chars = collections.Counter()
        tr_json_pairs = collections.Counter()
        sys_counts = collections.Counter()
        tool_counts = collections.Counter()
        cmd_tool_counts = collections.Counter()
        sig_counts = collections.Counter()
        empty_by_tool = collections.Counter()
        lang_counts = collections.Counter()
        sub_shingles = collections.Counter()
        sub_path_samples = []
        probed_docs = []
        try:
            with _open_fast_gzip_reader(gz_path, buf_size=262144) as gf:
                for _ in range(max(12, int(probe_lines))):
                    ln = gf.readline()
                    if not ln:
                        break
                    lines_read += 1
                    head_b = ln[:640] if len(ln) <= 1280 else (ln[:640] + b"\n" + ln[-640:])
                    if any(p in head_b for p in _RES_ANY_PATTERNS):
                        res_field_hits += 1
                    if any(p in head_b for p in _RES1_PATTERNS):
                        res1_hits += 1
                    ml = _LANG_BYTES_RE.search(head_b)
                    if ml:
                        lang_counts[ml.group(1)] += 1
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    txt = obj.get("text")
                    if not isinstance(txt, str) or len(txt) < 128:
                        continue
                    rk_c = canon_repo_key(str(obj.get("repo_key") or obj.get("repo") or ""))
                    if obj.get("resolved") in (0, 1, True, False) and res_field_hits < lines_read:
                        res_field_hits = max(res_field_hits, 1)
                    if "<|start_header_id|>" in txt and "<tool_call>" in txt and '"arguments"' in txt:
                        valid_hits += 1
                        if len(probed_docs) < 24:
                            probed_docs.append(
                                txt if len(txt) <= 98304 else (txt[:57344] + _EOT_TAG_STR + txt[-40960:])
                            )
                    if _ASST_THINK_RE.search(txt) is not None:
                        think_hits += 1
                    sb = _extract_sys_body(txt)
                    if len(sb) >= 64:
                        sys_counts[sb] += 1
                    if tr_tot < 48:
                        ntr, njs, pref_c = _probe_json_tr_stats(
                            txt[:32768],
                            str_key_counts=tr_json_keys,
                            str_key_chars=tr_json_chars,
                            pair_counts=tr_json_pairs,
                            max_blocks=6,
                        )
                        tr_tot += ntr
                        tr_json += njs
                        tr_prefixes.update(pref_c)
                    for sh in _extract_framing_shingles(txt[:16384]):
                        sub_shingles[sh] += 1
                    tc_probe_sub = txt if len(txt) <= 32768 else (txt[:24576] + "\n" + txt[-8192:])
                    tc_c, cmd_c, sig_c, emp_c, _ = _probe_tool_call_stats(
                        tc_probe_sub, rk_c=rk_c, path_samples=sub_path_samples
                    )
                    tool_counts.update(tc_c)
                    cmd_tool_counts.update(cmd_c)
                    sig_counts.update(sig_c)
                    empty_by_tool.update(emp_c)
        except Exception:
            return None
        if lines_read < 4:
            return None
        return {
            "name": name,
            "gz_path": gz_path,
            "lines_read": lines_read,
            "valid_hits": valid_hits,
            "valid_rate": float(valid_hits) / float(lines_read),
            "think_rate": float(think_hits) / float(max(1, valid_hits if valid_hits > 0 else lines_read)),
            "json_tr_rate": float(tr_json) / float(max(1, tr_tot)) if tr_tot > 0 else 0.0,
            "tr_tot": tr_tot,
            "tr_json": tr_json,
            "tr_prefixes": tr_prefixes,
            "tr_json_keys": tr_json_keys,
            "tr_json_chars": tr_json_chars,
            "tr_json_pairs": tr_json_pairs,
            "sys_counts": sys_counts,
            "has_res_frac": float(res_field_hits) / float(lines_read),
            "res1_rate": float(res1_hits) / float(lines_read),
            "tool_counts": tool_counts,
            "cmd_tool_counts": cmd_tool_counts,
            "sig_counts": sig_counts,
            "empty_by_tool": empty_by_tool,
            "lang_counts": lang_counts,
            "sub_shingles": {sh for sh, c in sub_shingles.items() if c >= 2},
            "sub_path_samples": sub_path_samples,
            "probed_docs": probed_docs,
        }

    raw_candidates = []
    any_res_tracked = False
    if cand_names:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(cand_names))) as ex_p:
            for item in ex_p.map(_probe_one_candidate, cand_names):
                if item is not None:
                    if item["has_res_frac"] >= 0.50:
                        any_res_tracked = True
                    raw_candidates.append(item)

    sources = []
    rejected = []
    max_ctrl_slots = max(1, int(n_ctrl_bos) - 1)

    for cand in raw_candidates:
        tot_tc = sum(cand["tool_counts"].values())
        if cand["valid_rate"] < 0.40 or tot_tc == 0:
            rejected.append((cand["name"], "low_valid_or_no_tc", round(cand["valid_rate"], 3)))
            continue
        if any_res_tracked and cand["has_res_frac"] < 0.50:
            rejected.append((cand["name"], "missing_outcome_label", round(cand["has_res_frac"], 3)))
            continue
        if cand["has_res_frac"] >= 0.50 and cand["res1_rate"] < 0.05:
            rejected.append((cand["name"], "low_res1_in_probe", round(cand["res1_rate"], 3)))
            continue

        think_match = abs(cand["think_rate"] - pri_think_rate) <= 0.25
        if pri_think_rate >= 0.75 and not think_match:
            rejected.append((cand["name"], "think_mismatch", round(cand["think_rate"], 3)))
            continue

        cand_empty_tc = sum(cand["empty_by_tool"].values())
        cand_empty_rate = float(cand_empty_tc) / float(max(1, tot_tc))
        mask_empty_args = bool(pri_empty_args_rate < 0.01 and (cand_empty_tc >= 1 or cand_empty_rate >= 0.01))

        exact_tc = sum(cnt for tn, cnt in cand["tool_counts"].items() if tn in target_tool_set)
        tool_overlap = float(exact_tc) / float(max(1, tot_tc))

        cand_sig_by_tool = collections.defaultdict(collections.Counter)
        for (tn, sig), cnt in cand["sig_counts"].items():
            cand_sig_by_tool[tn][sig] += cnt

        alias_map = {}
        alias_tc = 0
        empty_stub_tc = 0
        for tn, tot_tn in cand["tool_counts"].items():
            if tn in target_tool_set:
                continue
            emp_tn = cand["empty_by_tool"].get(tn, 0)
            non_emp_tn = max(0, tot_tn - emp_tn)
            if mask_empty_args and tot_tn >= 1 and float(emp_tn) / float(max(1, tot_tn)) >= 0.80:
                empty_stub_tc += emp_tn
                continue
            mapped_target = ""
            if non_emp_tn >= 2 and cand_sig_by_tool[tn]:
                dom_sig, dom_cnt = cand_sig_by_tool[tn].most_common(1)[0]
                if float(dom_cnt) / float(max(1, non_emp_tn)) >= 0.75 and dom_sig in pri_sig_to_tool:
                    mapped_target = pri_sig_to_tool[dom_sig]
            if not mapped_target and dominant_cmd_tool and non_emp_tn >= 2:
                cmd_cnt = cand["cmd_tool_counts"].get(tn, 0)
                if float(cmd_cnt) / float(max(1, non_emp_tn)) >= 0.65:
                    mapped_target = dominant_cmd_tool
            if mapped_target:
                alias_map[tn] = mapped_target
                alias_tc += non_emp_tn

        eff_denom = max(1, tot_tc - empty_stub_tc)
        eff_exact_overlap = float(exact_tc) / float(eff_denom)
        alias_cov = float(alias_tc) / float(eff_denom)
        direct_cov = eff_exact_overlap + alias_cov

        # Zero-hardcoding Universal Schema Transduction (`UST v3`) when key-signature isomorphism is incomplete
        role_trans = None
        ust_cov = 0.0
        if direct_cov < 0.85 and pri_role_ops and cand["probed_docs"]:
            unwrap_probe_docs = cand["probed_docs"]
            if pri_json_tr_rate < 0.15 and cand["json_tr_rate"] > 0.50:
                unwrap_probe_docs = [_unwrap_json_tool_responses(d) for d in unwrap_probe_docs]
            s_rprof = _profile_role_ops(unwrap_probe_docs, turn_end=_EOT_TAG_STR)
            s_ops = s_rprof.get("role_ops") or {}
            s_non_emp = int(s_rprof.get("non_empty_calls", 0))
            matched_roles = [r for r in sorted(s_ops.keys()) if r in pri_role_ops]
            mapped_calls = sum(int(s_ops[r]["n_calls"]) for r in matched_roles)
            # `OffPolicyToolMask` (`cat = 10` -> `0.0` weight) masks any residual unmapped search `<tool_call>` spans
            # while keeping `<tool_response>` context intact, unlocking full `UST-13` SWE trajectory coverage.
            if s_non_emp >= 12 and len(matched_roles) >= 2 and mapped_calls >= 0.72 * s_non_emp:
                rules = []
                for r in matched_roles:
                    sp_r = s_ops[r]
                    tp_r = pri_role_ops[r]
                    t_scale = 1.0
                    if r == "shell_exec":
                        s_tm = float(sp_r["role_meta"].get("timeout_med", 0.0))
                        t_tm = float(tp_r["role_meta"].get("timeout_med", 0.0))
                        if s_tm > 0.0 and t_tm > 0.0:
                            ratio = s_tm / t_tm
                            if ratio >= 500.0:
                                t_scale = 0.001
                            elif ratio <= 0.002:
                                t_scale = 1000.0
                    s_suf = sp_r.get("strip_suf")
                    if s_suf and s_suf == tp_r.get("strip_suf"):
                        s_suf = None
                    rules.append({
                        "role": r,
                        "src_op": sp_r["op_id"],
                        "tgt_name": tp_r["op_id"][0],
                        "tgt_disc_key": tp_r["op_id"][1],
                        "tgt_disc_val": tp_r["op_id"][2],
                        "tgt_key_order": tp_r["key_order"],
                        "src_meta": sp_r["role_meta"],
                        "tgt_meta": tp_r["role_meta"],
                        "timeout_scale": t_scale,
                        "src_xml_tag": sp_r.get("xml_tag"),
                        "src_gutter_sep": sp_r.get("gutter_sep"),
                        "tgt_hdr_tpl": tp_r.get("hdr_tpl"),
                        "tgt_gutter_sep": tp_r.get("gutter_sep"),
                        "tgt_gutter_w": int(tp_r.get("gutter_w", 0)),
                        "src_strip_suf": s_suf,
                    })
                ust_cov = float(mapped_calls) / float(max(1, s_non_emp))
                role_trans = {
                    "tc_wrap": pri_role_prof.get("tc_wrap") or ["\n", "\n"],
                    "json_seps": pri_role_prof.get("json_seps") or [", ", ": "],
                    "mapped_share": round(ust_cov, 4),
                    "rules": rules,
                }
                alias_map = {}

        if role_trans is None:
            # Reject mixed harnesses that carry substantial unmapped off-policy tools
            if (eff_exact_overlap < 0.05 and alias_cov < 0.25) or (direct_cov < 0.80):
                rejected.append((cand["name"], "incompatible_tools", round(direct_cov, 3)))
                continue

        tot_l = sum(cand["lang_counts"].values())
        lang_ent = 0.0
        if tot_l > 0:
            for cnt in cand["lang_counts"].values():
                p = float(cnt) / float(tot_l)
                if p > 0.0:
                    lang_ent -= p * math.log(p, 2)

        if primary_shingles or cand["sub_shingles"]:
            inter = len(primary_shingles & cand["sub_shingles"])
            union = max(1, len(primary_shingles | cand["sub_shingles"]))
            framing_jac = float(inter) / float(union)
        else:
            framing_jac = 0.5

        eff_tool_match = min(
            1.0,
            (0.85 * ust_cov) if role_trans is not None else (eff_exact_overlap + 0.75 * alias_cov),
        )
        think_sim = 1.0 - abs(cand["think_rate"] - pri_think_rate)
        compat = (
            0.72 * eff_tool_match
            + 0.18 * min(1.0, framing_jac * 6.0)
            + 0.10 * think_sim
        )
        if compat < float(min_compat):
            rejected.append((cand["name"], "below_min_compat", round(compat, 3)))
            continue

        name_crc = zlib.crc32(cand["name"].encode("utf-8")) & 0xFFFFFFFF
        unwrap_json_tr = bool(pri_json_tr_rate < 0.15 and cand["json_tr_rate"] > 0.50)
        resp_json_key = ""
        resp_json_pair_keys = None
        if unwrap_json_tr and cand["tr_json"] >= 4:
            cand_jks = [
                k for k, cnt in cand["tr_json_keys"].items()
                if cnt >= 0.40 * cand["tr_json"]
            ]
            if cand_jks:
                resp_json_key = max(cand_jks, key=lambda k: cand["tr_json_chars"].get(k, 0))
            pair_cands = [
                (pair, cnt)
                for pair, cnt in cand["tr_json_pairs"].items()
                if cnt >= 2 and (not resp_json_key or (pair[0] != resp_json_key and pair[1] != resp_json_key))
            ]
            if pair_cands:
                best_pair = max(
                    pair_cands,
                    key=lambda kv: (kv[1], cand["tr_json_chars"].get(kv[0][0], 0) + cand["tr_json_chars"].get(kv[0][1], 0)),
                )[0]
                resp_json_pair_keys = [best_pair[0], best_pair[1]]

        strip_tr_prefix = ""
        if cand["tr_tot"] >= 4 and cand["tr_prefixes"]:
            top_pref, top_pcnt = cand["tr_prefixes"].most_common(1)[0]
            pri_pfrac = float(pri_tr_prefixes.get(top_pref, 0)) / float(max(1, pri_tr_tot))
            if float(top_pcnt) / float(cand["tr_tot"]) >= 0.75 and pri_pfrac < 0.05:
                strip_tr_prefix = top_pref

        if role_trans is None and eff_exact_overlap >= 0.95 and not alias_map:
            tier = 1
            weight = 1.00
            slot_rel = 1 + (name_crc % min(2, max_ctrl_slots))
        elif role_trans is not None or eff_exact_overlap >= 0.35:
            tier = 2
            weight = 0.50
            slot_rel = min(3 + (name_crc & 1), max_ctrl_slots)
        else:
            tier = 3
            weight = 0.35
            slot_rel = min(5 + (name_crc & 1), max_ctrl_slots)

        # Modal static `<system>` body alignment across all tiers (`SystemBodyMacro` 1-token hit, including 508B prompts)
        sys_swap_from = ""
        sys_swap_to = ""
        replace_any_sys = False
        if pri_modal_sys and cand["sys_counts"]:
            cand_sb, cand_sb_cnt = cand["sys_counts"].most_common(1)[0]
            if (
                cand_sb != pri_modal_sys
                and cand_sb_cnt >= max(3, int(0.70 * max(1, cand["valid_hits"])))
            ):
                sys_swap_from = cand_sb
                sys_swap_to = pri_modal_sys
            elif role_trans is not None:
                # Dynamic per-session `<system>` prompts on UST subsets describe source-harness tools; replace cleanly
                replace_any_sys = True
                sys_swap_to = pri_modal_sys

        path_mode, sub_root_dir = _detect_subset_path_mode(pri_root_fmt, cand["sub_path_samples"])

        slot_rel = max(1, min(max_ctrl_slots, int(slot_rel)))
        ctrl_id = int(base_vocab + slot_rel) if (agent_bos_ctrl and n_ctrl_bos > 0) else int(bos_id)

        try:
            gz_bytes = int(os.path.getsize(cand["gz_path"]))
        except OSError:
            gz_bytes = 0

        sources.append({
            "name": cand["name"],
            "gz_path": cand["gz_path"],
            "gz_bytes": gz_bytes,
            "tier": int(tier),
            "weight": float(weight),
            "compat": round(float(compat), 4),
            "tool_overlap": round(float(tool_overlap), 4),
            "think_rate": round(float(cand["think_rate"]), 3),
            "think_match": bool(think_match),
            "unwrap_json_tr": bool(unwrap_json_tr),
            "resp_json_key": resp_json_key,
            "resp_json_pair_keys": resp_json_pair_keys,
            "strip_tr_prefix": strip_tr_prefix,
            "mask_empty_args": bool(mask_empty_args),
            "sys_swap_from": sys_swap_from,
            "sys_swap_to": sys_swap_to,
            "replace_any_sys": bool(replace_any_sys),
            "target_tools": sorted(target_tool_set),
            "path_mode": path_mode,
            "sub_root_dir": sub_root_dir,
            "target_root_fmt": pri_root_fmt if path_mode else None,
            "role_trans": role_trans,
            "framing_jac": round(float(framing_jac), 3),
            "lang_ent": round(float(lang_ent), 3),
            "require_res1": bool(cand["has_res_frac"] >= 0.50),
            "alias_map": alias_map,
            "member_offsets": [0],
            "ctrl_id": int(ctrl_id),
            "ctrl_slot": int(slot_rel) if (agent_bos_ctrl and n_ctrl_bos > 0) else -1,
        })

    # 3. Deferred multi-member gzip boundary probe ONLY on accepted subsets in parallel
    if sources:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(sources))) as ex_m:
            offs_list = list(ex_m.map(lambda s: _probe_gzip_member_offsets(s["gz_path"]), sources))
        for src_d, m_offs in zip(sources, offs_list):
            src_d["member_offsets"] = m_offs or [0]

    sources.sort(key=lambda d: (-d["weight"], -d["compat"], d["name"]))
    return {
        "enabled": len(sources) > 0,
        "reason": "ok" if sources else "no_compatible_sources",
        "sources": sources,
        "rejected": rejected,
        "dominant_cmd_tool": dominant_cmd_tool,
        "primary_root_fmt": pri_root_fmt,
        "primary_roles": sorted(pri_role_ops.keys()),
        "primary_think_rate": round(pri_think_rate, 3),
        "primary_empty_args_rate": round(pri_empty_args_rate, 4),
        "discover_s": round(time.perf_counter() - t0, 3),
    }


def compute_extra_p_schedule(
    t_frac: float,
    p_peak: float,
    anneal_start: float = 0.58,
    anneal_end: float = 0.78,
    ramp_start: float = 0.0,
    ramp_end: float = 0.0,
) -> float:
    """Pass-gated warmup ramp `[ramp_start, ramp_end]` + cosine anneal `[anneal_start, anneal_end] -> 0.0`."""
    if p_peak <= 0.0 or t_frac >= anneal_end:
        return 0.0
    if ramp_end > ramp_start:
        if t_frac <= ramp_start:
            return 0.0
        if t_frac < ramp_end:
            r_prog = min(1.0, max(0.0, (t_frac - ramp_start) / max(1e-6, ramp_end - ramp_start)))
            return float(p_peak) * 0.5 * (1.0 - math.cos(math.pi * r_prog))
    if t_frac <= anneal_start:
        return float(p_peak)
    prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)))
    return float(p_peak) * 0.5 * (1.0 + math.cos(math.pi * prog))


def choose_adaptive_p_extra_peak(
    primary_res1_toks: int,
    eff_target_wall: float,
    explicit_p_max: float = -1.0,
    est_tok_per_s: float = 1.38e6,
) -> float:
    """Dataset-adaptive `p_extra` peak (`README.md §1.2`): caps multi-epoch repetition on small corpora (`sub10`),
    injects ~28% 1-pass novel-repo trajectories during `[0, 0.78]` on ~1-2x `60m` runs (`nanotb/297`), and scales
    down smoothly if total budget is <0.9x of primary `resolved=1` tokens."""
    if explicit_p_max >= 0.0:
        return min(0.85, float(explicit_p_max))
    est_tot = max(1.0, float(eff_target_wall) * float(est_tok_per_s))
    est_passes = est_tot / float(max(1, primary_res1_toks))
    if est_passes >= 4.0:
        return min(0.66, max(0.42, 1.0 - 2.40 / est_passes))
    if est_passes >= 0.90:
        return min(0.45, max(0.38, 0.36 + 0.04 * est_passes))
    return max(0.15, 0.40 * (est_passes / 0.90))


def _iter_gzip_lines_from_offset(gz_path: str, start_offset: int, stop_evt: threading.Event, proc_holder: list):
    """Streams newline-delimited bytes from `gz_path` starting at gzip member `start_offset` via C++ `pyarrow`
    (when `start_offset == 0`) or C `gzip -dc` / multi-member `zlib` fallback."""
    if start_offset == 0 and _HAS_PA:
        try:
            with _pa.input_stream(gz_path, compression="gzip") as st:
                carry = b""
                while not stop_evt.is_set():
                    chunk = st.read(4 << 20)
                    if not chunk:
                        if carry:
                            yield carry
                        break
                    buf = carry + chunk
                    parts = buf.split(b"\n")
                    carry = parts.pop()
                    for p in parts:
                        if stop_evt.is_set():
                            break
                        yield p + b"\n"
            return
        except Exception:
            pass

    gzip_bin = shutil.which("gzip")
    if gzip_bin is not None:
        raw_f = None
        proc = None
        try:
            raw_f = open(gz_path, "rb")
            if start_offset > 0:
                os.lseek(raw_f.fileno(), int(start_offset), os.SEEK_SET)
            proc = subprocess.Popen(
                [gzip_bin, "-dc"],
                stdin=raw_f,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=1 << 20,
            )
            proc_holder[0] = proc
            stdout = proc.stdout
            if stdout is not None:
                while not stop_evt.is_set():
                    ln = stdout.readline()
                    if not ln:
                        break
                    yield ln
            return
        except Exception:
            pass
        finally:
            proc_holder[0] = None
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                except Exception:
                    pass
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
            if raw_f is not None:
                try:
                    raw_f.close()
                except Exception:
                    pass

    try:
        with open(gz_path, "rb") as f:
            if start_offset > 0:
                f.seek(int(start_offset))
            dec = zlib.decompressobj(31)
            carry = b""
            eof = False
            while not stop_evt.is_set() and not eof:
                chunk = f.read(262144)
                if not chunk:
                    eof = True
                    data = dec.flush()
                else:
                    data = dec.decompress(chunk)
                    while dec.unused_data and not stop_evt.is_set():
                        rem = dec.unused_data
                        dec = zlib.decompressobj(31)
                        data += dec.decompress(rem)
                if data:
                    buf = carry + data
                    parts = buf.split(b"\n")
                    carry = parts.pop()
                    for p in parts:
                        yield p + b"\n"
    except Exception:
        return


def normalize_extra_session_text(
    txt: str,
    rk_c: str,
    src: dict,
    alias_pairs: tuple,
    role_rt: dict = None,
    const_root_rx=None,
    short_rx_cache: dict = None,
) -> str:
    """Applies `sys_swap`, JSON `<tool_response>` unwrapping, `UST v3` role transduction / tool alias,
    uppercase `<tool_response>` prefix stripping, and dynamic workspace path-root alignment (`< 0.5 ms/doc`)."""
    sys_from = str(src.get("sys_swap_from") or "")
    sys_to = str(src.get("sys_swap_to") or "")
    if sys_from and sys_to:
        txt = txt.replace(sys_from, sys_to, 1)
    elif src.get("replace_any_sys") and sys_to:
        sb_cur = _extract_sys_body(txt)
        if sb_cur and sb_cur != sys_to:
            txt = txt.replace(sb_cur, sys_to, 1)

    if src.get("unwrap_json_tr"):
        txt = _unwrap_json_tool_responses(
            txt,
            key=str(src.get("resp_json_key") or ""),
            pair_keys=src.get("resp_json_pair_keys"),
        )

    strip_tr_prefix = str(src.get("strip_tr_prefix") or "")
    if strip_tr_prefix and "<tool_response>" in txt:
        txt = txt.replace(f"<tool_response>\n{strip_tr_prefix}", "<tool_response>\n")
        txt = txt.replace(f"<tool_response>{strip_tr_prefix}", "<tool_response>")

    if role_rt is not None and "<tool_call>" in txt:
        p_sys = txt.find(_EOT_TAG_STR, 0, 49152)
        if p_sys >= 0:
            head_sys = txt[:p_sys + len(_EOT_TAG_STR)]
            body_rest = txt[p_sys + len(_EOT_TAG_STR):]
            txt = head_sys + _transduce_role_turns(body_rest, _EOT_TAG_STR, role_rt)
        else:
            txt = _transduce_role_turns(txt, _EOT_TAG_STR, role_rt)
    elif alias_pairs and "<tool_call>" in txt:
        for old_s, new_s in alias_pairs:
            if old_s in txt:
                txt = txt.replace(old_s, new_s)

    path_mode = src.get("path_mode")
    t_fmt = src.get("target_root_fmt")
    if path_mode and t_fmt and rk_c and "_" in rk_c:
        org, repo = rk_c.split("_", 1)
        tgt_root = f"/{t_fmt[0]}/{org}__{repo}{t_fmt[1]}"
        p_sys = txt.find(_EOT_TAG_STR, 0, 49152)
        head_sys = txt[:p_sys + len(_EOT_TAG_STR)] if p_sys >= 0 else ""
        body_rest = txt[p_sys + len(_EOT_TAG_STR):] if p_sys >= 0 else txt
        if path_mode == "const_root" and const_root_rx is not None:
            sub_pref = "/" + str(src.get("sub_root_dir") or "")
            if len(sub_pref) > 1 and sub_pref in body_rest:
                body_rest = const_root_rx.sub(tgt_root, body_rest)
                txt = head_sys + body_rest
        elif path_mode == "short_repo":
            short_pref = f"/{t_fmt[0]}/{repo}"
            if short_pref in body_rest:
                rx = short_rx_cache.get(short_pref) if short_rx_cache is not None else None
                if rx is None:
                    rx = re.compile(re.escape(short_pref) + _PATH_BOUND_TAIL)
                    if short_rx_cache is not None and len(short_rx_cache) < 2048:
                        short_rx_cache[short_pref] = rx
                body_rest = rx.sub(tgt_root, body_rest)
                txt = head_sys + body_rest

    return txt


class RankExtraPool:
    """Per-rank background `extra/` session reservoir & `InteriorSinkBOS` bin sampler (`0 B` `/dev/shm`)."""

    def __init__(
        self,
        sources: list,
        ctok,
        tagger,
        holdout_repo_keys: set,
        primary_res1_repos: set,
        rank: int = 0,
        world: int = 1,
        seed: int = 1337,
        max_docs: int = 448,
        overlap_keep_prob: float = 0.25,
        use_pdlw: bool = False,
        primary_prompt_fps: set = None,
        stride_offset: int = 0,
        argdense_alpha: float = 0.02,
        argdense_gamma: float = 2.0,
    ):
        self.sources = list(sources)
        self.ctok = ctok
        self.tagger = tagger
        self.use_pdlw = bool(use_pdlw)
        self.primary_prompt_fps = set(primary_prompt_fps) if primary_prompt_fps else set()
        self.stride_offset = int(stride_offset)
        self.argdense_alpha = float(argdense_alpha)
        self.argdense_gamma = float(argdense_gamma)
        self.holdout_repo_keys = (
            {str(r) for r in holdout_repo_keys if r}
            | {canon_repo_key(r) for r in holdout_repo_keys if r}
        )
        self.holdout_repo_keys.discard("")
        self.primary_res1_repos = (
            {str(r) for r in primary_res1_repos if r}
            | {canon_repo_key(r) for r in primary_res1_repos if r}
        )
        self.primary_res1_repos.discard("")
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.max_docs = max(32, int(max_docs))
        self.overlap_keep_u8 = int(round(max(0.0, min(1.0, float(overlap_keep_prob))) * 256.0))
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)

        self._alias_pairs = {}
        self._role_rts = {}
        self._const_root_rxs = {}
        self._tgt_tool_pats = {}
        for src in self.sources:
            sname = src["name"]
            amap = src.get("alias_map") or {}
            pairs = []
            for old_t, new_t in amap.items():
                pairs.append((f'"name": "{old_t}", "arguments": {{', f'"name": "{new_t}", "arguments": {{'))
                pairs.append((f'"name":"{old_t}","arguments":{{', f'"name": "{new_t}", "arguments": {{'))
            self._alias_pairs[sname] = tuple(pairs)
            self._role_rts[sname] = _compile_role_runtime(src.get("role_trans"))
            t_tools = src.get("target_tools") or []
            if t_tools and (src.get("role_trans") is not None or amap):
                pats = []
                for tt in t_tools:
                    tt_b = str(tt).encode("utf-8")
                    pats.append(b'"name": "' + tt_b + b'"')
                    pats.append(b'"name":"' + tt_b + b'"')
                self._tgt_tool_pats[sname] = tuple(pats)
            else:
                self._tgt_tool_pats[sname] = ()
            if src.get("path_mode") == "const_root" and src.get("sub_root_dir"):
                sub_pref = "/" + str(src["sub_root_dir"])
                self._const_root_rxs[sname] = re.compile(re.escape(sub_pref) + _PATH_BOUND_TAIL)
            else:
                self._const_root_rxs[sname] = None

        shards = []
        for src in self.sources:
            offs = list(src.get("member_offsets") or [0])
            reps = max(1, int(round(src["weight"] * 4.0)))
            for r_i in range(reps):
                off = offs[(r_i + self.rank) % len(offs)]
                shards.append((src, int(off)))
        rng_pl = np.random.default_rng((self.seed, 55109, self.rank))
        if len(shards) > 1:
            perm = rng_pl.permutation(len(shards))
            rot = self.rank % len(perm)
            perm = np.concatenate([perm[rot:], perm[:rot]])
            shards = [shards[int(i)] for i in perm]
        self._playlist = shards

        self._lock = threading.Lock()
        self._docs = []
        self._stop_evt = threading.Event()
        self._proc_holders = []
        self.accepted_docs = 0
        self.sampled_bins = 0
        self.novel_repo_docs = 0
        self._thr = None
        if self._playlist:
            self._thr = threading.Thread(target=self._fill_loop, daemon=True)
            self._thr.start()

    def set_member(self, stride_offset: int, argdense_alpha: float = None, argdense_gamma: float = None):
        with self._lock:
            self.stride_offset = int(stride_offset)
            if argdense_alpha is not None:
                self.argdense_alpha = float(argdense_alpha)
            if argdense_gamma is not None:
                self.argdense_gamma = float(argdense_gamma)

    def stats_dict(self) -> dict:
        with self._lock:
            res_n = len(self._docs)
        return {
            "reservoir_docs": int(res_n),
            "accepted_docs": int(self.accepted_docs),
            "novel_repo_docs": int(self.novel_repo_docs),
            "sampled_bins": int(self.sampled_bins),
        }

    def stop(self):
        self._stop_evt.set()
        for holder in list(self._proc_holders):
            proc = holder[0]
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                except Exception:
                    pass
        if self._thr is not None:
            self._thr.join(timeout=2.5)
            self._thr = None

    def _accept_or_park(self, item) -> bool:
        while not self._stop_evt.is_set():
            with self._lock:
                if len(self._docs) < self.max_docs:
                    self._docs.append(item)
                    return True
                evict_idx = -1
                max_u = 0
                for i, d in enumerate(self._docs):
                    if d[3] > max_u:
                        max_u = d[3]
                        evict_idx = i
                if evict_idx >= 0:
                    self._docs[evict_idx] = item
                    return True
            time.sleep(0.04)
        return False

    def _fill_loop(self):
        pl_idx = 0
        n_pl = len(self._playlist)
        if n_pl == 0:
            return
        open_streams = {}
        short_rx_cache = {}

        def _open_shard_stream(src_d: dict, off0: int, pass_idx: int = 0):
            holder = [None]
            self._proc_holders.append(holder)
            gen = _iter_gzip_lines_from_offset(src_d["gz_path"], int(off0), self._stop_evt, holder)
            return [gen, holder, 0, int(pass_idx)]

        try:
            while not self._stop_evt.is_set():
                src, start_off = self._playlist[pl_idx % n_pl]
                pl_idx += 1
                sname = src["name"]
                s_key = (sname, int(start_off))
                st_entry = open_streams.get(s_key)
                if st_entry is None:
                    st_entry = _open_shard_stream(src, start_off, 0)
                    open_streams[s_key] = st_entry

                req_res1 = bool(src.get("require_res1", True))
                single_member = len(src.get("member_offsets") or [0]) <= 1
                sorted_single = single_member and (float(src.get("lang_ent", 1.0)) < 0.60)
                if sorted_single:
                    gz_b = max(0, int(src.get("gz_bytes", 0)))
                    stride = max(3, min(8, int(round(float(gz_b) / float(80 << 20))))) if gz_b > 0 else 4
                else:
                    stride = 1
                alias_pairs = self._alias_pairs.get(sname, ())
                role_rt = self._role_rts.get(sname)
                const_root_rx = self._const_root_rxs.get(sname)
                mask_empty = bool(src.get("mask_empty_args", False))
                tier = int(src.get("tier", 1))
                ctrl_id = int(src["ctrl_id"])
                accepted_from_shard = 0
                gen = st_entry[0]

                while not self._stop_evt.is_set():
                    try:
                        ln = next(gen)
                    except StopIteration:
                        try:
                            gen.close()
                        except Exception:
                            pass
                        st_entry = _open_shard_stream(src, 0, st_entry[3] + 1)
                        open_streams[s_key] = st_entry
                        break

                    raw_line_idx = st_entry[2]
                    st_entry[2] = raw_line_idx + 1

                    if single_member and self.world > 1 and ((raw_line_idx % self.world) != self.rank):
                        continue
                    if stride > 1 and (((raw_line_idx // self.world) % stride) != ((st_entry[3] + self.stride_offset) % stride)):
                        continue

                    n_b = len(ln)
                    if n_b < 256 or n_b > 380000:
                        continue
                    head_b = ln[:640] if n_b <= 1280 else (ln[:640] + b"\n" + ln[-640:])

                    if req_res1 and not any(p in head_b for p in _RES1_PATTERNS):
                        continue

                    m_rk = _REPO_BYTES_RE.search(head_b)
                    rk_fast = ""
                    is_novel = True
                    if m_rk:
                        try:
                            rk_fast = m_rk.group(1).decode("utf-8", errors="replace")
                        except Exception:
                            rk_fast = ""
                        rk_c = canon_repo_key(rk_fast)
                        if (rk_fast and rk_fast in self.holdout_repo_keys) or (rk_c and rk_c in self.holdout_repo_keys):
                            continue
                        if (rk_fast and rk_fast in self.primary_res1_repos) or (rk_c and rk_c in self.primary_res1_repos):
                            is_novel = False
                            if tier >= 2 and (zlib.crc32(head_b[:96]) & 0xFF) >= self.overlap_keep_u8:
                                continue

                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue

                    rk = str(obj.get("repo_key") or obj.get("repo") or rk_fast or "")
                    rk_c = canon_repo_key(rk)
                    if (rk and rk in self.holdout_repo_keys) or (rk_c and rk_c in self.holdout_repo_keys):
                        continue
                    if req_res1 and obj.get("resolved") not in (1, True):
                        continue
                    if not m_rk and ((rk and rk in self.primary_res1_repos) or (rk_c and rk_c in self.primary_res1_repos)):
                        is_novel = False
                        if tier >= 2 and (zlib.crc32(rk.encode("utf-8") + head_b[:48]) & 0xFF) >= self.overlap_keep_u8:
                            continue

                    txt = obj.get("text")
                    if not isinstance(txt, str) or len(txt) < 128:
                        continue
                    if self.primary_prompt_fps:
                        ufp = _extract_first_user_fp(txt)
                        if ufp and ufp in self.primary_prompt_fps:
                            continue

                    txt = normalize_extra_session_text(
                        txt,
                        rk_c=rk_c,
                        src=src,
                        alias_pairs=alias_pairs,
                        role_rt=role_rt,
                        const_root_rx=const_root_rx,
                        short_rx_cache=short_rx_cache,
                    )

                    body_u16 = self.ctok.encode_to_u16(txt)
                    n_body = len(body_u16)
                    if n_body < 32:
                        continue
                    ids_u16 = np.empty(n_body + 1, dtype=np.uint16)
                    ids_u16[:-1] = body_u16
                    ids_u16[-1] = np.uint16(self.eos_id)
                    cats_u8 = np.zeros(n_body + 1, dtype=np.uint8)
                    c_body = self.tagger.tag_session_slice(body_u16, 0, n_body)

                    # `EmptyArgsMask` + `OffPolicyToolMask` + verbatim `<tool_call>` anti-loop `k >= 3` (`cat = 10` -> `0.0` weight):
                    # masks zero-arg stubs, unmapped search `<tool_call>` spans, and stuck >=3x verbatim repeat loops while preserving `<tool_response>` context.
                    eot_id = self.tagger.eot_id
                    tgt_pats = self._tgt_tool_pats.get(sname, ())
                    tc_m = (c_body == 5) | (c_body == 6) | (c_body == 7)
                    if tc_m.any():
                        padded = np.empty(n_body + 2, dtype=bool)
                        padded[0] = False
                        padded[1:-1] = tc_m
                        padded[-1] = False
                        edges = np.flatnonzero(padded[1:] != padded[:-1])
                        pb = self.tagger.pb
                        tc_rep_cnt = {}
                        for r_i in range(0, len(edges), 2):
                            r_lo = int(edges[r_i])
                            r_hi = int(edges[r_i + 1])
                            should_mask = False
                            span_len = r_hi - r_lo
                            if span_len <= 256:
                                raw_tc = b"".join(map(pb.__getitem__, body_u16[r_lo:r_hi].tolist()))
                                tc_key = zlib.crc32(raw_tc) ^ (len(raw_tc) << 32)
                            else:
                                raw_tc_head = b"".join(map(pb.__getitem__, body_u16[r_lo : r_lo + 96].tolist()))
                                raw_tc_tail = b"".join(map(pb.__getitem__, body_u16[r_hi - 64 : r_hi].tolist()))
                                raw_tc = raw_tc_head
                                tc_key = zlib.crc32(raw_tc_head) ^ (zlib.crc32(raw_tc_tail) << 32) ^ (span_len << 48)
                            rep_n = tc_rep_cnt.get(tc_key, 0) + 1
                            tc_rep_cnt[tc_key] = rep_n
                            if rep_n >= 3:
                                should_mask = True
                            elif mask_empty and span_len <= 96 and _EMPTY_ARGS_BYTES_RE.search(raw_tc) is not None:
                                should_mask = True
                            elif tgt_pats and not any(tp in raw_tc for tp in tgt_pats):
                                should_mask = True
                            if should_mask:
                                c_body[r_lo:r_hi] = 10
                                if eot_id is not None:
                                    tail_hi = min(n_body, r_hi + 4)
                                    for k_t in range(r_hi, tail_hi):
                                        if int(body_u16[k_t]) == int(eot_id):
                                            c_body[r_hi : k_t + 1] = 10
                                            break

                    c_body[c_body == 1] = 10
                    if self.use_pdlw:
                        c_body[c_body == 5] = 11
                        if tier >= 2:
                            if eot_id is not None:
                                c_body[(c_body == 4) & (body_u16 != int(eot_id))] = 10
                            else:
                                c_body[c_body == 4] = 10
                            c_body[c_body == 6] = 13
                        else:
                            if eot_id is not None:
                                c_body[(c_body == 4) & (body_u16 != int(eot_id))] = 11
                            else:
                                c_body[c_body == 4] = 11
                            c_body[c_body == 6] = 12
                    else:
                        if tier >= 2:
                            if eot_id is not None:
                                c_body[(c_body == 4) & (body_u16 != int(eot_id))] = 10
                            else:
                                c_body[c_body == 4] = 10

                    cats_u8[:-1] = c_body

                    if not self._accept_or_park([ids_u16, cats_u8, ctrl_id, 0]):
                        return
                    self.accepted_docs += 1
                    if is_novel:
                        self.novel_repo_docs += 1
                    accepted_from_shard += 1
                    if accepted_from_shard >= 48:
                        break
        finally:
            for st_entry in open_streams.values():
                try:
                    st_entry[0].close()
                except Exception:
                    pass

    def sample_bin(
        self,
        T: int,
        rng: np.random.Generator,
        orphan_prefix: int = 4096,
        interior_sink_bos: bool = True,
        ctx_warmup: int = 128,
    ):
        """Assembles one `T`-token packed bin from the rank's `extra/` reservoir, or returns `None` if warming up."""
        with self._lock:
            n_avail = len(self._docs)
            if n_avail < 8:
                return None
            cands = [i for i in range(n_avail) if self._docs[i][3] == 0]
            if not cands:
                i0 = int(rng.integers(0, n_avail))
            else:
                i0 = int(cands[int(rng.integers(0, len(cands)))])
            picked = []
            d0 = self._docs[i0]
            d0[3] += 1
            picked.append((d0[0], d0[1], d0[2]))
            used_est = len(d0[0])
            tries = 0
            while used_est + 256 < T and tries < 4 and n_avail > 1:
                tries += 1
                ik = int(rng.integers(0, n_avail))
                dk = self._docs[ik]
                if used_est + len(dk[0]) <= T:
                    dk[3] += 1
                    picked.append((dk[0], dk[1], dk[2]))
                    used_est += len(dk[0])

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        corp_pos = np.full(T, -1, dtype=np.int64)
        seg_starts = []
        seg_ends = []
        seg_rids = []
        pos = 0
        warm = min(max(1, int(ctx_warmup)), 1024, max(1, T // 8))

        for toks_u16, cats_u8, ctrl_id, _ in [(p[0], p[1], p[2], 0) for p in picked]:
            n_tok = len(toks_u16)
            rem_bin = T - pos
            if rem_bin < 16 or n_tok < 8:
                break
            if n_tok <= rem_bin:
                L = n_tok
                ids[pos:pos + L] = toks_u16
                ids[pos] = int(ctrl_id)
                elig_tgt[pos] = False
                if L > 1:
                    elig_tgt[pos + 1:pos + L] = True
                    cats[pos + 1:pos + L] = cats_u8[1:L]
                seg_starts.append(pos)
                seg_ends.append(pos + L)
                seg_rids.append(-1)
                pos += L
            else:
                T_slice = (rem_bin - 1) if interior_sink_bos else rem_bin
                S = max(1, T_slice // 2)
                n_win = max(1, (n_tok - T_slice + S - 1) // S + 1)
                if n_win <= 1 or self.argdense_alpha < 0.0:
                    w = int(rng.integers(0, n_win))
                else:
                    sf_cand = min(warm, max(1, T_slice // 4))
                    is_arg_arr = (cats_u8 == 6) | (cats_u8 == 7) | (cats_u8 == 9) | (cats_u8 == 12) | (cats_u8 == 13)
                    arg_cs = np.empty(n_tok + 1, dtype=np.int32)
                    arg_cs[0] = 0
                    np.cumsum(is_arg_arr, dtype=np.int32, out=arg_cs[1:])
                    cnts = []
                    tot_c = 0
                    for w_c in range(n_win):
                        if w_c == 0:
                            sc_lo, sc_hi = min(1, n_tok), min(rem_bin, n_tok)
                        else:
                            lo_c = (n_tok - T_slice) if (w_c == n_win - 1) else min(w_c * S, n_tok - T_slice)
                            sc_lo = min(n_tok, lo_c + sf_cand)
                            sc_hi = min(n_tok, lo_c + T_slice)
                        c_i = max(0, int(arg_cs[sc_hi] - arg_cs[sc_lo]))
                        cnts.append(c_i)
                        tot_c += c_i
                    if tot_c <= 0:
                        w = int(rng.integers(0, n_win))
                    else:
                        g_pow = max(0.25, float(self.argdense_gamma))
                        pows = [(float(c_i) ** g_pow) if c_i > 0 else 0.0 for c_i in cnts]
                        tot_p = sum(pows)
                        mean_p = tot_p / float(n_win)
                        floor_w = max(0.0, float(self.argdense_alpha)) * mean_p
                        tot_w = tot_p + float(n_win) * floor_w
                        u_tgt = float(rng.random()) * tot_w
                        acc = 0.0
                        w = n_win - 1
                        for w_c, p_i in enumerate(pows):
                            acc += p_i + floor_w
                            if acc >= u_tgt:
                                w = w_c
                                break
                if w == 0:
                    L = rem_bin
                    ids[pos:pos + L] = toks_u16[:L]
                    ids[pos] = int(ctrl_id)
                    elig_tgt[pos] = False
                    if L > 1:
                        elig_tgt[pos + 1:pos + L] = True
                        cats[pos + 1:pos + L] = cats_u8[1:L]
                    seg_starts.append(pos)
                    seg_ends.append(pos + L)
                    seg_rids.append(-1)
                    pos += L
                else:
                    lo = (n_tok - T_slice) if (w == n_win - 1) else min(w * S, n_tok - T_slice)
                    sf = min(warm, max(1, T_slice // 4))
                    if interior_sink_bos:
                        ids[pos] = int(ctrl_id)
                        ids[pos + 1:pos + 1 + T_slice] = toks_u16[lo:lo + T_slice]
                        elig_tgt[pos] = False
                        if sf < T_slice:
                            elig_tgt[pos + 1 + sf:pos + 1 + T_slice] = True
                            c_sl = cats_u8[lo + sf:lo + T_slice].copy()
                            if orphan_prefix > 0 and sf > 0:
                                op_end = min(len(c_sl), int(orphan_prefix))
                                sub = c_sl[:op_end]
                                sub[sub == 7] = 9
                            cats[pos + 1 + sf:pos + 1 + T_slice] = c_sl
                        L = 1 + T_slice
                    else:
                        L = rem_bin
                        ids[pos:pos + L] = toks_u16[lo:lo + L]
                        if sf < L:
                            elig_tgt[pos + sf:pos + L] = True
                            c_sl = cats_u8[lo + sf:lo + L].copy()
                            if orphan_prefix > 0 and sf > 0:
                                op_end = min(len(c_sl), int(orphan_prefix))
                                sub = c_sl[:op_end]
                                sub[sub == 7] = 9
                            cats[pos + sf:pos + L] = c_sl
                    seg_starts.append(pos)
                    seg_ends.append(pos + L)
                    seg_rids.append(-1)
                    pos += L
                break

        if pos == 0:
            return None
        PL._pad_tail_2048(ids, pos, T, self.eos_id)
        self.sampled_bins += 1
        return (
            ids,
            cats,
            elig_tgt,
            corp_pos,
            np.asarray(seg_starts, dtype=np.int32),
            np.asarray(seg_ends, dtype=np.int32),
            np.asarray(seg_rids, dtype=np.int32),
        )
