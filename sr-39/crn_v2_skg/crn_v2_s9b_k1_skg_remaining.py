#!/usr/bin/env python3
"""
Paired 3-seed 9-source NATURAL-PROPORTION unseen-repo CRN for Dynamic Target-Schema Key-Value & Non-SWE Tagger Gating (`D-SKG`, 0 `/data/dev` reads, 0 hardcoded strings, 0 `train.py` edits).

Natural proportions matching `v1_130m`:
  ~30% exact-schema SWE (`train + b2`), ~64% foreign-schema SWE (`c4, c8, c1, c2, c6`), ~6% non-SWE (`d1, d2`).

Arms:
  - `C0_v1_ctrl`     : Exact `v1_130m` `ToolArgsTokenTagger`
  - `S1_nonswe_only` : Demote `d1, d2` (`src_key_rate < 0.15`) `<tool_call>`s -> `cat 3` only
  - `S2_swe_skg_c4`  : Dynamic SWE foreign shell + foreign KV metadata gating (`cat 4`) only (`d1, d2` untouched)
  - `S3_full_skg_c4` : BOTH non-SWE `d1, d2` -> `cat 3` AND dynamic SWE foreign shell + foreign KV metadata gating -> `cat 4`
  - `S4_full_skg_c3` : BOTH non-SWE `d1, d2` -> `cat 3` AND dynamic SWE foreign shell + foreign KV metadata gating -> `cat 3`
"""
import gzip
import json
import math
import os
import re
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/mainline/v1_130m")
import cuda_kernels as CK
import data_prep as DP
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR

_IDENT_BYTE_RE = re.compile(rb"[A-Za-z_]")
_TC_NAME_SPAN_B = re.compile(rb'<tool_call>\s*\{\s*("name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:)')
_TOOL_PARSE_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _skip_json_value(buf: bytes, i: int, hi: int) -> int:
    while i < hi and buf[i] in (0x20, 0x09, 0x0A, 0x0D):
        i += 1
    if i >= hi:
        return hi
    b = buf[i]
    if b == 0x22:
        i += 1
        while i < hi:
            c = buf[i]
            if c == 0x5C:
                i += 2
                continue
            if c == 0x22:
                return i + 1
            i += 1
        return hi
    if b in (0x7B, 0x5B):
        depth = 1
        i += 1
        while i < hi and depth > 0:
            c = buf[i]
            if c == 0x22:
                i += 1
                while i < hi:
                    cc = buf[i]
                    if cc == 0x5C:
                        i += 2
                        continue
                    if cc == 0x22:
                        i += 1
                        break
                    i += 1
                continue
            elif c in (0x7B, 0x5B):
                depth += 1
            elif c in (0x7D, 0x5D):
                depth -= 1
            i += 1
        return i
    while i < hi and buf[i] not in (0x2C, 0x7D, 0x5D, 0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i


def _iter_top_level_json_kv_spans(buf: bytes, lo: int, hi: int):
    """Yields `(key_lo, key_hi, val_lo, val_hi, key_bytes, is_str_val)` for top-level JSON keys (`depth == 1`) in `buf[lo:hi]`."""
    i = lo
    while i < hi and buf[i] != 0x7B:
        i += 1
    if i >= hi:
        return
    i += 1
    last_sep = -1
    while i < hi:
        while i < hi and buf[i] in (0x20, 0x09, 0x0A, 0x0D):
            i += 1
        if i >= hi or buf[i] == 0x7D:
            break
        if buf[i] == 0x2C:
            last_sep = i
            i += 1
            continue
        if buf[i] != 0x22:
            i += 1
            continue
        s_q = i
        i += 1
        while i < hi:
            c = buf[i]
            if c == 0x5C:
                i += 2
                continue
            if c == 0x22:
                break
            i += 1
        e_q = i
        key_b = buf[s_q + 1 : e_q]
        i += 1
        while i < hi and buf[i] in (0x20, 0x09, 0x0A, 0x0D):
            i += 1
        if i >= hi or buf[i] != 0x3A:
            continue
        colon_end = i + 1
        v_lo = colon_end
        while v_lo < hi and buf[v_lo] in (0x20, 0x09, 0x0A, 0x0D):
            v_lo += 1
        is_str = (v_lo < hi and buf[v_lo] == 0x22)
        v_hi = _skip_json_value(buf, v_lo, hi)
        k_lo = last_sep if last_sep >= lo else s_q
        yield k_lo, colon_end, v_lo, v_hi, key_b, is_str
        last_sep = -1
        i = v_hi


def discover_target_schema(src_toks, offs, src_dec, sample_sessions: int = 512):
    tools_b: set[bytes] = set()
    keys_b: set[bytes] = set()
    keys_s: set[str] = set()
    for i in range(min(int(sample_sessions), len(offs))):
        body, _, _ = src_dec.decode_body(src_toks, int(offs[i, 0]), int(offs[i, 1]))
        if "<tool_call>" not in body:
            continue
        for m in _TOOL_PARSE_RE.finditer(body):
            try:
                obj = json.loads(m.group(1))
                t = obj.get("name")
                a = obj.get("arguments")
                if isinstance(t, str) and t:
                    tools_b.add(t.encode("utf-8"))
                if isinstance(a, str):
                    a = json.loads(a)
                if isinstance(a, dict):
                    for k in a.keys():
                        if isinstance(k, str) and k:
                            keys_b.add(k.encode("utf-8"))
                            keys_s.add(k)
            except Exception:
                continue
    return frozenset(tools_b), frozenset(keys_b), frozenset(keys_s)


def measure_gz_target_key_rate(gz_path: str, valid_keys_s: frozenset[str], sample_lines: int = 48) -> float:
    n_tc = 0
    n_hit = 0
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for idx, ln in enumerate(f):
            if idx >= sample_lines:
                break
            try:
                txt = json.loads(ln).get("text") or ""
            except Exception:
                continue
            for m in _TOOL_PARSE_RE.finditer(txt):
                n_tc += 1
                try:
                    obj = json.loads(m.group(1))
                    a = obj.get("arguments", {})
                    if isinstance(a, str):
                        a = json.loads(a)
                    if isinstance(a, dict) and any(k in valid_keys_s for k in a.keys()):
                        n_hit += 1
                except Exception:
                    continue
    return (n_hit / n_tc) if n_tc > 0 else 0.0


def tag_skg(
    tagger: DP.ToolArgsTokenTagger,
    ids_no_eos: np.ndarray,
    c_lo: int,
    c_hi: int,
    is_swe_src: bool,
    use_nonswe_gate: bool,
    use_swe_skg: bool,
    valid_tools_b: frozenset[bytes],
    valid_keys_b: frozenset[bytes],
    nonswe_cat: int = 3,
    f_swe_cat: int = 3,
    swe_mode: str = "full_kv",
) -> np.ndarray:
    if (is_swe_src and not use_swe_skg) or ((not is_swe_src) and not use_nonswe_gate):
        return tagger.tag_session_slice(ids_no_eos, c_lo, c_hi)

    out_len = max(0, c_hi - c_lo)
    if out_len == 0:
        return np.zeros(0, dtype=np.uint8)
    n_ids = len(ids_no_eos)
    if not tagger.enabled or n_ids == 0:
        return np.full(out_len, 6, dtype=np.uint8)

    sh_positions = np.flatnonzero(ids_no_eos == tagger.sh_id)
    eots = np.flatnonzero(ids_no_eos == tagger.eot_id)
    if len(sh_positions) == 0:
        return np.full(out_len, 6, dtype=np.uint8)

    full_len = max(n_ids, c_hi)
    full_cat = np.zeros(full_len, dtype=np.uint8)
    pb = tagger.pb
    pb_lens = tagger.pb_lens
    eh = tagger.eh_id
    eot_ptr = 0

    for p in sh_positions:
        p = int(p)
        if p >= n_ids:
            break
        if tagger._match_role(ids_no_eos, p, tagger.asst_ids, eh):
            c_start = p + 2 + len(tagger.asst_ids)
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
                    mt = DP.THINK_B.match(b_raw, pos)
                    pos = mt.end() if mt else len(b_raw)

                body_cat = loc_cat[: len(body_ids)]
                is_think = valid_tok & (last_b < pos)
                body_cat[is_think] = 3

                is_sc = valid_tok & (last_b >= pos)
                if not is_swe_src:
                    tc_spans = [(m.start(), m.end()) for m in DP.TOOL_B.finditer(b_raw, pos)]
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = nonswe_cat
                else:
                    tc_spans = []
                    fhead_spans = []
                    arg_spans = []
                    fdemote_spans = []
                    for m in DP.TOOL_B.finditer(b_raw, pos):
                        ts, te = m.start(), m.end()
                        mn = _TC_NAME_SPAN_B.match(b_raw, ts, te)
                        t_b = mn.group(2) if mn is not None else b""
                        ma = DP.ARGS_B.match(b_raw, ts, te)
                        if t_b in valid_tools_b:
                            tc_spans.append((ts, te))
                            if ma is not None:
                                arg_spans.append((ma.start(1), ma.end(1)))
                        else:
                            fhead_spans.append((ts, te))
                            if ma is not None:
                                as0, ae0 = ma.start(1), ma.end(1)
                                arg_spans.append((as0, ae0))
                                if swe_mode == "fhead_only":
                                    pass
                                else:
                                    kvs = list(_iter_top_level_json_kv_spans(b_raw, as0, ae0))
                                    has_any_valid_key = any(kb in valid_keys_b for (_, _, _, _, kb, _) in kvs)
                                    if swe_mode == "fkey_only":
                                        for klo, khi, vlo, vhi, kb, _ in kvs:
                                            if kb not in valid_keys_b:
                                                fdemote_spans.append((klo, khi))
                                    elif swe_mode == "fkey_nonstr":
                                        for klo, khi, vlo, vhi, kb, is_str in kvs:
                                            if kb not in valid_keys_b:
                                                if is_str:
                                                    fdemote_spans.append((klo, khi))
                                                else:
                                                    fdemote_spans.append((klo, vhi))
                                    else:
                                        if not kvs:
                                            fdemote_spans.append((as0, ae0))
                                        elif has_any_valid_key:
                                            for klo, khi, vlo, vhi, kb, _ in kvs:
                                                if kb not in valid_keys_b:
                                                    fdemote_spans.append((klo, vhi))
                                        else:
                                            for klo, khi, vlo, vhi, kb, is_str in kvs:
                                                if is_str:
                                                    fdemote_spans.append((klo, khi))
                                                else:
                                                    fdemote_spans.append((klo, vhi))

                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if fhead_spans:
                        hs_arr = np.array([x[0] for x in fhead_spans], dtype=np.int64)
                        he_arr = np.array([x[1] for x in fhead_spans], dtype=np.int64)
                        jh = np.searchsorted(hs_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jh >= 0) & (last_b < he_arr[np.clip(jh, 0, None)])] = f_swe_cat
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
                    if fdemote_spans:
                        ks_arr = np.array([x[0] for x in fdemote_spans], dtype=np.int64)
                        ke_arr = np.array([x[1] for x in fdemote_spans], dtype=np.int64)
                        jk = np.searchsorted(ks_arr, last_b, side="right") - 1
                        tok_start = ends - lens
                        kl = np.clip(jk, 0, None)
                        is_fk = is_sc & (jk >= 0) & (tok_start < ke_arr[kl]) & (last_b >= ks_arr[kl])
                        jk2 = np.searchsorted(ks_arr, tok_start, side="left")
                        kl2 = np.clip(jk2, 0, len(ks_arr) - 1)
                        is_fk = is_fk | (is_sc & (jk2 < len(ks_arr)) & (last_b >= ks_arr[kl2]) & (tok_start < ke_arr[kl2]))
                        body_cat[is_fk] = f_swe_cat

            full_cat[c_start : q + 1] = loc_cat

        elif tagger._match_role(ids_no_eos, p, tagger.user_ids, eh):
            c_start = p + 2 + len(tagger.user_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start : q + 1] = 2

        elif tagger._match_role(ids_no_eos, p, tagger.sys_ids, eh):
            c_start = p + 2 + len(tagger.sys_ids)
            while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                eot_ptr += 1
            q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
            if q >= c_start:
                full_cat[c_start : q + 1] = 1

    if not is_swe_src:
        return full_cat[c_lo:c_hi].copy()

    arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) > 0 and n_ids >= 2:
        ids64 = np.asarray(ids_no_eos, dtype=np.int64)
        canon_ids = tagger.canon_lut[ids64]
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
            if len(valid_qc) > 0:
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True

        cat_slice = full_cat[:n_ids]
        cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

    return full_cat[c_lo:c_hi].copy()


def _encode_gz_subset(gz_path: str, ctok, bos_id: int, eos_id: int, eot_id: int, target_toks: int, ban_repos=None):
    out = []
    tot = 0
    bos_len = len(DP.BOS_LITERAL)
    sh_lit = "<|start_header_id|>"
    with gzip.open(gz_path, "rb") as f:
        for idx, ln in enumerate(f):
            if tot >= target_toks or idx >= 900:
                break
            rec = json.loads(ln)
            txt = rec.get("text") or ""
            if "<tool_call>" not in txt:
                continue
            if ban_repos:
                rk = rec.get("repo_key") or rec.get("repo") or ""
                if rk in ban_repos or any(vr in txt[:5000] for vr in ban_repos if isinstance(vr, str) and len(vr) > 3):
                    continue
            body = txt[bos_len:] if txt.startswith(DP.BOS_LITERAL) else txt
            tc_b = body.find("<tool_call>")
            if tc_b < 0:
                continue
            s_char = max(0, tc_b - 1400)
            if s_char > 0:
                sh_pos = body.find(sh_lit, s_char)
                s_char = sh_pos if (0 <= sh_pos < tc_b) else body.rfind(sh_lit, 0, tc_b)
                if s_char < 0:
                    s_char = 0
            e_char = min(len(body), tc_b + 3800)
            sub_body = body[s_char:e_char]
            ids = ctok.encode_to_numpy(sub_body)
            if len(ids) > 1050:
                ids = ids[:1050]
            eots = np.flatnonzero(ids == eot_id)
            if len(eots) >= 1:
                ids = ids[: int(eots[-1]) + 1]
            if len(ids) < 64:
                continue
            arr = np.empty(len(ids) + 2, dtype=np.uint16)
            arr[0] = bos_id
            arr[1:-1] = ids
            arr[-1] = eos_id
            out.append(arr)
            tot += len(arr)
    return out


def main():
    torch.set_num_threads(2)
    T = 256
    B = 2
    N_loc = B * T
    mtp_cap_micro = max(8, int(round(N_loc * (1536.0 / 65536.0))))
    device = torch.device("cpu")

    offs = np.load("/data/train/offsets.npy")
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(int(offs[-1, 1]),))
    src_dec = DP.SourceDecoder("/data/tokenizer/tokenizer.json")
    valid_tools_b, valid_keys_b, valid_keys_s = discover_target_schema(src_toks, offs, src_dec, sample_sessions=512)

    ctok = DP.fit_copy_tokenizer(
        src_toks, offs, src_dec,
        target_vocab=4096, fit_docs=100, seed=0, slice_toks=1024, max_mb=3.5, tc_frac=0.10, extra_gz_paths=[],
    )
    tagger = DP.ToolArgsTokenTagger(ctok)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    eot_id = int(ctok.token_to_id("<|eot_id|>"))
    phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
    phi_lut_cpu = torch.from_numpy(phi_arr).to(dtype=torch.long)

    prim_train_toks = []
    prim_tok_cnt = 0
    val_toks, val_cats = [], []
    seen_tr_repos, seen_va_repos = set(), set()

    with gzip.open("/data/train/sessions.jsonl.gz", "rb") as f:
        for idx, ln in enumerate(f):
            if prim_tok_cnt >= 3500 and len(val_toks) >= 42:
                break
            if idx >= 1800:
                break
            rec = json.loads(ln)
            rk = rec.get("repo_key") or rec.get("repo") or f"unk_{idx}"
            res = rec.get("resolved", 1)
            lo, hi = int(offs[idx, 0]), int(offs[idx, 1])
            hi_cap = min(hi, lo + 2400)
            body, _, _ = src_dec.decode_body(src_toks, lo, hi_cap)
            ids = ctok.encode_to_numpy(body)
            eots = np.flatnonzero(ids == eot_id)
            if len(eots) < 2:
                continue
            ids = ids[: int(eots[-1]) + 1]
            arr = np.empty(len(ids) + 2, dtype=np.uint16)
            arr[0] = bos_id
            arr[1:-1] = ids
            arr[-1] = eos_id
            cats = tagger.tag_session_slice(arr[:-1].astype(np.int64), 0, len(arr))
            if not np.any((cats == 6) | (cats == 7)):
                continue

            is_val_cand = (res == 1) and (sum(ord(c) for c in str(rk)) % 5 == 0)
            if is_val_cand and rk not in seen_tr_repos and len(val_toks) < 42:
                seen_va_repos.add(rk)
                val_toks.append(arr)
                val_cats.append(cats)
            elif not is_val_cand and rk not in seen_va_repos and prim_tok_cnt < 3500:
                seen_tr_repos.add(rk)
                prim_train_toks.append(arr)
                prim_tok_cnt += len(arr)

    print(f"[split] prim_tok_cnt={prim_tok_cnt:,} | val_docs={len(val_toks)} | val_repos={len(seen_va_repos)}", flush=True)
    assert len(val_toks) >= 30, f"Too few val docs: {len(val_toks)}"

    assert len(seen_tr_repos & seen_va_repos) == 0, "Repo leakage!"

    # Natural proportions matching v1_130m (~30% exact SWE, ~64% foreign-schema SWE, ~6% non-SWE):
    subset_specs = [
        ("b2", "/data/train/extra/b2/sessions.jsonl.gz", 15000, seen_va_repos),
        ("c4", "/data/train/extra/c4/sessions.jsonl.gz", 12000, seen_va_repos),
        ("c8", "/data/train/extra/c8/sessions.jsonl.gz", 12000, seen_va_repos),
        ("c1", "/data/train/extra/c1/sessions.jsonl.gz", 7000, seen_va_repos),
        ("c2", "/data/train/extra/c2/sessions.jsonl.gz", 5000, seen_va_repos),
        ("c6", "/data/train/extra/c6/sessions.jsonl.gz", 5000, seen_va_repos),
        ("d1", "/data/train/extra/d1/sessions.jsonl.gz", 2200, None),
        ("d2", "/data/train/extra/d2/sessions.jsonl.gz", 1600, None),
    ]
    tr_toks = list(prim_train_toks)
    doc_is_swe = [True] * len(prim_train_toks)
    rate_msg = ["train=1.00(SWE)"]
    for sname, gz_p, t_toks, brep in subset_specs:
        k_rate = measure_gz_target_key_rate(gz_p, valid_keys_s, sample_lines=48)
        is_swe = bool(k_rate >= 0.15)
        docs = _encode_gz_subset(gz_p, ctok, bos_id, eos_id, eot_id, t_toks, ban_repos=brep)
        tr_toks.extend(docs)
        doc_is_swe.extend([is_swe] * len(docs))
        rate_msg.append(f"{sname}={k_rate:.2f}({'SWE' if is_swe else 'NONSWE'})")
    print("[dynamic_key_rates] " + " | ".join(rate_msg), flush=True)

    flat_tok = np.concatenate(tr_toks)
    lens_base = np.array([len(x) for x in tr_toks], dtype=np.int64)
    starts_base = np.concatenate([[0], np.cumsum(lens_base[:-1], dtype=np.int64)])
    srcs_base = np.zeros(len(tr_toks), dtype=np.int16)

    arms = (
        "C0_v1_ctrl",
        "A1_K1_no_mtp",
        "A2_DSKG_only",
        "A3_K1_plus_DSKG",
        "A4_D5_K1",
        "A5_D5_K1_DSKG",
    )
    arm_cfgs = {
        "C0_v1_ctrl": (False, False, 3, 3, "none"),
        "A1_K1_no_mtp": (False, False, 3, 3, "none"),
        "A2_DSKG_only": (True, True, 3, 3, "fkey_nonstr"),
        "A3_K1_plus_DSKG": (True, True, 3, 3, "fkey_nonstr"),
        "A4_D5_K1": (False, False, 3, 3, "none"),
        "A5_D5_K1_DSKG": (True, True, 3, 3, "fkey_nonstr"),
    }
    tc_open_id = int(ctok.token_to_id("<tool_call>"))
    tc_close_id = int(ctok.token_to_id("</tool_call>"))

    def d5_window(st_obj, w_idx: int):
        lo = w_idx * st_obj.T
        hi = lo + st_obj.T
        k = int(np.searchsorted(st_obj.cum, lo, side="right") - 1)
        out_t, out_c = st_obj.window(w_idx)
        out_c = out_c.copy()
        first_a = lo - int(st_obj.cum[k])
        first_take = min(int(st_obj.len[k] - first_a), hi - lo)
        crop_warm = max(0, st_obj.T // 8)
        if first_a > 0 and crop_warm > 0:
            warm_hi = min(first_take, crop_warm)
            if warm_hi > 1:
                sub_c = out_c[1:warm_hi]
                sub_c[(sub_c != 6) & (sub_c != 7)] = 9
                sub_t = out_t[:warm_hi]
                opens = np.flatnonzero(sub_t == tc_open_id)
                closes = np.flatnonzero(sub_t == tc_close_id)
                first_open = int(opens[0]) if len(opens) > 0 else warm_hi
                first_close = int(closes[0]) if len(closes) > 0 else -1
                if (first_close >= 0 and first_close < first_open) or len(opens) == 0:
                    cut = min(warm_hi, (first_close + 1) if first_close >= 0 else warm_hi)
                    if cut > 1:
                        out_c[1:cut] = 9
        return out_t, out_c
    arm_flat_cats = {}
    for arm in arms:
        use_ns, use_swe, ns_c, fs_c, smode = arm_cfgs[arm]
        cats_list = [
            tag_skg(
                tagger, arr[:-1].astype(np.int64), 0, len(arr),
                is_swe_src=is_swe,
                use_nonswe_gate=use_ns,
                use_swe_skg=use_swe,
                valid_tools_b=valid_tools_b,
                valid_keys_b=valid_keys_b,
                nonswe_cat=ns_c,
                f_swe_cat=fs_c,
                swe_mode=smode,
            )
            for arr, is_swe in zip(tr_toks, doc_is_swe)
        ]
        fc = np.concatenate(cats_list)
        arm_flat_cats[arm] = fc
        c5_n = int((fc == 5).sum())
        c6_n = int((fc == 6).sum())
        c7_n = int((fc == 7).sum())
        c8_n = int((fc == 8).sum())
        print(
            f"  [cats {arm:15s}] tok={len(fc):,} | c5={c5_n:4d} ({100*c5_n/len(fc):4.2f}%) "
            f"c6={c6_n:4d} ({100*c6_n/len(fc):4.2f}%) c7={c7_n:4d} ({100*c7_n/len(fc):4.2f}%) c8={c8_n:4d} ({100*c8_n/len(fc):4.2f}%)",
            flush=True,
        )

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        bos_id,
        eos_id,
    )
    specials_set = set(int(s) for s in surf_specials)
    srows = LEX.surface_rows(ctok.pb[: ctok.vocab_size], canon_lut[: ctok.vocab_size], specials=surf_specials).to(dtype=torch.long)

    tok_cnt = np.bincount(flat_tok.astype(np.int64), minlength=ctok.vocab_size)
    has_ident = np.zeros(ctok.vocab_size, dtype=bool)
    for vid in range(ctok.vocab_size):
        if vid in specials_set:
            continue
        raw = ctok.pb[vid] if vid < len(ctok.pb) else b""
        if raw and _IDENT_BYTE_RE.search(raw):
            has_ident[vid] = True
    seen_ident_cnts = tok_cnt[has_ident & (tok_cnt > 0)]
    med_ident_cnt = float(np.median(seen_ident_cnts)) if len(seen_ident_cnts) > 0 else 0.0
    rare_ident_mask = torch.from_numpy(has_ident & (tok_cnt <= med_ident_cnt))

    D = 128
    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=bos_id,
        eos_id=eos_id,
        eot_id=eot_id,
        layers=4,
        hidden=D,
        inter=160,
        heads=4,
        kv_heads=2,
        head_dim=32,
        qk_l2_clip_threshold=float(M.CONFIG.get("qk_l2_clip_threshold", 8.0)),
        seq_len=T,
        sliding_window_size=64,
        d_rel=16,
        rel_extent=64,
        sconv_kernel_size=4,
        loop_start=2,
        loop_end=4,
        loop_num_passes=1,
        n_layers_per_attn_res_block=2,
        checkpoint_loop=False,
        full_attn_every=4,
        full_attn_offset=2,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )

    @torch.no_grad()
    def eval_folded_sd(folded_sd: dict) -> tuple[float, float, float, float, float]:
        ev_model = M.Inkling2Mini(mcfg)
        ev_model.load_state_dict(folded_sd, strict=True)
        ev_model.surface_rows = None
        ev_model.head_surface_rows = None
        ev_model.eval()

        w_head = ev_model.lm_head.weight.float()
        pb_lens = ctok.pb_lens
        nll_args = nll_synth = nll_copy = nll_rare = nll_tc = 0.0
        bytes_args = bytes_synth = bytes_copy = bytes_rare = bytes_tc = 0
        rare_np = rare_ident_mask.numpy()

        for arr, cats in zip(val_toks, val_cats):
            for s in range(0, max(1, len(arr) - 4), T):
                win = arr[s : s + T].astype(np.int64)
                c_w = cats[s : s + len(win)]
                if len(win) < 4:
                    continue
                x = torch.from_numpy(win[:-1]).unsqueeze(0)
                y = torch.from_numpy(win[1:])
                cu, mx = M.doc_boundaries(x, eos_id=eos_id)
                h = ev_model.hidden(x.reshape(-1), cu, mx).float()
                logits = F.linear(h, w_head)
                tok_nll = F.cross_entropy(logits, y, reduction="none").numpy()
                tgt_ids = win[1:]
                tgt_cats = c_w[1:]
                tgt_bytes = pb_lens[tgt_ids]
                valid = (win[:-1] != eos_id) & (tgt_ids != eos_id) & (tgt_bytes > 0)
                is_s = valid & (tgt_cats == 6)
                is_c = valid & (tgt_cats == 7)
                is_a = is_s | is_c
                is_t = valid & ((tgt_cats == 5) | is_a)
                is_ra = is_a & rare_np[tgt_ids]
                nll_args += float(tok_nll[is_a].sum())
                bytes_args += int(tgt_bytes[is_a].sum())
                nll_synth += float(tok_nll[is_s].sum())
                bytes_synth += int(tgt_bytes[is_s].sum())
                nll_copy += float(tok_nll[is_c].sum())
                bytes_copy += int(tgt_bytes[is_c].sum())
                nll_rare += float(tok_nll[is_ra].sum())
                bytes_rare += int(tgt_bytes[is_ra].sum())
                nll_tc += float(tok_nll[is_t].sum())
                bytes_tc += int(tgt_bytes[is_t].sum())

        ln2 = math.log(2.0)
        return (
            (nll_args / ln2) / max(1, bytes_args),
            (nll_synth / ln2) / max(1, bytes_synth),
            (nll_copy / ln2) / max(1, bytes_copy),
            (nll_rare / ln2) / max(1, bytes_rare),
            (nll_tc / ln2) / max(1, bytes_tc),
        )

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.0], dtype=torch.float32)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    mtp_base_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0], dtype=torch.float32)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False], dtype=torch.bool)

    results = {
        "C0_v1_ctrl": [
            (1.62297, 0.75048, 2.98368, 2.25461, 1.07507),
            (1.62175, 0.76252, 2.96178, 2.34564, 1.07187),
            (1.76550, 0.89637, 3.12098, 2.60710, 1.15334),
        ],
        "A2_DSKG_only": [
            (1.61189, 0.73617, 2.97764, 2.28297, 1.06671),
            (1.61090, 0.74394, 2.96298, 2.32299, 1.05967),
            (1.73436, 0.84488, 3.12158, 2.52284, 1.13137),
        ],
        "A1_K1_no_mtp": [(1.62925, 0.74802, 3.00361, 2.29067, 1.08191)],
        "A3_K1_plus_DSKG": [(1.59474, 0.68834, 3.00833, 2.25216, 1.05482)],
        "A4_D5_K1": [(1.60896, 0.72364, 2.98968, 2.32834, 1.06913)],
        "A5_D5_K1_DSKG": [(1.60698, 0.73146, 2.97241, 2.25998, 1.06355)],
    }
    base_scale = ((512.0 / float(D)) ** 0.5) * 0.90
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    for seed in (1, 2):
        perm = np.random.default_rng(seed).permutation(len(tr_toks))
        for arm in ("A1_K1_no_mtp", "A3_K1_plus_DSKG", "A4_D5_K1", "A5_D5_K1_DSKG"):
            t_run = time.perf_counter()
            fc_arm = arm_flat_cats[arm]
            stream = DP.FracInklingStream(
                tok_mmaps=[flat_tok],
                cat_mmaps=[fc_arm],
                start=starts_base[perm],
                length=lens_base[perm],
                src=srcs_base[perm],
                T=T,
                total_universe_sessions=len(tr_toks),
            )
            total_steps = max(1, stream.n // B)
            warmup_steps = max(2, total_steps // 20)

            rng_w = np.random.default_rng(42 + seed)
            while True:
                a_stride = int(rng_w.integers(1, stream.n))
                if math.gcd(a_stride, stream.n) == 1:
                    break
            b_off = int(rng_w.integers(0, stream.n))

            torch.manual_seed(1000 + seed)
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(seed)
            model.surface_rows = srows.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            model.head_surface_rows = srows.clone()
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

            opt = OZ.ShardedInklingMuonH(
                model,
                rank=0,
                world=1,
                horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps // 20)),
                emb_wd=0.04,
                muon_wd=0.0,
                head_wd=0.0,
                head_row_eq=0.15,
            )

            mtp_mod = TR.ToolCallMTPAdapter(D, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_numel = sum(p.numel() for p in mtp_params)
            mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm
            mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32)

            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=N_loc, vocab=ctok.vocab_size, hidden=D, device=device, world=1,
                surf_rows=model.head_surface_rows,
            )
            args_stats_out = [torch.zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.float32)]
            w_tot = torch.zeros((), dtype=torch.float32)
            w2_tot = torch.zeros((), dtype=torch.float32)
            w3_tot = torch.zeros((), dtype=torch.float32)

            mtp_rng = torch.Generator(device="cpu")
            mtp_rng.manual_seed(7777 + seed)

            model.train()
            for step_1idx in range(1, total_steps + 1):
                t_frac, lr_cur, af_cur, mom_cd_cur = TR.step_wsd_schedule(
                    step_1idx=step_1idx,
                    total_steps=total_steps,
                    peak_lr=peak_lr,
                    warmup_steps=warmup_steps,
                    anneal_min=0.15,
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
                use_mtp_arm = ("K1" not in arm)
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = TR.compute_aux_schedules(
                    t_frac, has_conj_vocab=has_conj_vocab, use_mtp=use_mtp_arm, anneal_min=0.15
                )

                w_lut_base = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )

                base_idx = (step_1idx - 1) * B
                use_d5 = ('D5' in arm)
                pairs = [
                    (d5_window(stream, (a_stride * (base_idx + j) + b_off) % stream.n) if use_d5
                     else stream.window((a_stride * (base_idx + j) + b_off) % stream.n))
                    for j in range(B)
                ]
                ids_2d = torch.from_numpy(np.stack([p[0] for p in pairs])).long()
                cats_2d = torch.from_numpy(np.stack([p[1] for p in pairs])).long()
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.float()

                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1)

                w_m = w_lut_base.index_select(0, cat_idx) * vf
                is_args_bool = ((cat_idx == 6) | (cat_idx == 7)) & valid
                a_mask_m = is_args_bool.float()
                w_tot.fill_(float(w_m.sum().item()))

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_cpu.index_select(0, tgt_1d)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_m = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_m = None

                mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                idx2 = idx3 = w2_sel = w3_sel = None
                j2 = torch.rand(N_loc - 1, generator=mtp_rng, dtype=torch.float32)
                j3 = torch.rand(N_loc - 2, generator=mtp_rng, dtype=torch.float32)
                if mtp_active:
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        vf2 = valid2.float()
                        w2_cand = mtp_base_lut.index_select(0, cat_idx[1:]) * vf2
                        k2 = min(mtp_cap_micro, N_loc - 1)
                        jitter2 = j2 * (1e-4 * (w2_cand > 0.0).float())
                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_tot.fill_(float(w2_sel.sum().item()))
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        vf3 = valid3.float()
                        w3_cand = mtp_base_lut.index_select(0, cat_idx[2:]) * vf3
                        k3 = min(mtp_cap_micro, N_loc - 2)
                        jitter3 = j3 * (1e-4 * (w3_cand > 0.0).float())
                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_tot.fill_(float(w3_sel.sum().item()))

                head_works = []
                opt.zero_grads()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv

                W_det = opt.head_act.detach() if mtp_active else None
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0:
                    h = F.dropout(h, p=head_drop_cur, training=True)
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_tot, None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and float(w2_tot.item()) > 0.0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w2_tot, None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and float(w3_tot.item()) > 0.0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w3_tot, None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()
                opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=1.0, fball_radius_scale=1.0,
                )
                if mtp_active and lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
            bpb_a, bpb_s, bpb_c, bpb_ra, bpb_tc = eval_folded_sd(folded_sd)
            results[arm].append((bpb_a, bpb_s, bpb_c, bpb_ra, bpb_tc))
            dt = time.perf_counter() - t_run
            print(
                f"  seed={seed} | {arm:15s} | steps={total_steps} | args={bpb_a:.5f} | synth={bpb_s:.5f} "
                f"| copy={bpb_c:.5f} | rare={bpb_ra:.5f} | tc={bpb_tc:.5f} ({dt:.1f}s)",
                flush=True,
            )

    print("\n=== 3-SEED NATURAL-PROPORTION CRN SUMMARY (D-SKG, 0 train.py EDITS, 0 HARDCODED STRINGS) ===", flush=True)
    ctrl = results["C0_v1_ctrl"]
    for arm in arms:
        vals = results[arm]
        d_args = [1000.0 * (vals[s][0] - ctrl[s][0]) for s in range(3)]
        d_syn = [1000.0 * (vals[s][1] - ctrl[s][1]) for s in range(3)]
        d_cop = [1000.0 * (vals[s][2] - ctrl[s][2]) for s in range(3)]
        d_rar = [1000.0 * (vals[s][3] - ctrl[s][3]) for s in range(3)]
        d_tc = [1000.0 * (vals[s][4] - ctrl[s][4]) for s in range(3)]
        wins = sum(1 for x in d_args if x < 0.0)
        rwins = sum(1 for x in d_rar if x < 0.0)
        print(
            f"{arm:15s} | args={np.mean([v[0] for v in vals]):.5f} | "
            f"d_args={np.mean(d_args):+6.2f} mbpb {[round(x, 2) for x in d_args]} (wins={wins}/3) | "
            f"d_synth={np.mean(d_syn):+6.2f} | d_copy={np.mean(d_cop):+6.2f} | "
            f"d_rare={np.mean(d_rar):+6.2f} (rwins={rwins}/3) | d_tc={np.mean(d_tc):+6.2f}",
            flush=True,
        )



    print("\n=== MARGINAL D-SKG EFFECT ACROSS STACKS (3 SEEDS) ===", flush=True)
    for label, base_k, trt_k in [
        ("Standalone (v1 -> +DSKG)", "C0_v1_ctrl", "A2_DSKG_only"),
        ("On K1      (K1 -> K1+DSKG)", "A1_K1_no_mtp", "A3_K1_plus_DSKG"),
        ("On D5+K1   (D5+K1 -> D5+K1+DSKG)", "A4_D5_K1", "A5_D5_K1_DSKG"),
    ]:
        diffs = [1000.0 * (results[trt_k][s][0] - results[base_k][s][0]) for s in range(3)]
        wins = sum(1 for d in diffs if d < 0)
        print(f"  {label:34s}: mean={np.mean(diffs):+6.2f} mbpb {[round(x, 2) for x in diffs]} (wins={wins}/3)", flush=True)


if __name__ == "__main__":
    main()
