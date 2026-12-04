"""Rule-compliant runtime auto-discovery & multiprocess SharedMemory streaming of `/data/train`
(`primary` + `/data/train/extra/*`) for `exp19h_hnet_safehomo_segpool_v2`.

Upgrades over `exp19e`:
  - Strict 10-state semantic categories (`0..9`) with `CONT_SENTINEL = 15` (`uint8`) for continuation windows
  - Off-GIL window-local canonical 2-gram `args_synth` (6) / `args_copy` (7) / `copy_src` (8) tagging (`canon_lut`)
  - Turn-0 (`s=0`) QMC floor + tempered `(arg_cnt + 32)**0.75` scoring + `target_T // 3` non-overlap spacing
  - 96-slot cross-repo reservoir shuffle (`RES_CAP = 96`) in both primary and extra workers
  - Multi-worker shard-strided `PrimaryStreamPool` (`n_workers=2` on CUDA) for packed `N_loc = 65,536` steps
  - Zero hardcoded subset/tool/language names; deterministic `blake2b` repo-level train/val split (`1/33`).
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import io
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import queue as py_queue
import random
import re
from concurrent.futures import ThreadPoolExecutor
import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

from byte_tagger import tag_utf8_bytes, tag_window_copy_2grams


def _open_gz_lines(path: str):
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

CONT_SENTINEL = 15  # uint8 sentinel at cats[0] marking s > 0 continuation window
_PHI_WEYL = 0.6180339887498949
_PHI_WEYL2 = 0.7548776662466927

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ROLE_HDR_RE = re.compile(r"<\|start_header_id\|>|<\|im_start\|>")


def canon_repo_name(raw_val) -> str:
    """Normalize repo identifier across primary (`repo_key` `owner__repo`) and extra (`repo` URL / `owner/repo`)."""
    if not raw_val:
        return ""
    s = str(raw_val).strip().lower()
    if not s:
        return ""
    if "://" in s:
        s = s.split("://", 1)[1]
        if "/" in s:
            s = s.split("/", 1)[1]
    if s.endswith(".git"):
        s = s[:-4]
    s = s.strip("/")
    if "__" in s:
        parts = [p for p in s.split("__") if p]
        if len(parts) >= 2:
            return f"{parts[-2]}_{parts[-1]}"
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[-2]}_{parts[-1]}"
    return s


def extract_repo_canon(obj: dict) -> str:
    for k in ("repo_key", "repo", "repository", "repo_name"):
        v = obj.get(k)
        if v:
            return canon_repo_name(v)
    return ""


def is_val_repo(repo_canon: str, val_mod: int = 33) -> bool:
    """Deterministic `1/val_mod` (`~3.03%`) cross-process repo-level validation holdout."""
    if not repo_canon or val_mod <= 1:
        return False
    h = int.from_bytes(
        hashlib.blake2b(repo_canon.encode("utf-8"), digest_size=8).digest(),
        "little",
    )
    return (h % val_mod) == 0


def is_doc_val_fallback(txt: str, val_mod: int = 33) -> bool:
    if val_mod <= 1:
        return False
    h = int.from_bytes(
        hashlib.blake2b(txt[:256].encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "little",
    )
    return (h % val_mod) == 0


def resolve_train_dir(train_dir: str) -> str:
    sub = os.path.join(train_dir, "train")
    if os.path.isdir(sub):
        return sub
    if os.path.isdir(train_dir):
        return train_dir
    parent = os.path.dirname(train_dir.rstrip("/"))
    if parent and os.path.isdir(parent):
        sub_p = os.path.join(parent, "train")
        if os.path.isdir(sub_p):
            return sub_p
        return parent
    return train_dir


def find_primary_gz(train_dir: str) -> str | None:
    tdir = resolve_train_dir(train_dir)
    if os.path.isfile(train_dir) and train_dir.endswith(".jsonl.gz"):
        return train_dir
    for base in (tdir, train_dir):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(base, fn)
            if os.path.isfile(p):
                return p
    top_gz = sorted(glob.glob(os.path.join(tdir, "*.jsonl.gz")))
    if top_gz:
        return top_gz[0]
    return None


def encode_tagged_doc(txt: str, tok_obj, bos_id: int, eos_id: int):
    """Encode a UTF-8 document into `(doc_ids_u16, doc_cats_u8)` using either:
      - byte-level mode (`tok_obj is None`, `V=264` where byte `b -> b + 4`), or
      - lossless subword/micro mode (`tok_obj` implements `encode_with_byte_starts` or HF `.encode`).
    """
    b_raw = txt.encode("utf-8")
    if len(b_raw) == 0:
        return None
    byte_cats = tag_utf8_bytes(b_raw)
    if tok_obj is None:
        ids = np.frombuffer(b_raw, dtype=np.uint8).astype(np.uint16) + 4
        cats = byte_cats
    elif hasattr(tok_obj, "encode_with_byte_starts"):
        ids, b_starts = tok_obj.encode_with_byte_starts(txt)
        if len(ids) == 0:
            return None
        b_starts = np.clip(b_starts, 0, len(byte_cats) - 1)
        cats = byte_cats[b_starts]
    else:
        enc = tok_obj.encode(txt, add_special_tokens=False)
        ids = np.asarray(enc.ids, dtype=np.uint16)
        n_t = len(ids)
        if n_t == 0:
            return None
        if len(b_raw) == len(txt):
            offs = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
        else:
            arr_b = np.frombuffer(b_raw, dtype=np.uint8)
            char_to_byte = np.flatnonzero((arr_b & 0xC0) != 0x80)
            c_idx = np.clip(np.asarray([o[0] for o in enc.offsets], dtype=np.int64), 0, max(0, len(char_to_byte) - 1))
            offs = char_to_byte[c_idx] if len(char_to_byte) > 0 else np.zeros(n_t, dtype=np.int64)
        offs = np.clip(offs, 0, len(byte_cats) - 1)
        cats = byte_cats[offs]

    n = len(ids)
    doc_ids = np.empty(n + 2, dtype=np.uint16)
    doc_ids[0] = bos_id
    doc_ids[1 : n + 1] = ids
    doc_ids[n + 1] = eos_id
    doc_cats = np.empty(n + 2, dtype=np.uint8)
    doc_cats[0] = 0
    doc_cats[1 : n + 1] = cats
    doc_cats[n + 1] = 9  # EOS gets tool_dead/structural weight (9), not user prompt (2)
    return doc_ids, doc_cats


def _strip_trailing_empty_args_turn(text: str) -> str:
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(text):
        last_m = m
    if last_m is None or last_m.start() < len(text) - 512:
        return text
    hdrs = [m.start() for m in _ROLE_HDR_RE.finditer(text, 0, last_m.start())]
    if not hdrs:
        return text
    cut = hdrs[-1]
    if cut < 64:
        return text
    return text[:cut]


def _sample_gz_lines(path: str, max_lines: int = 80):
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
            for raw in f:
                out.append(raw)
                if len(out) >= max_lines:
                    break
    except Exception:
        pass
    return out


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 120,
    subset_sample_lines: int = 80,
) -> dict:
    tdir = resolve_train_dir(train_dir)
    extra_dir = os.path.join(tdir, "extra")
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = find_primary_gz(tdir)

    prim_tools = set()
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
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    sub_jobs = []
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
            sub_jobs.append((sub, gz_path))

    def _probe_sub(job):
        sub, gz_path = job
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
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
                txt_for_tc = (
                    _strip_trailing_empty_args_turn(txt)
                    if (has_emp and prim_empty_rate < 0.25)
                    else txt
                )
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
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
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    cands = []
    if sub_jobs:
        with ThreadPoolExecutor(max_workers=min(8, len(sub_jobs))) as ex:
            for res in ex.map(_probe_sub, sub_jobs):
                if res is not None:
                    cands.append(res)

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0)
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


def elide_dead_obs_4gram(
    ids: np.ndarray,
    cats: np.ndarray,
    keep_side: int = 32,
    min_dead_run: int = 96,
    seam_mask_len: int = 4,
):
    """Band-safe 4-gram dead-observation elision strictly on `cat == 9` (`tool_dead`)."""
    n = len(ids)
    if n < min_dead_run + 2 * keep_side + 16:
        return ids, cats
    arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
    prot = (cats != 9)
    if len(arg_pos) > 0 and n >= 8:
        a = ids.astype(np.uint64)
        q4 = (a[:-3] << np.uint64(48)) | (a[1:-2] << np.uint64(32)) | (a[2:-1] << np.uint64(16)) | a[3:]
        i_arg = arg_pos[arg_pos >= 3] - 3
        if len(i_arg) > 0:
            ak = q4[i_arg]
            uk, inv = np.unique(ak, return_inverse=True)
            U = len(uk)
            last_i = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i, inv, i_arg)
            idx = np.searchsorted(uk, q4)
            hit = (idx < U) & (uk[np.minimum(idx, U - 1)] == q4)
            qc = np.flatnonzero(hit)
            uc = idx[qc]
            if len(qc) > 0:
                occ_u = np.bincount(uc, minlength=U)
                valid = qc[(qc < last_i[uc]) & (occ_u[uc] <= 6)]
                prot = prot.copy()
                for off in range(4):
                    prot[valid + off] = True
    dead = ~prot
    if not dead.any():
        return ids, cats
    p = np.empty(n + 2, dtype=np.int8)
    p[0] = 0
    p[-1] = 0
    p[1:-1] = dead
    d = np.diff(p)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    keep_segs = []
    cut_after = []
    cur = 0
    n_elided = 0
    for s, e in zip(starts, ends):
        cut_lo = int(s) + keep_side
        cut_hi = int(e) - keep_side
        if cut_hi - cut_lo >= min_dead_run:
            keep_segs.append((cur, cut_lo))
            cut_after.append(True)
            n_elided += (cut_hi - cut_lo)
            cur = cut_hi
    if n_elided == 0:
        return ids, cats
    keep_segs.append((cur, n))
    cut_after.append(False)
    out_ids = np.concatenate([ids[a:b] for a, b in keep_segs])
    out_cats = np.concatenate([cats[a:b] for a, b in keep_segs]).copy()
    pos = 0
    for (a, b), did_cut in zip(keep_segs, cut_after):
        pos += (b - a)
        if did_cut and pos < len(out_cats):
            out_cats[pos : min(len(out_cats), pos + seam_mask_len)] = 0
    return out_ids, out_cats


def _select_qmc_doc_windows(d_ids: np.ndarray, d_cats: np.ndarray, target_T: int, qmc_state: list, bos_id: int = 0):
    """For long docs (`len > target_T`), draw `<tool_args>`-weighted Weyl-QMC windows with:
      1) Turn-0 (`s=0`) QMC floor (~35% when Turn-0 contains `<tool_args>`, ~20% otherwise)
      2) Tempered `(arg_cnt + 32.0)**0.75` scoring
      3) Minimum `target_T // 3` non-overlap spacing across selected windows
      4) `CONT_SENTINEL = 15` at `w_c[0]` on continuation (`s > 0`) windows.
    """
    dn = len(d_ids)
    if dn <= target_T:
        return [(d_ids, d_cats)]
    max_s = dn - target_T
    n_keep = max(1, min(6, (dn + target_T // 2 - 1) // max(1, target_T)))
    n_cand = max(3, min(18, n_keep * 3))
    min_sep = max(1, target_T // 3)

    csum = np.empty(dn + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum((d_cats == 6), dtype=np.int32, out=csum[1:])

    idx = qmc_state[0]
    chosen_starts = []
    t0_args = int(csum[target_T] - csum[0])
    t0_prob = 0.35 if t0_args > 0 else 0.20
    if ((idx * _PHI_WEYL2) % 1.0) < t0_prob:
        chosen_starts.append(0)

    cands = []
    for _ in range(n_cand):
        idx += 1
        u = (idx * _PHI_WEYL) % 1.0
        s = int(u * (max_s + 1))
        if s > max_s:
            s = max_s
        arg_cnt = int(csum[s + target_T] - csum[s])
        score = (float(arg_cnt) + 32.0) ** 0.75
        cands.append((score, s))
    qmc_state[0] = idx
    cands.sort(reverse=True)

    for _, s in cands:
        if len(chosen_starts) >= n_keep:
            break
        if all(abs(s - sp) >= min_sep for sp in chosen_starts):
            chosen_starts.append(s)
    if len(chosen_starts) < n_keep:
        for _, s in cands:
            if len(chosen_starts) >= n_keep:
                break
            if s not in chosen_starts:
                chosen_starts.append(s)

    out = []
    for s in chosen_starts[:n_keep]:
        w_i = d_ids[s : s + target_T].copy()
        w_c = d_cats[s : s + target_T].copy()
        if s > 0:
            w_i[0] = bos_id
            w_c[0] = CONT_SENTINEL
        out.append((w_i, w_c))
    return out


def _finalize_and_emit_slot(
    pack_ids: np.ndarray,
    pack_cats: np.ndarray,
    canon_lut: np.ndarray | None,
    bos_id: int,
    ids_buf: np.ndarray,
    cats_buf: np.ndarray,
    free_q,
    ready_q,
    stop_evt,
) -> bool:
    c0 = int(pack_cats[0])
    tagged_cats = tag_window_copy_2grams(pack_ids, pack_cats, canon_lut, bos_id=bos_id, max_rare_occ=24)
    if c0 == CONT_SENTINEL:
        tagged_cats[0] = CONT_SENTINEL

    slot = None
    while not stop_evt.is_set():
        try:
            slot = free_q.get(timeout=0.1)
            break
        except py_queue.Empty:
            continue
    if slot is None:
        return False
    ids_buf[slot, :] = pack_ids
    cats_buf[slot, :] = tagged_cats
    ready_q.put(slot)
    return True


def _load_worker_tok_and_canon(cfg: dict):
    tok_obj = None
    canon_lut = None
    if cfg.get("tok_json_path"):
        from model import load_micro_tokenizer, build_micro_transducer_tables
        tok_obj = load_micro_tokenizer(cfg["tok_json_path"])
        vsz = int(cfg.get("vocab_size", tok_obj.vocab_size))
        _, _, canon_lut, _ = build_micro_transducer_tables(tok_obj, vsz)
    return tok_obj, canon_lut


def _extra_worker_main(cfg: dict, free_q, ready_q, stop_evt):
    """Separate OS process: decompresses extra gzip subsets, reservoir-shuffles 96 docs across repos,
    tags 10-state + window-local canonical 2-grams, and writes into SharedMemory ring.
    """
    import sys
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        os.nice(5)
    except Exception:
        pass
    this_dir = cfg["this_dir"]
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    tok_obj, canon_lut = _load_worker_tok_and_canon(cfg)

    shm_ids = shared_memory.SharedMemory(name=cfg["shm_ids_name"])
    shm_cats = shared_memory.SharedMemory(name=cfg["shm_cats_name"])
    n_slots = int(cfg["n_slots"])
    target_T = int(cfg["target_T"])
    ids_buf = np.ndarray((n_slots, target_T), dtype=np.uint16, buffer=shm_ids.buf)
    cats_buf = np.ndarray((n_slots, target_T), dtype=np.uint8, buffer=shm_cats.buf)

    rank = int(cfg["rank"])
    world = int(cfg["world"])
    seed = int(cfg["seed"])
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    req_res1 = bool(cfg["require_res1"])
    req_think = bool(cfg["require_think"])
    req_tc = bool(cfg["require_tool_call"])
    lang_stride = int(cfg["lang_sorted_stride"])
    val_mod = int(cfg.get("val_mod", 33))
    exclude_repos = set(cfg["exclude_repos"])
    weights = cfg["weights"]
    paths = cfg["paths"]
    lang_sorted = set(cfg["lang_sorted"])
    strip_stub = set(cfg["strip_stub"])
    use_qmc = bool(cfg.get("use_qmc", False))
    use_elide = bool(cfg.get("use_elide", False))

    rng = random.Random(seed * 100003 + rank * 7919 + 17)
    qmc_state = [(seed * 9973 + rank * 613 + 19) & 0xFFFF]
    schedule = []
    for sub, w in weights:
        schedule.extend([sub] * int(w))
    rng.shuffle(schedule)
    sched_idx = 0

    def _sub_gen(sub: str):
        gz_path = paths[sub]
        is_ls = sub in lang_sorted
        do_strip = sub in strip_stub
        stride = world * (lang_stride if is_ls else 1)
        epoch = 0
        while not stop_evt.is_set():
            if is_ls:
                phase = epoch % lang_stride
                target_rem = rank + world * phase
            else:
                target_rem = rank
            try:
                for li, raw in enumerate(_open_gz_lines(gz_path)):
                    if stop_evt.is_set():
                        return
                    if (li % stride) != target_rem:
                        continue
                    if not _fast_accept_raw_line(raw, req_res1, req_think, req_tc):
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    if req_res1 and obj.get("resolved") not in (1, True):
                        continue
                    rep = extract_repo_canon(obj)
                    if rep:
                        if is_val_repo(rep, val_mod) or (rep in exclude_repos):
                            continue
                    txt = obj.get("text") or ""
                    if len(txt) < 128:
                        continue
                    if not rep and is_doc_val_fallback(txt, val_mod):
                        continue
                    if do_strip:
                        txt = _strip_trailing_empty_args_turn(txt)
                        if len(txt) < 128:
                            continue
                    if req_think and "<think>" not in txt:
                        continue
                    if req_tc and "<tool_call>" not in txt:
                        continue
                    enc = encode_tagged_doc(txt, tok_obj, bos_id, eos_id)
                    if enc is None:
                        continue
                    yield enc
            except Exception:
                return
            epoch += 1

    gens = {sub: _sub_gen(sub) for sub, _ in weights}
    pack_ids = np.empty(target_T, dtype=np.uint16)
    pack_cats = np.empty(target_T, dtype=np.uint8)
    fill = 0

    RES_CAP = 64 if n_slots >= 16 else 2
    res_buf = []

    def _emit_doc_pair(d_ids, d_cats) -> bool:
        nonlocal fill
        if use_elide:
            d_ids, d_cats = elide_dead_obs_4gram(d_ids, d_cats)
        win_list = (
            _select_qmc_doc_windows(d_ids, d_cats, target_T, qmc_state, bos_id=bos_id)
            if (use_qmc and len(d_ids) > target_T)
            else [(d_ids, d_cats)]
        )
        for seg_ids, seg_cats in win_list:
            dn = len(seg_ids)
            pos = 0
            while pos < dn:
                take = min(target_T - fill, dn - pos)
                pack_ids[fill : fill + take] = seg_ids[pos : pos + take]
                pack_cats[fill : fill + take] = seg_cats[pos : pos + take]
                fill += take
                pos += take
                if fill == target_T:
                    if not _finalize_and_emit_slot(
                        pack_ids, pack_cats, canon_lut, bos_id, ids_buf, cats_buf, free_q, ready_q, stop_evt
                    ):
                        return False
                    fill = 0
        return True

    try:
        while not stop_evt.is_set() and gens:
            if not schedule:
                break
            sub = schedule[sched_idx % len(schedule)]
            sched_idx += 1
            if sched_idx % len(schedule) == 0:
                rng.shuffle(schedule)
            g = gens.get(sub)
            if g is None:
                continue
            try:
                nxt_doc = next(g)
            except StopIteration:
                gens.pop(sub, None)
                schedule = [s for s in schedule if s in gens]
                continue

            if len(res_buf) < RES_CAP:
                res_buf.append(nxt_doc)
                continue
            j_idx = rng.randrange(RES_CAP)
            d_ids, d_cats = res_buf[j_idx]
            res_buf[j_idx] = nxt_doc

            if not _emit_doc_pair(d_ids, d_cats):
                return
    finally:
        shm_ids.close()
        shm_cats.close()


def _primary_worker_main(cfg: dict, free_q, ready_q, stop_evt):
    """Separate OS process for primary JSONL.GZ: shard-strided across `(rank, worker_id)`,
    96-slot cross-repo reservoir shuffle, QMC window selection, and window-local canonical 2-gram tagging.
    """
    import sys
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        os.nice(5)
    except Exception:
        pass
    this_dir = cfg["this_dir"]
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    tok_obj, canon_lut = _load_worker_tok_and_canon(cfg)

    shm_ids = shared_memory.SharedMemory(name=cfg["shm_ids_name"])
    shm_cats = shared_memory.SharedMemory(name=cfg["shm_cats_name"])
    n_slots = int(cfg["n_slots"])
    target_T = int(cfg["target_T"])
    ids_buf = np.ndarray((n_slots, target_T), dtype=np.uint16, buffer=shm_ids.buf)
    cats_buf = np.ndarray((n_slots, target_T), dtype=np.uint8, buffer=shm_cats.buf)

    gz_path = cfg["gz_path"]
    worker_stride = int(cfg["worker_stride"])
    worker_rem = int(cfg["worker_rem"])
    seed = int(cfg["seed"])
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    val_mod = int(cfg.get("val_mod", 33))
    res0_keep_prob = float(cfg.get("res0_keep_prob", 0.22))
    use_qmc = bool(cfg.get("use_qmc", False))
    use_elide = bool(cfg.get("use_elide", False))

    rng = random.Random(seed * 104729 + worker_rem * 8191 + 31)
    qmc_state = [(seed * 12953 + worker_rem * 997 + 43) & 0xFFFF]
    pack_ids = np.empty(target_T, dtype=np.uint16)
    pack_cats = np.empty(target_T, dtype=np.uint8)
    fill = 0
    epoch = 0

    RES_CAP = 64 if n_slots >= 16 else 2
    res_buf = []

    def _emit_doc_pair(d_ids, d_cats) -> bool:
        nonlocal fill
        if use_elide:
            d_ids, d_cats = elide_dead_obs_4gram(d_ids, d_cats)
        win_list = (
            _select_qmc_doc_windows(d_ids, d_cats, target_T, qmc_state, bos_id=bos_id)
            if (use_qmc and len(d_ids) > target_T)
            else [(d_ids, d_cats)]
        )
        for seg_ids, seg_cats in win_list:
            dn = len(seg_ids)
            pos = 0
            while pos < dn:
                take = min(target_T - fill, dn - pos)
                pack_ids[fill : fill + take] = seg_ids[pos : pos + take]
                pack_cats[fill : fill + take] = seg_cats[pos : pos + take]
                fill += take
                pos += take
                if fill == target_T:
                    if not _finalize_and_emit_slot(
                        pack_ids, pack_cats, canon_lut, bos_id, ids_buf, cats_buf, free_q, ready_q, stop_evt
                    ):
                        return False
                    fill = 0
        return True

    try:
        while not stop_evt.is_set():
            try:
                for li, raw in enumerate(_open_gz_lines(gz_path)):
                    if stop_evt.is_set():
                        return
                    if (li % worker_stride) != worker_rem:
                        continue
                    is_res0 = (
                        b'"resolved": 0' in raw
                        or b'"resolved":0' in raw
                        or b'"resolved": false' in raw
                        or b'"resolved":false' in raw
                    )
                    if is_res0 and rng.random() >= res0_keep_prob:
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    rep = extract_repo_canon(obj)
                    if rep and is_val_repo(rep, val_mod):
                        continue
                    txt = obj.get("text") or ""
                    if len(txt) < 64:
                        continue
                    if not rep and is_doc_val_fallback(txt, val_mod):
                        continue
                    res_flag = obj.get("resolved")
                    if res_flag is not None and res_flag not in (1, True):
                        txt = _strip_trailing_empty_args_turn(txt)
                        if len(txt) < 64:
                            continue
                    enc = encode_tagged_doc(txt, tok_obj, bos_id, eos_id)
                    if enc is None:
                        continue

                    if len(res_buf) < RES_CAP:
                        res_buf.append(enc)
                        continue
                    j_idx = rng.randrange(RES_CAP)
                    d_ids, d_cats = res_buf[j_idx]
                    res_buf[j_idx] = enc

                    if not _emit_doc_pair(d_ids, d_cats):
                        return
            except Exception:
                return
            epoch += 1
            rng.seed(seed * 104729 + worker_rem * 8191 + 31 + epoch * 7919)
    finally:
        shm_ids.close()
        shm_cats.close()


class PrimaryStreamPool:
    """Off-GIL multi-process SharedMemory prefetch ring for primary `/data/train/*.jsonl.gz`."""

    def __init__(
        self,
        train_dir: str,
        *,
        target_T: int,
        bos_id: int = 0,
        eos_id: int = 1,
        vocab_size: int = 24576,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        val_mod: int = 33,
        res0_keep_prob: float = 0.22,
        n_slots: int = 32,
        n_workers: int = 2,
        tok_json_path: str | None = None,
        use_qmc: bool = False,
        use_elide: bool = False,
    ):
        self.target_T = int(target_T)
        self.n_slots = int(n_slots)
        self.n_workers = max(1, int(n_workers))
        self.gz_path = find_primary_gz(train_dir)
        self.enabled = self.gz_path is not None
        self._closed = False
        self._procs = []
        self._shm_ids = None
        self._shm_cats = None
        self.delivered = 0

        if not self.enabled:
            return

        ctx = mp.get_context("spawn")
        self._shm_ids = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 2)
        self._shm_cats = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 1)
        self._ids_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint16, buffer=self._shm_ids.buf)
        self._cats_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint8, buffer=self._shm_cats.buf)

        self._free_q = ctx.Queue(maxsize=self.n_slots)
        self._ready_q = ctx.Queue(maxsize=self.n_slots)
        self._stop_evt = ctx.Event()
        for s in range(self.n_slots):
            self._free_q.put(s)

        w_world = max(1, int(world))
        worker_stride = w_world * self.n_workers
        for wid in range(self.n_workers):
            worker_rem = int(rank) * self.n_workers + wid
            cfg = {
                "this_dir": os.path.dirname(os.path.abspath(__file__)),
                "shm_ids_name": self._shm_ids.name,
                "shm_cats_name": self._shm_cats.name,
                "n_slots": self.n_slots,
                "target_T": self.target_T,
                "gz_path": self.gz_path,
                "worker_stride": worker_stride,
                "worker_rem": worker_rem,
                "seed": int(seed),
                "bos_id": int(bos_id),
                "eos_id": int(eos_id),
                "vocab_size": int(vocab_size),
                "val_mod": int(val_mod),
                "res0_keep_prob": float(res0_keep_prob),
                "tok_json_path": tok_json_path,
                "use_qmc": bool(use_qmc),
                "use_elide": bool(use_elide),
            }
            p = ctx.Process(
                target=_primary_worker_main,
                args=(cfg, self._free_q, self._ready_q, self._stop_evt),
                daemon=True,
            )
            p.start()
            self._procs.append(p)

    def get_window(self, timeout: float = 30.0):
        if not self.enabled or self._closed:
            return None
        try:
            slot = self._ready_q.get(block=True, timeout=timeout)
        except py_queue.Empty:
            return None
        ids = self._ids_view[slot].copy()
        cats = self._cats_view[slot].copy()
        self._free_q.put(slot)
        self.delivered += 1
        return ids, cats

    def qsize(self) -> int:
        if not self.enabled or self._closed:
            return 0
        try:
            return int(self._ready_q.qsize())
        except Exception:
            return 0

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self.enabled:
            return
        try:
            self._stop_evt.set()
        except Exception:
            pass
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        for shm in (self._shm_ids, self._shm_cats):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass


class ExtraStreamPool:
    """Off-GIL multi-process SharedMemory prefetch ring for `/data/train/extra/*`."""

    def __init__(
        self,
        train_dir: str,
        *,
        target_T: int,
        bos_id: int = 0,
        eos_id: int = 1,
        vocab_size: int = 24576,
        rank: int = 0,
        world: int = 1,
        seed: int = 0,
        val_mod: int = 33,
        exclude_repos_canon=None,
        n_slots: int = 16,
        lang_sorted_stride: int = 64,
        discovery_info: dict | None = None,
        tok_json_path: str | None = None,
        use_qmc: bool = False,
        use_elide: bool = False,
    ):
        self.target_T = int(target_T)
        self.n_slots = int(n_slots)
        self.info = discovery_info if discovery_info is not None else auto_discover_subsets(train_dir)
        self.enabled = bool(self.info["weights"])
        self._closed = False
        self._proc = None
        self._shm_ids = None
        self._shm_cats = None
        self.delivered = 0

        if not self.enabled:
            return

        ctx = mp.get_context("spawn")
        self._shm_ids = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 2)
        self._shm_cats = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 1)
        self._ids_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint16, buffer=self._shm_ids.buf)
        self._cats_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint8, buffer=self._shm_cats.buf)

        self._free_q = ctx.Queue(maxsize=self.n_slots)
        self._ready_q = ctx.Queue(maxsize=self.n_slots)
        self._stop_evt = ctx.Event()
        for s in range(self.n_slots):
            self._free_q.put(s)

        cfg = {
            "this_dir": os.path.dirname(os.path.abspath(__file__)),
            "shm_ids_name": self._shm_ids.name,
            "shm_cats_name": self._shm_cats.name,
            "n_slots": self.n_slots,
            "target_T": self.target_T,
            "rank": int(rank),
            "world": max(1, int(world)),
            "seed": int(seed),
            "bos_id": int(bos_id),
            "eos_id": int(eos_id),
            "vocab_size": int(vocab_size),
            "require_res1": bool(self.info.get("require_res1", True)),
            "require_think": bool(self.info.get("require_think", True)),
            "require_tool_call": bool(self.info.get("require_tool_call", True)),
            "lang_sorted_stride": int(lang_sorted_stride),
            "val_mod": int(val_mod),
            "exclude_repos": list(exclude_repos_canon or ()),
            "weights": list(self.info["weights"]),
            "paths": dict(self.info["paths"]),
            "lang_sorted": list(self.info.get("lang_sorted", ())),
            "strip_stub": list(self.info.get("strip_stub", ())),
            "tok_json_path": tok_json_path,
            "use_qmc": bool(use_qmc),
            "use_elide": bool(use_elide),
        }
        self._proc = ctx.Process(
            target=_extra_worker_main,
            args=(cfg, self._free_q, self._ready_q, self._stop_evt),
            daemon=True,
        )
        self._proc.start()

    def try_get_window(self, timeout: float = 0.0):
        """Non-blocking (or short-timeout) fetch of `(ids_u16_copy, cats_u8_copy)` as numpy arrays."""
        if not self.enabled or self._closed:
            return None
        try:
            slot = self._ready_q.get(block=(timeout > 0.0), timeout=timeout if timeout > 0.0 else None)
        except py_queue.Empty:
            return None
        ids = self._ids_view[slot].copy()
        cats = self._cats_view[slot].copy()
        self._free_q.put(slot)
        self.delivered += 1
        return ids, cats

    def qsize(self) -> int:
        if not self.enabled or self._closed:
            return 0
        try:
            return int(self._ready_q.qsize())
        except Exception:
            return 0

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self.enabled:
            return
        try:
            self._stop_evt.set()
        except Exception:
            pass
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
        for shm in (self._shm_ids, self._shm_cats):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
