"""Off-GIL Multiprocess Shared-Memory Extra-Stream Feeder for Byte H-Net.

Preserves data_ref v2's exact dataset-agnostic `auto_discover_subsets` logic
(zero hardcoded subset, tool, field, path, or language names) while moving
all gzip decompression, JSON parsing, byte-level 9-cat tagging, and window
packing into a separate `spawn` worker process communicating via zero-copy
`multiprocessing.shared_memory` ring buffers — eliminating Python GIL
contention with GPU kernel dispatch.
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import queue as py_queue
import random
import re
import time

import numpy as np

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TURN_END_RE = re.compile(r"<\|eot_id\|>|<\|eom_id\|>|<\|im_end\|>")
_ROLE_HDR_RE = re.compile(
    r"<\|start_header_id\|>(?:system|user|assistant|ipython|tool)<\|end_header_id\|>"
    r"|<\|im_start\|>(?:system|user|assistant|tool)\b"
)


def canon_repo_name(repo: str) -> str:
    if not repo:
        return ""
    s = str(repo).strip().lower()
    if s.startswith("http://") or s.startswith("https://"):
        s = s.split("://", 1)[1]
    if s.endswith(".git"):
        s = s[:-4]
    parts = [p for p in s.replace("__", "/").split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return parts[0] if parts else s


def is_val_repo(repo_canon: str, val_mod: int = 33) -> bool:
    if not repo_canon or val_mod <= 0:
        return False
    h = int.from_bytes(hashlib.md5(repo_canon.encode("utf-8")).digest()[:4], "little")
    return (h % int(val_mod)) == 0


def resolve_train_dir(data_dir: str) -> str:
    sub = os.path.join(data_dir, "train")
    return sub if os.path.isdir(sub) else data_dir


def find_primary_gz(train_dir: str):
    tdir = resolve_train_dir(train_dir)
    for base in (tdir, train_dir):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(base, fn)
            if os.path.isfile(p):
                return p
    return None


def collect_val_docs(
    train_dir: str,
    *,
    max_docs: int = 24,
    max_scan: int = 2500,
    val_mod: int = 33,
    min_chars: int = 1024,
):
    """Collect repo-disjoint internal validation texts strictly from `--data_dir`."""
    gz_path = find_primary_gz(train_dir)
    if gz_path is None:
        return [], set()
    val_docs = []
    val_repos = set()
    fallback_docs = []
    try:
        with gzip.open(gz_path, "rb") as f:
            for idx, raw in enumerate(f):
                if idx >= max_scan and len(val_docs) >= min(8, max_docs):
                    break
                if len(val_docs) >= max_docs:
                    break
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                txt = obj.get("text") or ""
                if len(txt) < min_chars:
                    continue
                rep = canon_repo_name(obj.get("repo_key") or obj.get("repo") or obj.get("repository") or "")
                res1 = obj.get("resolved") in (1, True)
                if len(fallback_docs) < 4:
                    fallback_docs.append(txt)
                if rep and is_val_repo(rep, val_mod):
                    if res1 or len(val_docs) < max_docs // 2:
                        val_docs.append(txt)
                        val_repos.add(rep)
    except Exception:
        pass
    if not val_docs and fallback_docs:
        val_docs = fallback_docs[: min(2, len(fallback_docs))]
    return val_docs, val_repos


def _encode_doc_with_cats(txt: str, tok_obj, tag_fn, bos_id: int, eos_id: int):
    """Encode `txt` -> `(doc_ids[uint16], doc_cats[uint8])` wrapped with `[BOS, ..., EOS]`."""
    b_raw = txt.encode("utf-8", errors="ignore")
    if len(b_raw) < 16:
        return None
    byte_cats = tag_fn(b_raw)
    if tok_obj is None:
        ids = np.frombuffer(b_raw, dtype=np.uint8).astype(np.uint16)
        cats = byte_cats
    elif hasattr(tok_obj, "encode_with_byte_starts"):
        ids, offs = tok_obj.encode_with_byte_starts(txt)
        if len(ids) == 0:
            return None
        offs = np.clip(offs, 0, len(byte_cats) - 1)
        cats = byte_cats[offs]
    else:
        enc = tok_obj.encode(txt, add_special_tokens=False)
        ids = np.asarray(enc.ids, dtype=np.uint16)
        n_t = len(ids)
        if n_t == 0:
            return None
        if len(b_raw) == len(txt):
            offs = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
        else:
            # Map char index -> UTF-8 byte index for exact semantic category projection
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
    doc_cats[n + 1] = 2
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


_PHI_WEYL = 0.6180339887498949


def elide_dead_obs_4gram(
    ids: np.ndarray,
    cats: np.ndarray,
    keep_side: int = 32,
    min_dead_run: int = 96,
    seam_mask_len: int = 4,
):
    """Band-safe 4-gram dead-observation elision on `cat == 2` (tool stdout/user).
    Protects every non-`cat==2` token AND every rare 4-gram (`occ <= 6`) copied into
    later `<tool_args>` (`cat == 6`), preserves `keep_side` verbatim tokens on both
    sides of each cut, and zeroes `cats` for `seam_mask_len` tokens after each cut.
    """
    n = len(ids)
    if n < min_dead_run + 2 * keep_side + 16:
        return ids, cats
    arg_pos = np.flatnonzero(cats == 6)
    prot = (cats != 2)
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
    """For long docs (`len > target_T`), draw `<tool_args>`-weighted Weyl-QMC windows; short docs return `[(d_ids, d_cats)]`.
    Continuation windows (`s > 0`) prepend `bos_id` at index 0 with `w_cats[0] = 9` (continuation sentinel) to match `nanotb.bpb`!
    """
    dn = len(d_ids)
    if dn <= target_T:
        return [(d_ids, d_cats)]
    max_s = dn - target_T
    # Number of windows proportional to doc length (half-window stride density), capped at 6
    n_keep = max(1, min(6, (dn + target_T // 2 - 1) // max(1, target_T)))
    n_cand = max(2, min(16, n_keep * 2))
    # O(N) prefix sum of <tool_args> indicator for O(1) window density queries
    csum = np.empty(dn + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum((d_cats == 6), dtype=np.int32, out=csum[1:])
    cands = []
    idx = qmc_state[0]
    for _ in range(n_cand):
        idx += 1
        u = (idx * _PHI_WEYL) % 1.0
        s = int(u * (max_s + 1))
        if s > max_s:
            s = max_s
        arg_cnt = int(csum[s + target_T] - csum[s])
        cands.append((arg_cnt, s))
    qmc_state[0] = idx
    cands.sort(reverse=True)
    out = []
    for _, s in cands[:n_keep]:
        w_i = d_ids[s : s + target_T].copy()
        w_c = d_cats[s : s + target_T].copy()
        if s > 0:
            w_i[0] = bos_id
            w_c[0] = 9  # sentinel signaling continuation window to _next_batch
        out.append((w_i, w_c))
    return out


def _emit_packed_slot(pack_ids, pack_cats, ids_buf, cats_buf, free_q, ready_q, stop_evt) -> bool:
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
    cats_buf[slot, :] = pack_cats
    ready_q.put(slot)
    return True


def _extra_worker_main(cfg: dict, free_q, ready_q, stop_evt):
    """Separate OS process: decompresses gzip, tags UTF-8 bytes/atoms, writes into SharedMemory ring."""
    import sys
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        os.nice(5)
    except Exception:
        pass
    this_dir = cfg["this_dir"]
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    from byte_tagger import tag_utf8_bytes

    tok_obj = None
    if cfg.get("tok_json_path"):
        from model import load_micro_tokenizer
        tok_obj = load_micro_tokenizer(cfg["tok_json_path"])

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
            offset = (rank + epoch * (world + 1)) % stride
            try:
                with gzip.open(gz_path, "rb") as f:
                    for idx, raw in enumerate(f):
                        if stop_evt.is_set():
                            return
                        if (idx % stride) != offset:
                            continue
                        if not _fast_accept_raw_line(raw, req_res1, req_think, req_tc):
                            continue
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            continue
                        if req_res1 and obj.get("resolved") not in (1, True):
                            continue
                        rep = canon_repo_name(obj.get("repo_key") or obj.get("repo") or obj.get("repository") or "")
                        if rep and (rep in exclude_repos or is_val_repo(rep, val_mod)):
                            continue
                        txt = obj.get("text") or ""
                        if len(txt) < 256:
                            continue
                        if do_strip:
                            txt = _strip_trailing_empty_args_turn(txt)
                        enc = _encode_doc_with_cats(txt, tok_obj, tag_utf8_bytes, bos_id, eos_id)
                        if enc is None:
                            continue
                        yield enc
            except Exception:
                time.sleep(0.05)
            epoch += 1

    gens = {sub: _sub_gen(sub) for sub, _ in weights}
    pack_ids = np.empty(target_T, dtype=np.uint16)
    pack_cats = np.empty(target_T, dtype=np.uint8)
    fill = 0

    try:
        while not stop_evt.is_set():
            sub = schedule[sched_idx % len(schedule)]
            sched_idx += 1
            try:
                d_ids, d_cats = next(gens[sub])
            except StopIteration:
                break

            if use_elide:
                d_ids, d_cats = elide_dead_obs_4gram(d_ids, d_cats)

            if use_qmc and len(d_ids) > target_T:
                for w_ids, w_cats in _select_qmc_doc_windows(d_ids, d_cats, target_T, qmc_state, bos_id=bos_id):
                    if stop_evt.is_set():
                        break
                    if not _emit_packed_slot(w_ids, w_cats, ids_buf, cats_buf, free_q, ready_q, stop_evt):
                        return
                continue

            pos = 0
            dn = len(d_ids)
            while pos < dn and not stop_evt.is_set():
                take = min(target_T - fill, dn - pos)
                pack_ids[fill : fill + take] = d_ids[pos : pos + take]
                pack_cats[fill : fill + take] = d_cats[pos : pos + take]
                fill += take
                pos += take
                if fill >= target_T:
                    if not _emit_packed_slot(pack_ids, pack_cats, ids_buf, cats_buf, free_q, ready_q, stop_evt):
                        return
                    fill = 0
    finally:
        shm_ids.close()
        shm_cats.close()


def _primary_worker_main(cfg: dict, free_q, ready_q, stop_evt, res0_p_val):
    """Separate OS process streaming `<data_dir>/sessions.jsonl.gz` into SharedMemory ring."""
    import sys
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        os.nice(5)
    except Exception:
        pass
    this_dir = cfg["this_dir"]
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    from byte_tagger import tag_utf8_bytes

    tok_obj = None
    if cfg.get("tok_json_path"):
        from model import load_micro_tokenizer
        tok_obj = load_micro_tokenizer(cfg["tok_json_path"])

    shm_ids = shared_memory.SharedMemory(name=cfg["shm_ids_name"])
    shm_cats = shared_memory.SharedMemory(name=cfg["shm_cats_name"])
    n_slots = int(cfg["n_slots"])
    target_T = int(cfg["target_T"])
    ids_buf = np.ndarray((n_slots, target_T), dtype=np.uint16, buffer=shm_ids.buf)
    cats_buf = np.ndarray((n_slots, target_T), dtype=np.uint8, buffer=shm_cats.buf)

    gz_path = cfg["gz_path"]
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    seed = int(cfg["seed"])
    bos_id = int(cfg["bos_id"])
    eos_id = int(cfg["eos_id"])
    val_mod = int(cfg.get("val_mod", 33))
    exclude_repos = set(cfg.get("exclude_repos") or ())
    use_qmc = bool(cfg.get("use_qmc", False))
    use_elide = bool(cfg.get("use_elide", False))

    rng = random.Random(seed * 1315423911 + rank * 2654435761 + 31)
    qmc_state = [(seed * 12289 + rank * 811 + 7) & 0xFFFF]
    pack_ids = np.empty(target_T, dtype=np.uint16)
    pack_cats = np.empty(target_T, dtype=np.uint8)
    fill = 0
    epoch = 0

    try:
        while not stop_evt.is_set():
            emitted_in_epoch = 0
            offset = (rank + epoch) % world
            try:
                with gzip.open(gz_path, "rb") as f:
                    for idx, raw in enumerate(f):
                        if stop_evt.is_set():
                            return
                        if (idx % world) != offset:
                            continue
                        try:
                            obj = json.loads(raw)
                        except Exception:
                            continue
                        rep = canon_repo_name(obj.get("repo_key") or obj.get("repo") or obj.get("repository") or "")
                        if rep and (rep in exclude_repos or is_val_repo(rep, val_mod)):
                            continue
                        res = obj.get("resolved")
                        if res in (0, False):
                            p0 = float(res0_p_val.value)
                            if p0 < 1.0 and rng.random() > p0:
                                continue
                        txt = obj.get("text") or ""
                        if len(txt) < 32:
                            continue
                        enc = _encode_doc_with_cats(txt, tok_obj, tag_utf8_bytes, bos_id, eos_id)
                        if enc is None:
                            continue
                        d_ids, d_cats = enc
                        if use_elide:
                            d_ids, d_cats = elide_dead_obs_4gram(d_ids, d_cats)
                        emitted_in_epoch += 1
                        if use_qmc and len(d_ids) > target_T:
                            for w_ids, w_cats in _select_qmc_doc_windows(d_ids, d_cats, target_T, qmc_state, bos_id=bos_id):
                                if stop_evt.is_set():
                                    return
                                if not _emit_packed_slot(w_ids, w_cats, ids_buf, cats_buf, free_q, ready_q, stop_evt):
                                    return
                            continue
                        pos = 0
                        dn = len(d_ids)
                        while pos < dn and not stop_evt.is_set():
                            take = min(target_T - fill, dn - pos)
                            pack_ids[fill : fill + take] = d_ids[pos : pos + take]
                            pack_cats[fill : fill + take] = d_cats[pos : pos + take]
                            fill += take
                            pos += take
                            if fill >= target_T:
                                if not _emit_packed_slot(pack_ids, pack_cats, ids_buf, cats_buf, free_q, ready_q, stop_evt):
                                    return
                                fill = 0
            except Exception:
                time.sleep(0.05)

            # Tiny-dataset fallback (e.g. 2-doc synthetic preflight where stride/val_mod filtered all)
            if emitted_in_epoch == 0 and not stop_evt.is_set():
                val_mod = 0
                exclude_repos.clear()
                offset = 0
                world = 1
                time.sleep(0.02)
            epoch += 1
    finally:
        shm_ids.close()
        shm_cats.close()


class PrimaryByteWindowStream:
    """Zero-GIL multiprocess SHM primary `/data/train` streamer yielding `(ids_u16, cats_u8)`."""

    def __init__(
        self,
        train_dir: str,
        *,
        bos_id: int,
        eos_id: int,
        rank: int,
        world: int,
        seed: int = 0,
        target_T: int = 65536,
        max_queue: int = 24,
        val_mod: int = 33,
        exclude_repos_canon=None,
        res0_keep_p: float = 0.60,
        tok_json_path: str = None,
        use_qmc: bool = False,
        use_elide: bool = False,
    ):
        self.target_T = int(target_T)
        self.n_slots = max(4, int(max_queue))
        self.gz_path = find_primary_gz(train_dir)
        self.enabled = self.gz_path is not None
        self._proc = None
        self._shm_ids = None
        self._shm_cats = None
        self._closed = False
        self.delivered = 0

        if not self.enabled:
            return

        ctx = mp.get_context("spawn")
        self._stop_evt = ctx.Event()
        self._res0_p = ctx.Value("d", float(res0_keep_p))
        self._free_q = ctx.Queue(maxsize=self.n_slots + 2)
        self._ready_q = ctx.Queue(maxsize=self.n_slots + 2)

        self._shm_ids = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 2)
        self._shm_cats = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T)
        self._ids_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint16, buffer=self._shm_ids.buf)
        self._cats_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint8, buffer=self._shm_cats.buf)

        for s in range(self.n_slots):
            self._free_q.put(s)

        cfg = {
            "this_dir": os.path.dirname(os.path.abspath(__file__)),
            "shm_ids_name": self._shm_ids.name,
            "shm_cats_name": self._shm_cats.name,
            "n_slots": self.n_slots,
            "target_T": self.target_T,
            "gz_path": self.gz_path,
            "rank": int(rank),
            "world": max(1, int(world)),
            "seed": int(seed),
            "bos_id": int(bos_id),
            "eos_id": int(eos_id),
            "val_mod": int(val_mod),
            "exclude_repos": list(exclude_repos_canon or ()),
            "tok_json_path": tok_json_path,
            "use_qmc": bool(use_qmc),
            "use_elide": bool(use_elide),
        }
        self._proc = ctx.Process(
            target=_primary_worker_main,
            args=(cfg, self._free_q, self._ready_q, self._stop_evt, self._res0_p),
            daemon=True,
        )
        self._proc.start()

    def set_res0_keep_p(self, p: float):
        if self.enabled and not self._closed:
            self._res0_p.value = float(p)

    def get_window(self, timeout: float = 30.0):
        if not self.enabled or self._closed:
            raise RuntimeError("PrimaryByteWindowStream not running")
        slot = self._ready_q.get(block=True, timeout=timeout)
        ids = self._ids_view[slot].copy()
        cats = self._cats_view[slot].copy()
        self._free_q.put(slot)
        self.delivered += 1
        return ids, cats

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


class ExtraByteWindowStream:
    """Zero-GIL multiprocess SHM window feeder yielding `(ids_u16, cats_u8)` on CPU."""

    def __init__(
        self,
        train_dir: str,
        *,
        bos_id: int,
        eos_id: int,
        rank: int,
        world: int,
        seed: int = 0,
        discovered_info: dict = None,
        exclude_repos_canon=None,
        val_mod: int = 33,
        max_queue: int = 24,
        target_T: int = 65536,
        lang_sorted_stride: int = 2,
        tok_json_path: str = None,
        use_qmc: bool = False,
        use_elide: bool = False,
    ):
        self.target_T = int(target_T)
        self.n_slots = max(4, int(max_queue))
        self.info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
        self.enabled = bool(self.info.get("weights"))
        self._proc = None
        self._shm_ids = None
        self._shm_cats = None
        self._closed = False
        self.delivered = 0

        if not self.enabled:
            return

        ctx = mp.get_context("spawn")
        self._stop_evt = ctx.Event()
        self._free_q = ctx.Queue(maxsize=self.n_slots + 2)
        self._ready_q = ctx.Queue(maxsize=self.n_slots + 2)

        self._shm_ids = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T * 2)
        self._shm_cats = shared_memory.SharedMemory(create=True, size=self.n_slots * self.target_T)
        self._ids_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint16, buffer=self._shm_ids.buf)
        self._cats_view = np.ndarray((self.n_slots, self.target_T), dtype=np.uint8, buffer=self._shm_cats.buf)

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
