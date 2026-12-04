"""Orthogonal Cartesia-2026 Byte-Level Dynamic Chunking (H-Net) around the frozen 12L x 1024D Inkling2Mini trunk.

Implements:
  - `ByteTokenizer` (`V=320`, raw UTF-8 bytes `0..255`, `bos_id=256`, `eos_id=257`, exact multi-byte UTF-8
    `token_offsets` matching `nanotb/appl.py:decode_offsets` and `nanotb/score.py:model_output_mask`)
  - `ToolArgsByteTagger` (exact 9-category `0..8` byte-level tagger + 8-byte prequential copy/synth + hindsight
    copy_src + `find_first_asst_pos`)
  - `extract_byte_corpus_parallel` (Arrow `PackedBytes.raw_bytes` parallel `merged.u16` builder)
  - `causal_affine_scan` (`@torch.library.custom_op` `CHUNK=256` 3-pass tiled Triton CUDA parallel scan +
    2-level vectorized CPU chunked scan, `<eos>`-isolated, exact adjoint backward)
  - `ByteScanBlock` (depthwise causal short-conv + multi-timescale causal affine scan + gated SwiGLU)
  - `ByteSlidingAttnBlock` (asymmetric `D_0` byte-level sliding-window attention `W=256, rel_ext=256` reusing SM90
    `inkling_attn_fused`)
  - `ByteHNetInkling` (1-stage or 2-stage H-Net supporting both Cartesia-2026 End-of-Chunk Predictive+Cosine
    Router + Mean+End pooling and 2025 LH-Net cosine-only baseline, wrapping the untouched `Inkling2Mini` trunk).
"""
import json
import math
import os
import re
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


BYTE_VOCAB_SIZE = 320
BYTE_BOS_ID = 256
BYTE_EOS_ID = 257
_HASH_MUL64 = np.uint64(0x9E3779B97F4A7C15)

_THINK_B = re.compile(rb"<think>.*?</think>", re.S)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.S)
_ARGS_B = re.compile(rb'"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)
_SH_B = b"<|start_header_id|>"
_EH_B = b"<|end_header_id|>"
_EOT_B = b"<|eot_id|>"
_ASST_HDR_B = _SH_B + b"assistant" + _EH_B


_ASCII_1 = [chr(i) if i < 128 else None for i in range(256)]


# ============================================================================== ByteTokenizer (V=320)
class ByteTokenizer:
    """Lossless raw UTF-8 byte tokenizer (`0..255` bytes, `256=BOS`, `257=EOS`, `V=320`)."""

    is_byte_tokenizer = True

    def __init__(self, vocab_size: int = BYTE_VOCAB_SIZE, bos_id: int = BYTE_BOS_ID, eos_id: int = BYTE_EOS_ID):
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.pat_str = ""
        self.special_tokens = {
            "<|begin_of_text|>": self.bos_id,
            "<|end_of_text|>": self.eos_id,
        }
        self.system_bodies = {}
        pb = [bytes([i]) if i < 256 else b"" for i in range(self.vocab_size)]
        self.pb = pb
        self.pb_lens = np.asarray([len(b) for b in pb], dtype=np.int32)

    def encode(self, text: str) -> list:
        if not text:
            return []
        return list(text.encode("utf-8"))

    def encode_to_numpy(self, text: str) -> np.ndarray:
        if not text:
            return np.empty(0, dtype=np.uint16)
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return [list(t.encode("utf-8")) if t else [] for t in texts]

    def decode(self, ids) -> str:
        if isinstance(ids, np.ndarray):
            arr = ids[(ids >= 0) & (ids < 256)].astype(np.uint8, copy=False)
            return arr.tobytes().decode("utf-8", errors="replace")
        n = len(ids)
        if n == 1:
            t0 = ids[0]
            if 0 <= t0 < 128:
                return _ASCII_1[t0]
        elif n == 2:
            t0, t1 = ids[0], ids[1]
            if 0 <= t0 < 128 and 0 <= t1 < 128:
                return _ASCII_1[t0] + _ASCII_1[t1]
        elif n == 0:
            return ""
        return bytes(int(i) for i in ids if 0 <= int(i) < 256).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return b[0] if len(b) == 1 else None

    def token_offsets(self, text: str) -> np.ndarray:
        """Exact byte->char offsets matching `nanotb/appl.py:decode_offsets` and `nanotb/score.py:model_output_mask`.

        Every UTF-8 byte of Python codepoint `text[c]` receives `(c, c + 1)`, so multi-byte UTF-8 continuation
        bytes never drop out of `offsets[:, 1] > offsets[:, 0]`.
        """
        if not text:
            return np.empty((0, 2), dtype=np.int64)
        if text.isascii():
            n = len(text)
            a = np.arange(n, dtype=np.int64)
            return np.stack([a, a + 1], axis=1)
        raw = text.encode("utf-8")
        b_arr = np.frombuffer(raw, dtype=np.uint8)
        is_lead = (b_arr & 0xC0) != 0x80
        c_idx = np.cumsum(is_lead, dtype=np.int64) - 1
        return np.stack([c_idx, c_idx + 1], axis=1)

    def save(self, path: str):
        payload = {
            "type": "byte_v1",
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            vocab_size=int(payload.get("vocab_size", BYTE_VOCAB_SIZE)),
            bos_id=int(payload.get("bos_id", BYTE_BOS_ID)),
            eos_id=int(payload.get("eos_id", BYTE_EOS_ID)),
        )


# ============================================================================== ToolArgsByteTagger
class ToolArgsByteTagger:
    """Exact 9-category (`0..8`) byte-level tagger + 8-byte prequential copy/synth + hindsight copy_src."""

    def __init__(self, tok: ByteTokenizer):
        self.tok = tok
        self.bos_id = int(tok.bos_id)
        self.eos_id = int(tok.eos_id)
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.enabled = True
        self.sh_id = None
        self.eh_id = None
        self.eot_id = None
        self.asst_ids = []
        self.phi_arr = np.full(tok.vocab_size, -1, dtype=np.int64)
        self.bij_lut = np.arange(tok.vocab_size, dtype=np.int64)
        self.canon_lut = np.arange(tok.vocab_size, dtype=np.int64)
        self.conj_stats = {"n_pairs": 0, "n_byte_mode": 1}

    def find_first_asst_pos(self, head: np.ndarray) -> int:
        if len(head) == 0:
            return -1
        off = 1 if int(head[0]) == self.bos_id else 0
        raw = np.clip(head[off:], 0, 255).astype(np.uint8, copy=False).tobytes()
        pos = raw.find(_ASST_HDR_B)
        return (off + pos) if pos >= 0 else -1

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        off = 1 if int(ids_no_eos[0]) == self.bos_id else 0
        if off >= n_ids:
            return np.full(out_len, 6, dtype=np.uint8)
        raw_u8 = np.clip(ids_no_eos[off:], 0, 255).astype(np.uint8, copy=False)
        raw_b = raw_u8.tobytes()
        n_b = len(raw_b)

        first_sh = raw_b.find(_SH_B)
        if first_sh < 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pos = first_sh
        len_sh = len(_SH_B)
        len_eh = len(_EH_B)
        len_eot = len(_EOT_B)

        while pos >= 0 and pos < n_b:
            eh_pos = raw_b.find(_EH_B, pos + len_sh, pos + len_sh + 32)
            if eh_pos < 0:
                pos = raw_b.find(_SH_B, pos + len_sh)
                continue
            role = raw_b[pos + len_sh : eh_pos]
            c_start = eh_pos + len_eh
            eot_pos = raw_b.find(_EOT_B, c_start)
            if eot_pos >= 0:
                body_end = eot_pos
                q_end = eot_pos + len_eot
                next_pos = raw_b.find(_SH_B, q_end)
            else:
                body_end = n_b
                q_end = n_b
                next_pos = -1

            if role == b"assistant":
                full_cat[off + c_start : off + q_end] = 4
                if body_end > c_start:
                    body = raw_b[c_start:body_end]
                    tpos = 1 if body.startswith(b"\n") else 0
                    if body.startswith(b"<think>", tpos):
                        mt = _THINK_B.match(body, tpos)
                        tpos = mt.end() if mt else len(body)
                    if tpos > 0:
                        full_cat[off + c_start : off + c_start + tpos] = 3
                    for m in _TOOL_B.finditer(body, tpos):
                        full_cat[off + c_start + m.start() : off + c_start + m.end()] = 5
                    for m in _ARGS_B.finditer(body, tpos):
                        full_cat[off + c_start + m.start(1) : off + c_start + m.end(1)] = 6
            elif role == b"user":
                full_cat[off + c_start : off + q_end] = 2
            elif role == b"system":
                full_cat[off + c_start : off + q_end] = 1

            pos = next_pos

        # Exact 8-byte sliding-window prequential split (`6=args_synth` vs `7=args_copy`) + `8=copy_src`
        # (8 bytes ≈ 2 BPE tokens, matching `ToolArgsTokenTagger`'s 2-gram prequential granularity)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= off + 7]
        if len(arg_pos) > 0 and n_b >= 8:
            # Build exact uint64 8-byte keys at every byte offset `0 .. n_b - 8` via 8 zero-copy strided views
            k64 = np.empty(n_b - 7, dtype=np.uint64)
            for r in range(8):
                m = (n_b - r) // 8
                if m > 0:
                    k64[r : r + m * 8 : 8] = np.frombuffer(raw_u8[r : r + m * 8], dtype=np.uint64)
            i_arg = arg_pos - off - 7
            arg_keys = k64[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            if n_b >= 4096 and U <= 65536:
                shift = np.uint64(46 if U > 8192 else 48)
                tbl_sz = 1 << (64 - int(shift))
                bloom = np.zeros(tbl_sz, dtype=np.uint8)
                bloom[(uniq_keys * _HASH_MUL64) >> shift] = 1
                cand = np.flatnonzero(bloom[(k64 * _HASH_MUL64) >> shift])
                if len(cand) > 0:
                    kc = k64[cand]
                    ic = np.searchsorted(uniq_keys, kc)
                    m_hit = (ic < U) & (uniq_keys[np.minimum(ic, U - 1)] == kc)
                    q_c = cand[m_hit]
                    u_c = ic[m_hit]
                else:
                    q_c = np.empty(0, dtype=np.int64)
                    u_c = np.empty(0, dtype=np.int64)
            else:
                idx_c = np.searchsorted(uniq_keys, k64)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == k64)
                q_c = np.flatnonzero(hit_c)
                u_c = idx_c[q_c]

            first_q = np.full(U, n_b + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                if len(valid_qc) > 0:
                    src_mask = np.zeros(n_b, dtype=bool)
                    for delta in range(8):
                        src_mask[valid_qc + delta] = True
                    cat_b = full_cat[off : off + n_b]
                    cat_b[src_mask & ((cat_b == 0) | (cat_b == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


# ============================================================================== Parallel Raw-Byte Corpus Extractor
def extract_byte_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec,
    ctok: ByteTokenizer,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    pick_dir_fn,
):
    """Extracts raw UTF-8 bytes directly from Arrow `PackedBytes` into `merged.u16` across all `world` ranks.

    No UTF-8 string decode/encode roundtrip and no BPE training: ~3-5s on 8 ranks for all 48,035 sessions (8.34 GB).
    """
    t0 = time.perf_counter()
    n_total = len(src_offs)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    if 0 < int(getattr(args, "max_steps", 0)) <= 16 and int(getattr(args, "seq_len", 32768)) < 8192:
        n_use = min(n_total, max(96, int(args.max_steps) * int(args.batch) * 10))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)
    else:
        n_use = n_total
        doc_indices = np.arange(n_total, dtype=np.int64)
    # Estimate ~4.5 bytes per source token * 3 bytes (merged.u16 + merged_cats.u8)
    est_bytes = int(len(src_toks) * (n_use / max(1, n_total)) * 4.5 * 3.0)

    tmp_dir_bcast = [None]
    if rank == 0:
        tmp_dir_bcast[0] = pick_dir_fn(est_bytes, args.out)
    if use_ddp:
        dist.broadcast_object_list(tmp_dir_bcast, src=0)
    tmp_dir = tmp_dir_bcast[0]
    os.makedirs(tmp_dir, exist_ok=True)

    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[int(bounds[rank]) : int(bounds[rank + 1])]

    shard_bin = os.path.join(tmp_dir, f"shard_{rank}.u16")
    local_lens = []
    local_indices = []
    local_toks = 0
    packed = src_dec._packed
    src_eos = src_dec.eos_id

    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_thr = max(1, min(6, n_cpu // max(1, world)))
    try:
        import pyarrow as _pa_ex
        _pa_ex.set_cpu_count(2)
    except Exception:
        pass

    def _extract_one(idx_np):
        i = int(idx_np)
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        has_eos = (shi > slo) and (int(src_toks[shi - 1]) == src_eos)
        lo = slo
        hi = shi - int(has_eos)
        if hi <= lo:
            return None
        raw_b = packed.raw_bytes(src_toks[lo:hi])
        if not raw_b:
            return None
        u8 = np.frombuffer(raw_b, dtype=np.uint8)
        n_out = len(u8) + int(has_eos)
        arr = np.empty(n_out, dtype=np.uint16)
        arr[: len(u8)] = u8
        if has_eos:
            arr[-1] = eos_id
        return i, n_out, arr.tobytes()

    with open(shard_bin, "wb") as fb:
        buf = bytearray()
        if n_thr > 1 and len(my_docs) >= 16:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=n_thr) as ex:
                for b0 in range(0, len(my_docs), 128):
                    for item in ex.map(_extract_one, my_docs[b0 : b0 + 128]):
                        if item is None:
                            continue
                        i, n_out, raw_u16 = item
                        buf += raw_u16
                        local_lens.append(n_out)
                        local_indices.append(i)
                        local_toks += n_out
                        if len(buf) >= (16 << 20):
                            fb.write(buf)
                            buf.clear()
        else:
            for idx_np in my_docs:
                item = _extract_one(idx_np)
                if item is None:
                    continue
                i, n_out, raw_u16 = item
                buf += raw_u16
                local_lens.append(n_out)
                local_indices.append(i)
                local_toks += n_out
                if len(buf) >= (16 << 20):
                    fb.write(buf)
                    buf.clear()
        if buf:
            fb.write(buf)
            buf.clear()

    meta_local = (local_indices, local_lens, local_toks)
    if use_ddp:
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, meta_local)
    else:
        gathered = [meta_local]

    rank_toks = [int(g[2]) for g in gathered]
    rank_start = [0]
    for c in rank_toks[:-1]:
        rank_start.append(rank_start[-1] + c)
    total_toks = sum(rank_toks)

    merged_bin = os.path.join(tmp_dir, "merged.u16")
    if rank == 0:
        with open(merged_bin, "wb") as fm:
            fm.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

    my_off_bytes = rank_start[rank] * 2
    if rank_toks[rank] > 0:
        fd_out = os.open(merged_bin, os.O_WRONLY)
        try:
            with open(shard_bin, "rb") as fs:
                cur_off = my_off_bytes
                while True:
                    chunk = fs.read(16 << 20)
                    if not chunk:
                        break
                    os.pwrite(fd_out, chunk, cur_off)
                    cur_off += len(chunk)
        finally:
            os.close(fd_out)
    try:
        os.unlink(shard_bin)
    except OSError:
        pass
    if use_ddp:
        dist.barrier()

    all_indices = []
    all_lens = []
    for g in gathered:
        all_indices.extend(g[0])
        all_lens.extend(g[1])

    lens_np = np.asarray(all_lens, dtype=np.int64)
    ends = np.cumsum(lens_np, dtype=np.int64)
    starts = ends - lens_np
    new_offs = np.stack([starts, ends], axis=1)
    toks_mmap = np.memmap(merged_bin, dtype=np.uint16, mode="r", shape=(total_toks,))

    elapsed = time.perf_counter() - t0
    return toks_mmap, new_offs, all_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round((total_toks / max(1, world)) / max(1e-6, elapsed) / 1e6, 2),
        "threads_per_rank": 1,
        "tmp_dir": tmp_dir,
    }


# ============================================================================== Causal Affine Scan (`CHUNK=256` Triton + CPU)
_SCAN_CHUNK = 256
_SCAN_BD = 64

if _HAS_TRITON:
    @triton.jit
    def _scan_chunk_fwd_kern(
        X_ptr, A_ptr, HL_ptr, PA_ptr, AC_ptr, BC_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        h = tl.zeros([BD], dtype=tl.float32)
        pa = tl.full([BD], 1.0, dtype=tl.float32)
        base_t = m * CHUNK

        for i in range(CHUNK):
            t = base_t + i
            in_t = t < N
            mask = d_mask & in_t
            off = t * D + d_offs
            xt = tl.load(X_ptr + off, mask=mask, other=0.0).to(tl.float32)
            at = tl.load(A_ptr + off, mask=mask, other=1.0).to(tl.float32)
            h_new = at * h + xt
            pa_new = at * pa
            h = tl.where(mask, h_new, h)
            pa = tl.where(mask, pa_new, pa)
            tl.store(HL_ptr + off, h, mask=mask)
            tl.store(PA_ptr + off, pa, mask=mask)

        c_off = m * D + d_offs
        tl.store(AC_ptr + c_off, pa, mask=d_mask)
        tl.store(BC_ptr + c_off, h, mask=d_mask)

    @triton.jit
    def _scan_carry_fwd_kern(
        AC_ptr, BC_ptr, CARRY_ptr,
        M, D,
        BD: tl.constexpr,
    ):
        db = tl.program_id(0)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        c = tl.zeros([BD], dtype=tl.float32)
        for m in range(M):
            off = m * D + d_offs
            tl.store(CARRY_ptr + off, c, mask=d_mask)
            am = tl.load(AC_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            bm = tl.load(BC_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            c = am * c + bm

    @triton.jit
    def _scan_add_carry_fwd_kern(
        HL_ptr, PA_ptr, CARRY_ptr, OUT_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D
        carry = tl.load(CARRY_ptr + m * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        base_t = m * CHUNK
        for i in range(CHUNK):
            t = base_t + i
            mask = d_mask & (t < N)
            off = t * D + d_offs
            hl = tl.load(HL_ptr + off, mask=mask, other=0.0).to(tl.float32)
            pa = tl.load(PA_ptr + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(OUT_ptr + off, hl + pa * carry, mask=mask)

    @triton.jit
    def _scan_chunk_bwd_kern(
        DH_ptr, A_ptr, GL_ptr, SA_ptr, AC_ptr, BC_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        g = tl.zeros([BD], dtype=tl.float32)
        sa = tl.full([BD], 1.0, dtype=tl.float32)
        base_t = m * CHUNK

        for ri in range(CHUNK):
            i = CHUNK - 1 - ri
            t = base_t + i
            in_t = t < N
            mask = d_mask & in_t
            off = t * D + d_offs
            dht = tl.load(DH_ptr + off, mask=mask, other=0.0).to(tl.float32)
            an_mask = d_mask & ((t + 1) < N)
            ant = tl.load(A_ptr + (t + 1) * D + d_offs, mask=an_mask, other=0.0).to(tl.float32)
            g_new = dht + ant * g
            sa_new = ant * sa
            g = tl.where(mask, g_new, g)
            sa = tl.where(mask, sa_new, sa)
            tl.store(GL_ptr + off, g, mask=mask)
            tl.store(SA_ptr + off, sa, mask=mask)

        c_off = m * D + d_offs
        tl.store(AC_ptr + c_off, sa, mask=d_mask)
        tl.store(BC_ptr + c_off, g, mask=d_mask)

    @triton.jit
    def _scan_carry_bwd_kern(
        AC_ptr, BC_ptr, CARRY_ptr,
        M, D,
        BD: tl.constexpr,
    ):
        db = tl.program_id(0)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        c = tl.zeros([BD], dtype=tl.float32)
        for rm in range(M):
            m = M - 1 - rm
            off = m * D + d_offs
            tl.store(CARRY_ptr + off, c, mask=d_mask)
            am = tl.load(AC_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            bm = tl.load(BC_ptr + off, mask=d_mask, other=0.0).to(tl.float32)
            c = bm + am * c

    @triton.jit
    def _scan_finish_bwd_kern(
        GL_ptr, SA_ptr, CARRY_ptr, H_ptr, DX_ptr, DA_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D
        carry = tl.load(CARRY_ptr + m * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        base_t = m * CHUNK
        for i in range(CHUNK):
            t = base_t + i
            in_t = t < N
            mask = d_mask & in_t
            off = t * D + d_offs
            gl = tl.load(GL_ptr + off, mask=mask, other=0.0).to(tl.float32)
            sa = tl.load(SA_ptr + off, mask=mask, other=0.0).to(tl.float32)
            g = gl + sa * carry
            prev_mask = d_mask & (t > 0) & in_t
            h_prev = tl.load(H_ptr + (t - 1) * D + d_offs, mask=prev_mask, other=0.0).to(tl.float32)
            tl.store(DX_ptr + off, g, mask=mask)
            tl.store(DA_ptr + off, g * h_prev, mask=mask)


def _cpu_scan_fwd(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Exact 2-level vectorized chunked FP32 scan on CPU (`h[t] = a[t] * h[t-1] + x[t]`)."""
    N, D = x.shape
    if N == 0:
        return x.clone()
    C = 128
    M = (N + C - 1) // C
    N_pad = M * C
    if N_pad > N:
        xp = F.pad(x.float(), (0, 0, 0, N_pad - N), value=0.0).view(M, C, D)
        ap = F.pad(a.float(), (0, 0, 0, N_pad - N), value=0.0).view(M, C, D)
    else:
        xp = x.float().view(M, C, D)
        ap = a.float().view(M, C, D)

    hl = torch.empty_like(xp)
    pa = torch.empty_like(ap)
    hl[:, 0] = xp[:, 0]
    pa[:, 0] = ap[:, 0]
    for i in range(1, C):
        ai = ap[:, i]
        hl[:, i] = ai * hl[:, i - 1] + xp[:, i]
        pa[:, i] = ai * pa[:, i - 1]

    if M > 1:
        ac = pa[:, -1]
        bc = hl[:, -1]
        carries = torch.empty((M, D), dtype=torch.float32, device=x.device)
        c = torch.zeros((D,), dtype=torch.float32, device=x.device)
        for m in range(M):
            carries[m] = c
            c = ac[m] * c + bc[m]
        out = hl + pa * carries[:, None, :]
    else:
        out = hl
    return out.reshape(N_pad, D)[:N].contiguous()


def _cpu_scan_bwd(dh: torch.Tensor, a: torch.Tensor, h: torch.Tensor):
    """Exact 2-level vectorized chunked FP32 adjoint scan on CPU."""
    N, D = dh.shape
    if N == 0:
        return dh.clone(), dh.clone()
    C = 128
    M = (N + C - 1) // C
    N_pad = M * C
    a_next = torch.empty_like(a, dtype=torch.float32)
    if N > 1:
        a_next[:-1] = a[1:].float()
    a_next[-1] = 0.0

    if N_pad > N:
        dhp = F.pad(dh.float(), (0, 0, 0, N_pad - N), value=0.0).view(M, C, D)
        anp = F.pad(a_next, (0, 0, 0, N_pad - N), value=0.0).view(M, C, D)
    else:
        dhp = dh.float().view(M, C, D)
        anp = a_next.view(M, C, D)

    gl = torch.empty_like(dhp)
    sa = torch.empty_like(anp)
    gl[:, -1] = dhp[:, -1]
    sa[:, -1] = anp[:, -1]
    for i in range(C - 2, -1, -1):
        ani = anp[:, i]
        gl[:, i] = dhp[:, i] + ani * gl[:, i + 1]
        sa[:, i] = ani * sa[:, i + 1]

    if M > 1:
        ac = sa[:, 0]
        bc = gl[:, 0]
        carries = torch.empty((M, D), dtype=torch.float32, device=dh.device)
        c = torch.zeros((D,), dtype=torch.float32, device=dh.device)
        for m in range(M - 1, -1, -1):
            carries[m] = c
            c = bc[m] + ac[m] * c
        g = (gl + sa * carries[:, None, :]).reshape(N_pad, D)[:N].contiguous()
    else:
        g = gl.reshape(N_pad, D)[:N].contiguous()

    h_prev = torch.zeros_like(h, dtype=torch.float32)
    if N > 1:
        h_prev[1:] = h[:-1].float()
    da = (g * h_prev).contiguous()
    return g, da


if not (hasattr(torch.ops, "hnet_bytes") and hasattr(torch.ops.hnet_bytes, "causal_affine_scan_fwd")):
    @torch.library.custom_op("hnet_bytes::causal_affine_scan_fwd", mutates_args=())
    def _causal_affine_scan_fwd_op(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Computes exact FP32 causal recurrence `h[t] = a[t] * h[t-1] + x[t]`."""
        x_c = x.contiguous()
        a_c = a.contiguous()
        N, D = x_c.shape
        if N == 0:
            return torch.empty((0, D), dtype=torch.float32, device=x_c.device)
        if x_c.is_cuda and _HAS_TRITON:
            C = _SCAN_CHUNK
            BD = _SCAN_BD
            M = (N + C - 1) // C
            nd = (D + BD - 1) // BD
            hl = torch.empty((N, D), dtype=torch.float32, device=x_c.device)
            pa = torch.empty((N, D), dtype=torch.float32, device=x_c.device)
            ac = torch.empty((M, D), dtype=torch.float32, device=x_c.device)
            bc = torch.empty((M, D), dtype=torch.float32, device=x_c.device)
            car = torch.empty((M, D), dtype=torch.float32, device=x_c.device)
            out = torch.empty((N, D), dtype=torch.float32, device=x_c.device)
            _scan_chunk_fwd_kern[(M, nd)](x_c, a_c, hl, pa, ac, bc, N, D, CHUNK=C, BD=BD)
            _scan_carry_fwd_kern[(nd,)](ac, bc, car, M, D, BD=BD)
            _scan_add_carry_fwd_kern[(M, nd)](hl, pa, car, out, N, D, CHUNK=C, BD=BD)
            return out
        return _cpu_scan_fwd(x_c, a_c)

    @_causal_affine_scan_fwd_op.register_fake
    def _causal_affine_scan_fwd_fake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.empty(x.shape, dtype=torch.float32, device=x.device)

    @torch.library.custom_op("hnet_bytes::causal_affine_scan_bwd", mutates_args=())
    def _causal_affine_scan_bwd_op(dh: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dh_c = dh.contiguous()
        a_c = a.contiguous()
        h_c = h.contiguous()
        N, D = dh_c.shape
        if N == 0:
            z = torch.empty((0, D), dtype=torch.float32, device=dh_c.device)
            return z, z.clone()
        if dh_c.is_cuda and _HAS_TRITON:
            C = _SCAN_CHUNK
            BD = _SCAN_BD
            M = (N + C - 1) // C
            nd = (D + BD - 1) // BD
            gl = torch.empty((N, D), dtype=torch.float32, device=dh_c.device)
            sa = torch.empty((N, D), dtype=torch.float32, device=dh_c.device)
            ac = torch.empty((M, D), dtype=torch.float32, device=dh_c.device)
            bc = torch.empty((M, D), dtype=torch.float32, device=dh_c.device)
            car = torch.empty((M, D), dtype=torch.float32, device=dh_c.device)
            dx = torch.empty((N, D), dtype=torch.float32, device=dh_c.device)
            da = torch.empty((N, D), dtype=torch.float32, device=dh_c.device)
            _scan_chunk_bwd_kern[(M, nd)](dh_c, a_c, gl, sa, ac, bc, N, D, CHUNK=C, BD=BD)
            _scan_carry_bwd_kern[(nd,)](ac, bc, car, M, D, BD=BD)
            _scan_finish_bwd_kern[(M, nd)](gl, sa, car, h_c, dx, da, N, D, CHUNK=C, BD=BD)
            return dx, da
        return _cpu_scan_bwd(dh_c, a_c, h_c)

    @_causal_affine_scan_bwd_op.register_fake
    def _causal_affine_scan_bwd_fake(dh: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(dh.shape, dtype=torch.float32, device=dh.device),
            torch.empty(a.shape, dtype=torch.float32, device=a.device),
        )

    def _causal_affine_scan_setup_ctx(ctx, inputs, output):
        x, a = inputs
        ctx.save_for_backward(a, output)
        ctx.x_dtype = x.dtype
        ctx.a_dtype = a.dtype

    def _causal_affine_scan_backward(ctx, grad_out):
        a, h = ctx.saved_tensors
        dx, da = _causal_affine_scan_bwd_op(grad_out, a, h)
        return dx.to(ctx.x_dtype), da.to(ctx.a_dtype)

    _causal_affine_scan_fwd_op.register_autograd(
        _causal_affine_scan_backward,
        setup_context=_causal_affine_scan_setup_ctx,
    )


def causal_affine_scan(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return torch.ops.hnet_bytes.causal_affine_scan_fwd(x, a)


# ============================================================================== Zero-Intermediate Open-Chunk Prefix Mean (`CHUNK=256` Triton + CPU)
if _HAS_TRITON:
    @triton.jit
    def _open_tile_fwd_kern(
        E_ptr, B_ptr, TS_ptr, TNB_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        acc = tl.zeros([BD], dtype=tl.float32)
        nb = 1.0
        base_t = m * CHUNK
        for i in range(CHUNK):
            t = base_t + i
            in_t = t < N
            mask = d_mask & in_t
            bt = tl.load(B_ptr + t, mask=in_t, other=0).to(tl.int32)
            is_b = bt != 0
            et = tl.load(E_ptr + t * D + d_offs, mask=mask, other=0.0).to(tl.float32)
            acc_next = tl.where(is_b, 0.0, acc + et)
            nb_next = tl.where(is_b, 0.0, nb)
            acc = tl.where(in_t, acc_next, acc)
            nb = tl.where(in_t, nb_next, nb)

        tl.store(TS_ptr + m * D + d_offs, acc, mask=d_mask)
        if db == 0:
            tl.store(TNB_ptr + m, nb)

    @triton.jit
    def _open_out_fwd_kern(
        E_ptr, B_ptr, CNT_ptr, CARRY_ptr, OUT_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D
        acc = tl.load(CARRY_ptr + m * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        base_t = m * CHUNK
        for i in range(CHUNK):
            t = base_t + i
            in_t = t < N
            mask = d_mask & in_t
            bt = tl.load(B_ptr + t, mask=in_t, other=0).to(tl.int32)
            is_b = bt != 0
            et = tl.load(E_ptr + t * D + d_offs, mask=mask, other=0.0).to(tl.float32)
            cnt = tl.load(CNT_ptr + t, mask=in_t, other=1).to(tl.float32)
            acc_next = tl.where(is_b, 0.0, acc + et)
            acc = tl.where(in_t, acc_next, acc)
            out_v = tl.where(is_b, 0.0, acc / cnt)
            tl.store(OUT_ptr + t * D + d_offs, out_v, mask=mask)

    @triton.jit
    def _open_tile_bwd_kern(
        DZ_ptr, B_ptr, CNT_ptr, BTS_ptr, BTNB_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D

        acc = tl.zeros([BD], dtype=tl.float32)
        nb = 1.0
        base_t = m * CHUNK
        for ri in range(CHUNK):
            t = base_t + (CHUNK - 1 - ri)
            in_t = t < N
            mask = d_mask & in_t
            bt = tl.load(B_ptr + t, mask=in_t, other=0).to(tl.int32)
            is_b = bt != 0
            dzt = tl.load(DZ_ptr + t * D + d_offs, mask=mask, other=0.0).to(tl.float32)
            cnt = tl.load(CNT_ptr + t, mask=in_t, other=1).to(tl.float32)
            acc_next = tl.where(is_b, 0.0, acc + dzt / cnt)
            nb_next = tl.where(is_b, 0.0, nb)
            acc = tl.where(in_t, acc_next, acc)
            nb = tl.where(in_t, nb_next, nb)

        tl.store(BTS_ptr + m * D + d_offs, acc, mask=d_mask)
        if db == 0:
            tl.store(BTNB_ptr + m, nb)

    @triton.jit
    def _open_out_bwd_kern(
        DZ_ptr, B_ptr, CNT_ptr, BCARRY_ptr, DE_ptr,
        N, D,
        CHUNK: tl.constexpr, BD: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        db = tl.program_id(1)
        d_offs = (db * BD + tl.arange(0, BD)).to(tl.int64)
        d_mask = d_offs < D
        acc = tl.load(BCARRY_ptr + m * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        base_t = m * CHUNK
        for ri in range(CHUNK):
            t = base_t + (CHUNK - 1 - ri)
            in_t = t < N
            mask = d_mask & in_t
            bt = tl.load(B_ptr + t, mask=in_t, other=0).to(tl.int32)
            is_b = bt != 0
            dzt = tl.load(DZ_ptr + t * D + d_offs, mask=mask, other=0.0).to(tl.float32)
            cnt = tl.load(CNT_ptr + t, mask=in_t, other=1).to(tl.float32)
            acc_next = tl.where(is_b, 0.0, acc + dzt / cnt)
            acc = tl.where(in_t, acc_next, acc)
            out_g = tl.where(is_b, 0.0, acc)
            tl.store(DE_ptr + t * D + d_offs, out_g, mask=mask)


def _cpu_open_prefix_fwd(e: torch.Tensor, prev_bnd: torch.Tensor, cnt_i32: torch.Tensor) -> torch.Tensor:
    N, D = e.shape
    if N == 0:
        return torch.empty((0, D), dtype=torch.float32, device=e.device)
    cs = torch.cat(
        [torch.zeros((1, D), dtype=torch.float64, device=e.device), torch.cumsum(e.double(), dim=0)],
        dim=0,
    )
    z = (cs[1:] - cs.index_select(0, prev_bnd.long() + 1)) / cnt_i32.to(torch.float64).unsqueeze(-1)
    return z.to(torch.float32).contiguous()


def _cpu_open_prefix_bwd(
    dz: torch.Tensor,
    b_u8: torch.Tensor,
    cnt_i32: torch.Tensor,
    next_bnd: torch.Tensor | None = None,
) -> torch.Tensor:
    N, D = dz.shape
    if N == 0:
        return torch.empty((0, D), dtype=torch.float32, device=dz.device)
    b_bool = b_u8 != 0
    if next_bnd is None:
        rev_pos = torch.where(
            b_bool.flip(0),
            torch.arange(N - 1, -1, -1, dtype=torch.int64, device=dz.device),
            torch.full((N,), N, dtype=torch.int64, device=dz.device),
        )
        next_incl = (-torch.cummax(-rev_pos, dim=0).values).flip(0)
        next_bnd = torch.empty_like(next_incl)
        if N > 1:
            next_bnd[:-1] = next_incl[1:]
        next_bnd[-1] = N
    g = torch.where(
        b_bool.unsqueeze(-1),
        torch.zeros((N, D), dtype=torch.float64, device=dz.device),
        dz.double() / cnt_i32.to(torch.float64).unsqueeze(-1),
    )
    gs = torch.cat([torch.zeros((1, D), dtype=torch.float64, device=dz.device), torch.cumsum(g, dim=0)], dim=0)
    de_raw = gs.index_select(0, next_bnd.long()) - gs[:-1]
    return torch.where(b_bool.unsqueeze(-1), torch.zeros_like(de_raw), de_raw).to(torch.float32).contiguous()


if not (hasattr(torch.ops, "hnet_bytes") and hasattr(torch.ops.hnet_bytes, "open_prefix_mean_fwd")):
    @torch.library.custom_op("hnet_bytes::open_prefix_mean_fwd", mutates_args=())
    def _open_prefix_mean_fwd_op(
        e: torch.Tensor, b_u8: torch.Tensor, prev_bnd: torch.Tensor, cnt_i32: torch.Tensor
    ) -> torch.Tensor:
        e_c = e.contiguous()
        b_c = b_u8.contiguous()
        cnt_c = cnt_i32.contiguous()
        N, D = e_c.shape
        if N == 0:
            return torch.empty((0, D), dtype=torch.float32, device=e_c.device)
        if e_c.is_cuda and _HAS_TRITON:
            C = _SCAN_CHUNK
            BD = _SCAN_BD
            M = (N + C - 1) // C
            nd = (D + BD - 1) // BD
            ts = torch.empty((M, D), dtype=torch.float32, device=e_c.device)
            tnb = torch.empty((M,), dtype=torch.float32, device=e_c.device)
            car = torch.empty((M, D), dtype=torch.float32, device=e_c.device)
            out = torch.empty((N, D), dtype=torch.float32, device=e_c.device)
            _open_tile_fwd_kern[(M, nd)](e_c, b_c, ts, tnb, N, D, CHUNK=C, BD=BD)
            tnb_2d = tnb.unsqueeze(-1).expand(M, D).contiguous()
            _scan_carry_fwd_kern[(nd,)](tnb_2d, ts, car, M, D, BD=BD)
            _open_out_fwd_kern[(M, nd)](e_c, b_c, cnt_c, car, out, N, D, CHUNK=C, BD=BD)
            return out
        return _cpu_open_prefix_fwd(e_c, prev_bnd, cnt_c)

    @_open_prefix_mean_fwd_op.register_fake
    def _open_prefix_mean_fwd_fake(
        e: torch.Tensor, b_u8: torch.Tensor, prev_bnd: torch.Tensor, cnt_i32: torch.Tensor
    ) -> torch.Tensor:
        return torch.empty(e.shape, dtype=torch.float32, device=e.device)

    @torch.library.custom_op("hnet_bytes::open_prefix_mean_bwd", mutates_args=())
    def _open_prefix_mean_bwd_op(dz: torch.Tensor, b_u8: torch.Tensor, cnt_i32: torch.Tensor) -> torch.Tensor:
        dz_c = dz.contiguous()
        b_c = b_u8.contiguous()
        cnt_c = cnt_i32.contiguous()
        N, D = dz_c.shape
        if N == 0:
            return torch.empty((0, D), dtype=torch.float32, device=dz_c.device)
        if dz_c.is_cuda and _HAS_TRITON:
            C = _SCAN_CHUNK
            BD = _SCAN_BD
            M = (N + C - 1) // C
            nd = (D + BD - 1) // BD
            bts = torch.empty((M, D), dtype=torch.float32, device=dz_c.device)
            btnb = torch.empty((M,), dtype=torch.float32, device=dz_c.device)
            bcar = torch.empty((M, D), dtype=torch.float32, device=dz_c.device)
            de = torch.empty((N, D), dtype=torch.float32, device=dz_c.device)
            _open_tile_bwd_kern[(M, nd)](dz_c, b_c, cnt_c, bts, btnb, N, D, CHUNK=C, BD=BD)
            btnb_2d = btnb.unsqueeze(-1).expand(M, D).contiguous()
            _scan_carry_bwd_kern[(nd,)](btnb_2d, bts, bcar, M, D, BD=BD)
            _open_out_bwd_kern[(M, nd)](dz_c, b_c, cnt_c, bcar, de, N, D, CHUNK=C, BD=BD)
            return de
        return _cpu_open_prefix_bwd(dz_c, b_c, cnt_c)

    @_open_prefix_mean_bwd_op.register_fake
    def _open_prefix_mean_bwd_fake(dz: torch.Tensor, b_u8: torch.Tensor, cnt_i32: torch.Tensor) -> torch.Tensor:
        return torch.empty(dz.shape, dtype=torch.float32, device=dz.device)

    def _open_prefix_mean_setup_ctx(ctx, inputs, output):
        e, b_u8, _prev_bnd, cnt_i32 = inputs
        ctx.save_for_backward(b_u8, cnt_i32)
        ctx.e_dtype = e.dtype

    def _open_prefix_mean_backward(ctx, grad_out):
        b_u8, cnt_i32 = ctx.saved_tensors
        de = _open_prefix_mean_bwd_op(grad_out, b_u8, cnt_i32)
        return de.to(ctx.e_dtype), None, None, None

    _open_prefix_mean_fwd_op.register_autograd(
        _open_prefix_mean_backward,
        setup_context=_open_prefix_mean_setup_ctx,
    )


class _OpenPrefixMeanCPUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        e: torch.Tensor,
        b_u8: torch.Tensor,
        prev_bnd: torch.Tensor,
        cnt_i32: torch.Tensor,
        idx: torch.Tensor | None,
        chunk_of_outer: torch.Tensor | None,
    ):
        if idx is not None and chunk_of_outer is not None:
            ctx.save_for_backward(b_u8, cnt_i32, idx, chunk_of_outer)
            ctx.has_idx = True
        else:
            ctx.save_for_backward(b_u8, cnt_i32)
            ctx.has_idx = False
        ctx.e_dtype = e.dtype
        return _cpu_open_prefix_fwd(e, prev_bnd, cnt_i32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_idx:
            b_u8, cnt_i32, idx, chunk_of_outer = ctx.saved_tensors
            N = grad_out.shape[0]
            next_bnd = torch.cat([idx, idx.new_tensor([N])]).index_select(0, chunk_of_outer + 1)
        else:
            b_u8, cnt_i32 = ctx.saved_tensors
            next_bnd = None
        de = _cpu_open_prefix_bwd(grad_out, b_u8, cnt_i32, next_bnd=next_bnd)
        return de.to(ctx.e_dtype), None, None, None, None, None


def open_prefix_mean(
    e: torch.Tensor,
    b_bool: torch.Tensor,
    prev_bnd: torch.Tensor,
    idx: torch.Tensor | None = None,
    chunk_of_outer: torch.Tensor | None = None,
) -> torch.Tensor:
    N = e.shape[0]
    b_u8 = b_bool.to(torch.uint8)
    cnt_i32 = (torch.arange(N, dtype=torch.int32, device=e.device) - prev_bnd.to(torch.int32)).clamp(min=1)
    if e.is_cuda:
        return torch.ops.hnet_bytes.open_prefix_mean_fwd(e, b_u8, prev_bnd, cnt_i32)
    return _OpenPrefixMeanCPUFn.apply(e, b_u8, prev_bnd, cnt_i32, idx, chunk_of_outer)


# ============================================================================== Outer Byte Blocks (Scan + Asymmetric Sliding Attn)
def _rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


def _static_sconv_ds(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Exact `<eos>`-isolated causal depthwise k=4 short-conv."""
    N = x.shape[0]
    w0, w1, w2, w3 = w[0].float(), w[1].float(), w[2].float(), w[3].float()
    xf = x.float()
    out = xf * w0
    if N > 1:
        x1 = F.pad(xf[:-1], (0, 0, 1, 0))
        out = out + x1 * (same1.float().unsqueeze(-1) * w1)
    if N > 2:
        x2 = F.pad(xf[:-2], (0, 0, 2, 0))
        out = out + x2 * (same2.float().unsqueeze(-1) * w2)
    if N > 3:
        x3 = F.pad(xf[:-3], (0, 0, 3, 0))
        out = out + x3 * (same3.float().unsqueeze(-1) * w3)
    return out


class ByteScanBlock(nn.Module):
    """Causal multi-timescale byte scan + k=4 short-conv + softcapped SwiGLU block."""

    def __init__(self, dim: int, inter: int, sconv_k: int = 4, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.inter = int(inter)
        self.eps = float(eps)
        self.in_norm = nn.Parameter(torch.ones(dim))
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.v_sconv = nn.Parameter(torch.zeros(sconv_k, dim))
        self.a_bias = nn.Parameter(torch.zeros(dim))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.out_scale = nn.Parameter(torch.ones(dim))

        self.mlp_norm = nn.Parameter(torch.ones(dim))
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)
        self.mlp_sconv = nn.Parameter(torch.zeros(sconv_k, dim))
        self.mlp_scale = nn.Parameter(torch.ones(dim))

    def init_weights(self, gen: torch.Generator, n_outer_blocks: int = 4):
        std_in = 1.0 / math.sqrt(self.dim)
        std_out = std_in / math.sqrt(max(1, 2 * n_outer_blocks))
        self.in_norm.data.fill_(1.0)
        self.mlp_norm.data.fill_(1.0)
        self.out_scale.data.fill_(1.0)
        self.mlp_scale.data.fill_(1.0)
        self.in_proj.weight.data.normal_(0.0, std_in, generator=gen)
        self.out_proj.weight.data.normal_(0.0, std_out, generator=gen)
        self.gate_proj.weight.data.normal_(0.0, std_in, generator=gen)
        self.up_proj.weight.data.normal_(0.0, std_in, generator=gen)
        self.down_proj.weight.data.normal_(0.0, std_out, generator=gen)
        self.v_sconv.data.zero_()
        self.v_sconv.data[0].fill_(1.0)
        self.mlp_sconv.data.zero_()
        self.mlp_sconv.data[0].fill_(1.0)
        # Log-spaced byte half-lives in [2.0, 64.0] bytes: a = exp(-ln(2)/hl) -> logit(a)
        hl = torch.exp(torch.linspace(math.log(2.0), math.log(64.0), self.dim, device=self.a_bias.device))
        a0 = torch.exp(-math.log(2.0) / hl).clamp(1e-4, 1.0 - 1e-4)
        self.a_bias.data.copy_(torch.log(a0 / (1.0 - a0)))

    def forward(self, x: torch.Tensor, doc_start: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        h = _rms_norm_f32(x, self.in_norm, self.eps).to(dt)
        qkv = F.linear(h, self.in_proj.weight.to(dt))
        v, ga, go = qkv.chunk(3, dim=-1)
        v_conv = _static_sconv_ds(v, self.v_sconv, same1, same2, same3)
        a_raw = torch.sigmoid(ga.float() + self.a_bias.float())
        a_eff = torch.where(doc_start.unsqueeze(-1), torch.zeros_like(a_raw), a_raw)
        x_scan = (1.0 - a_eff) * v_conv
        s_out = causal_affine_scan(x_scan, a_eff)
        gated = (s_out * F.silu(go.float())).to(dt)
        x = (x.float() + F.linear(gated, self.out_proj.weight.to(dt)).float() * self.out_scale.float()).to(dt)

        mh = _rms_norm_f32(x, self.mlp_norm, self.eps).to(dt)
        g = F.linear(mh, self.gate_proj.weight.to(dt)).float()
        u = F.linear(mh, self.up_proj.weight.to(dt)).float()
        act = (_softcap(g, 15.0) * torch.sigmoid(g) * _softcap(u, 15.0)).to(dt)
        mo = F.linear(act, self.down_proj.weight.to(dt))
        mo_c = _static_sconv_ds(mo, self.mlp_sconv, same1, same2, same3)
        return (x.float() + mo_c * self.mlp_scale.float()).to(dt)


class ByteSlidingAttnBlock(nn.Module):
    """Asymmetric byte-level sliding-window attention block (`W=256, rel_ext=256`) reusing SM90 `inkling_attn_fused`."""

    def __init__(
        self,
        dim: int,
        inter: int,
        heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        window: int = 256,
        rel_ext: int = 256,
        d_rel: int = 16,
        sconv_k: int = 4,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = int(dim)
        self.inter = int(inter)
        self.H = int(heads)
        self.KV = int(kv_heads)
        self.hd = int(head_dim)
        self.window = int(window)
        self.rel_ext = int(rel_ext)
        self.d_rel = int(d_rel)
        self.eps = float(eps)
        self.is_sliding = True
        self.qk_clip = 50.0
        self.rel_clip = 50.0

        self.in_norm = nn.Parameter(torch.ones(dim))
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(heads, head_dim))
        self.k_sconv = nn.Parameter(torch.zeros(sconv_k, kv_heads * head_dim))
        self.v_sconv = nn.Parameter(torch.zeros(sconv_k, kv_heads * head_dim))
        self.sink_proj = nn.Linear(dim, heads, bias=False)
        self.rel_linear = nn.Linear(dim, heads * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(heads, d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)
        self.o_gate_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv_k, dim))
        self.out_scale = nn.Parameter(torch.ones(dim))

        self.mlp_norm = nn.Parameter(torch.ones(dim))
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)
        self.mlp_sconv = nn.Parameter(torch.zeros(sconv_k, dim))
        self.mlp_scale = nn.Parameter(torch.ones(dim))

    def init_weights(self, gen: torch.Generator, n_outer_blocks: int = 4):
        std_in = 1.0 / math.sqrt(self.dim)
        std_out = std_in / math.sqrt(max(1, 2 * n_outer_blocks))
        self.in_norm.data.fill_(1.0)
        self.mlp_norm.data.fill_(1.0)
        self.out_scale.data.fill_(1.0)
        self.mlp_scale.data.fill_(1.0)
        self.q_scale.data.fill_(1.0)
        self.rel_scale.data.fill_(1.0)
        for m in (self.q_proj, self.k_proj, self.v_proj, self.sink_proj, self.rel_linear, self.o_gate_proj):
            m.weight.data.normal_(0.0, std_in, generator=gen)
        self.rel_proj.weight.data.normal_(0.0, 1.0 / math.sqrt(self.d_rel), generator=gen)
        self.o_proj.weight.data.normal_(0.0, std_out, generator=gen)
        self.gate_proj.weight.data.normal_(0.0, std_in, generator=gen)
        self.up_proj.weight.data.normal_(0.0, std_in, generator=gen)
        self.down_proj.weight.data.normal_(0.0, std_out, generator=gen)
        for sc in (self.k_sconv, self.v_sconv, self.post_attn_sconv, self.mlp_sconv):
            sc.data.zero_()
            sc.data[0].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        meta: tuple,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        attn_call_fn,
        scaled_l2_clip_fn,
        unweighted_rms_fn,
    ) -> torch.Tensor:
        N = x.shape[0]
        dt = x.dtype
        h = _rms_norm_f32(x, self.in_norm, self.eps).to(dt)

        q_raw = F.linear(h, self.q_proj.weight.to(dt)).view(N, self.H, self.hd)
        q = scaled_l2_clip_fn(q_raw, self.q_scale, self.qk_clip).to(dt)

        k_raw = F.linear(h, self.k_proj.weight.to(dt))
        k_c = _static_sconv_ds(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
        k = unweighted_rms_fn(k_c, self.eps).to(dt)

        v_raw = F.linear(h, self.v_proj.weight.to(dt))
        v_c = _static_sconv_ds(v_raw, self.v_sconv, same1, same2, same3).view(N, self.KV, self.hd)
        v = unweighted_rms_fn(v_c, self.eps).to(dt)

        sinks = F.linear(h, self.sink_proj.weight.to(dt)).float()
        rel_raw = F.linear(h, self.rel_linear.weight.to(dt)).view(N, self.H, self.d_rel)
        rel_states = scaled_l2_clip_fn(rel_raw, self.rel_scale, self.rel_clip).to(dt)

        attn_out = attn_call_fn(self, q, k, v, rel_states, sinks, meta)
        gate = torch.sigmoid(F.linear(h, self.o_gate_proj.weight.to(dt)).float())
        gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
        proj = F.linear(gated, self.o_proj.weight.to(dt))
        a_out = _static_sconv_ds(proj, self.post_attn_sconv, same1, same2, same3)
        x = (x.float() + a_out * self.out_scale.float()).to(dt)

        mh = _rms_norm_f32(x, self.mlp_norm, self.eps).to(dt)
        g = F.linear(mh, self.gate_proj.weight.to(dt)).float()
        u = F.linear(mh, self.up_proj.weight.to(dt)).float()
        act = (_softcap(g, 15.0) * torch.sigmoid(g) * _softcap(u, 15.0)).to(dt)
        mo = F.linear(act, self.down_proj.weight.to(dt))
        mo_c = _static_sconv_ds(mo, self.mlp_sconv, same1, same2, same3)
        return (x.float() + mo_c * self.mlp_scale.float()).to(dt)


# ============================================================================== Causal Router & Dechunker Stage
class HNetStage(nn.Module):
    """One H-Net compression/decompression stage around an inner network.

    Supports:
      - `router_mode == "cartesia26"`: End-of-Chunk Predictive + Cosine router (`p_t = sigmoid(2 * d_cos + s_pred)`)
        + exact Mean+End chunk pooling (`0.5 * (e_{t_k} + mean(e_{s_k..t_k}))`), eliminating 2025 LH-Net's
        post-boundary lookahead lag while staying 100.00% causal and `<eos>`-isolated.
      - `router_mode == "lhnet25"`: 2025 boundary-cosine router (`p_t = 0.5 * (1 - cos(q_t, k_{t-1}))`) + end-only
        pooling (`e_{t_k}`), kept for controlled CRN ablation.
    """

    def __init__(
        self,
        d_outer: int,
        d_inner: int,
        ratio: float = 4.5,
        router_mode: str = "cartesia26",
        eps: float = 1e-6,
        use_up_norm: bool = True,
        lock_half_n: bool = False,
        coord_align: bool = True,
        intra_prefix: bool = False,
        dechunk_qgate: bool = False,
        trans_router: bool = False,
        staleness_age: int = 0,
    ):
        super().__init__()
        self.d_outer = int(d_outer)
        self.d_inner = int(d_inner)
        self.ratio = float(ratio)
        self.router_mode = str(router_mode).strip().lower()
        self.eps = float(eps)
        self.lock_half_n = bool(lock_half_n)
        self.coord_align = bool(coord_align) and (self.d_outer == self.d_inner)
        self.intra_prefix = bool(intra_prefix)
        self.dechunk_qgate = bool(dechunk_qgate)
        self.trans_router = bool(trans_router)
        self.staleness_age = max(0, int(staleness_age))

        self.router_norm = nn.Parameter(torch.ones(d_outer))
        self.W_q = nn.Linear(d_outer, d_outer, bias=False)
        self.W_k = nn.Linear(d_outer, d_outer, bias=False)
        if self.router_mode == "cartesia26":
            self.W_pred_w = nn.Parameter(torch.zeros(d_outer))
            self.W_pred_prev = nn.Parameter(torch.zeros(d_outer)) if self.trans_router else None
            self.pool_logit = nn.Parameter(torch.zeros(d_outer)) if self.trans_router else None
        else:
            self.W_pred_w = None
            self.W_pred_prev = None
            self.pool_logit = None
        self.register_buffer("router_bias", torch.zeros((), dtype=torch.float32), persistent=True)

        self.up_proj = nn.Linear(d_outer, d_inner, bias=False)
        self.up_norm = nn.Parameter(torch.ones(d_inner)) if use_up_norm else None
        self.down_proj = nn.Linear(d_inner, d_outer, bias=False)
        self.res_scale = nn.Parameter(torch.ones(d_outer))
        self.trunk_scale = nn.Parameter(torch.ones(d_outer))
        self.bnd_embed = nn.Parameter(torch.zeros(d_outer))
        self.intra_scale = nn.Parameter(torch.full((d_outer,), 0.25)) if self.intra_prefix else None
        self.dechunk_q = nn.Linear(d_outer, d_outer, bias=False) if self.dechunk_qgate else None
        self.bnd_gate_bias = nn.Parameter(torch.zeros(d_outer)) if self.dechunk_qgate else None
        # 3D [1, A, D] shape routes automatically to outer_1d (AdamW, wd=0.0, 0 extra Muon 2D matrices)
        self.age_trunk_scale = nn.Parameter(torch.ones(1, self.staleness_age, d_outer)) if self.staleness_age > 0 else None
        self.age_embed = nn.Parameter(torch.zeros(1, self.staleness_age, d_outer)) if self.staleness_age > 0 else None

        self._last_lb_loss = None
        self._last_stats_t = None
        self._last_stats = (0.0, 0.0, float(ratio))

    def init_weights(self, gen: torch.Generator):
        self.router_norm.data.fill_(1.0)
        if self.up_norm is not None:
            self.up_norm.data.fill_(1.0)
        self.res_scale.data.fill_(1.0)
        self.trunk_scale.data.fill_(1.0)
        self.bnd_embed.data.zero_()
        if self.intra_scale is not None:
            self.intra_scale.data.fill_(0.25)
        if self.dechunk_q is not None:
            self.dechunk_q.weight.data.zero_()
            self.bnd_gate_bias.data.zero_()
        if self.age_trunk_scale is not None:
            self.age_trunk_scale.data.fill_(1.0)
            self.age_embed.data.zero_()
        if self.W_pred_prev is not None:
            self.W_pred_prev.data.zero_()
        if self.pool_logit is not None:
            self.pool_logit.data.zero_()
        # Initialize W_q = W_k = I so initial cosine distance reflects actual token-representation change
        eye = torch.eye(self.d_outer, dtype=self.W_q.weight.dtype, device=self.W_q.weight.device)
        noise_q = torch.empty_like(eye).normal_(0.0, 0.02 / math.sqrt(self.d_outer), generator=gen)
        noise_k = torch.empty_like(eye).normal_(0.0, 0.02 / math.sqrt(self.d_outer), generator=gen)
        self.W_q.weight.data.copy_(eye + noise_q)
        self.W_k.weight.data.copy_(eye + noise_k)
        if self.W_pred_w is not None:
            self.W_pred_w.data.zero_()
            # Step-0 calibrated bias: with cos_sim ~ N(0, 1/sqrt(d_outer)) and scale -4.0,
            # P(-4*cos_sim + b0 >= 0) = P(Z <= -z_R) = 1/R immediately on step 0 (zero trunk starvation!)
            arg_erf = max(-0.999, min(0.999, 1.0 - 2.0 / max(1.05, self.ratio)))
            z_r = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(arg_erf, dtype=torch.float64)).item())
            self.router_bias.data.fill_(-4.0 * z_r / math.sqrt(float(self.d_outer)))
        else:
            self.router_bias.data.zero_()
        if self.coord_align and self.d_outer == self.d_inner:
            noise_u = torch.empty_like(eye).normal_(0.0, 0.01 / math.sqrt(self.d_outer), generator=gen)
            noise_d = torch.empty_like(eye).normal_(0.0, 0.01 / math.sqrt(self.d_inner), generator=gen)
            self.up_proj.weight.data.copy_(eye + noise_u)
            self.down_proj.weight.data.copy_(eye + noise_d)
        else:
            std_o = 1.0 / math.sqrt(self.d_outer)
            std_i = 1.0 / math.sqrt(self.d_inner)
            self.up_proj.weight.data.normal_(0.0, std_o, generator=gen)
            self.down_proj.weight.data.normal_(0.0, std_i, generator=gen)

    @torch.no_grad()
    def update_router_bias(self, obs_f_t: torch.Tensor, gain: float = 0.12):
        if self.W_pred_w is None or gain <= 0.0:
            return
        target_f = 1.0 / max(1.05, self.ratio)
        self.router_bias.add_((target_f - obs_f_t.to(torch.float32)) * float(gain)).clamp_(-6.0, 6.0)

    def chunk(self, e: torch.Tensor, cu_outer: torch.Tensor, doc_start: torch.Tensor):
        """Compresses outer sequence `e` (`[N, d_outer]`) -> `(c_in [M, d_inner], cu_inner, state)`."""
        N = e.shape[0]
        dt = e.dtype
        h_r = _rms_norm_f32(e, self.router_norm, self.eps).to(dt)
        q = F.normalize(F.linear(h_r, self.W_q.weight.to(dt)).float(), dim=-1, eps=1e-6)
        k = F.normalize(F.linear(h_r, self.W_k.weight.to(dt)).float(), dim=-1, eps=1e-6)
        k_prev = torch.zeros_like(k)
        if N > 1:
            k_prev[1:] = k[:-1]
        k_prev = torch.where(doc_start.unsqueeze(-1), torch.zeros_like(k_prev), k_prev)
        cos_sim = (q * k_prev).sum(dim=-1)

        if self.router_mode == "cartesia26" and self.W_pred_w is not None:
            raw_s = torch.mv(h_r.float(), self.W_pred_w.float())
            if self.W_pred_prev is not None:
                h_prev = torch.zeros_like(h_r, dtype=torch.float32)
                if N > 1:
                    h_prev[1:] = h_r[:-1].float()
                h_prev = torch.where(doc_start.unsqueeze(-1), torch.zeros_like(h_prev), h_prev)
                raw_s = raw_s + torch.mv(h_prev, self.W_pred_prev.float())
            s_pred = 1.5 * torch.tanh(raw_s * (1.0 / 1.5)) + self.router_bias.float()
            p_raw = torch.sigmoid(-4.0 * cos_sim + s_pred)
        else:
            p_raw = 0.5 * (1.0 - cos_sim)
        p = torch.where(doc_start, torch.ones_like(p_raw), p_raw)
        b_bool = doc_start | (p >= 0.5)
        b_f = b_bool.to(torch.float32)

        # Cartesia ratio load-balancing + soft rate-anchoring loss on non-doc_start tokens (zero host sync!)
        non_ds_f = (~doc_start).to(torch.float32)
        den = non_ds_f.sum().clamp(min=1.0)
        F_rate = (b_f * non_ds_f).sum() / den
        G_rate = (p * non_ds_f).sum() / den
        R = self.ratio
        target_f = 1.0 / max(1.05, R)
        lb_loss = (R / max(1e-6, R - 1.0)) * ((R - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))
        lb_loss = lb_loss + 4.0 * (G_rate - target_f).square()
        self._last_lb_loss = lb_loss
        self._last_stats_t = (F_rate.detach(), G_rate.detach())

        idx = b_bool.nonzero(as_tuple=False).squeeze(-1)  # [M] strictly increasing, guaranteed >= 1
        if self.training and self.lock_half_n and N >= 8192:
            # Constant training shape per outer N: zero mid-run Inductor recompilations + >37% causal headroom at R=2.0 (m_fixed=22528, R_min=1.455)
            m_fixed = min(N, ((int(N / max(1.05, self.ratio * 0.74)) + 2047) // 2048) * 2048)
        elif self.training and self.lock_half_n and N >= 128:
            m_fixed = min(N, ((int(N / max(1.05, self.ratio * 0.82)) + 63) // 64) * 64)
        else:
            m_fixed = 0
        if m_fixed > 0 and idx.numel() > m_fixed:
            # Strictly causal prefix budget cap (never leaks future router probabilities p[t' > t]!)
            ds_cnt = int(doc_start.to(torch.int64).sum().item())
            cap = max(0, m_fixed - ds_cnt)
            non_ds_b = b_bool & (~doc_start)
            b_bool = doc_start | (non_ds_b & (non_ds_b.to(torch.int64).cumsum(0) <= cap))
            idx = b_bool.nonzero(as_tuple=False).squeeze(-1)

        b_cs = b_bool.to(torch.int64).cumsum(0)
        chunk_of_outer = b_cs - 1  # [N] in [0 .. M-1]
        chunk_doc_start = doc_start.index_select(0, idx)  # [M]

        # Build exact inner cu_seqlens `[len(cu_outer)]`
        b_prefix = b_cs.to(torch.int32)
        cu_inner = torch.zeros_like(cu_outer)
        if cu_outer.numel() > 1:
            end_i = (cu_outer[1:].long() - 1).clamp(min=0, max=max(0, N - 1))
            cu_inner[1:] = torch.where(cu_outer[1:] > 0, b_prefix.index_select(0, end_i), torch.zeros_like(cu_outer[1:]))

        e_end = e.index_select(0, idx)
        M_real = int(idx.numel())
        if self.router_mode == "cartesia26":
            prev_idx = torch.empty_like(idx)
            prev_idx[0] = -1
            if M_real > 1:
                prev_idx[1:] = idx[:-1]
            s_k = torch.where(chunk_doc_start, idx, prev_idx + 1)
            if self.training:
                # Zero-FP64 parallel doc-isolated Mean + End chunk pooling over `[s_k .. idx[k]]`
                cnt_k = (idx - s_k + 1).clamp(min=1).to(torch.float32).unsqueeze(-1)
                b_excl = torch.zeros_like(b_cs)
                if N > 1:
                    b_excl[1:] = b_cs[:-1]
                doc_id = doc_start.to(torch.int64).cumsum(0)
                k_clamped = b_excl.clamp(max=max(0, M_real - 1))
                same_doc = (b_excl < M_real) & (doc_id.index_select(0, idx).index_select(0, k_clamped) == doc_id)
                bucket = torch.where(same_doc, k_clamped, torch.full_like(k_clamped, M_real))
                c_sum = torch.zeros((M_real + 1, self.d_outer), dtype=torch.float32, device=e.device)
                c_sum.index_add_(0, bucket, e.float())
                e_mean = c_sum[:M_real] / cnt_k
                if self.pool_logit is not None:
                    ap = torch.sigmoid(self.pool_logit.float())
                    c_pool = (ap * e_end.float() + (1.0 - ap) * e_mean).to(dt)
                else:
                    c_pool = (0.5 * (e_end.float() + e_mean)).to(dt)
            else:
                # Bit-deterministic FP64 prefix sum in eval (zero CUDA atomicAdd / buffer-size jitter)
                cnt_k = (idx - s_k + 1).clamp(min=1).to(torch.float64).unsqueeze(-1)
                e_cs = torch.cat(
                    [torch.zeros((1, self.d_outer), dtype=torch.float64, device=e.device), torch.cumsum(e.double(), dim=0)],
                    dim=0,
                )
                e_mean = ((e_cs.index_select(0, idx + 1) - e_cs.index_select(0, s_k)) / cnt_k).to(torch.float32)
                if self.pool_logit is not None:
                    ap = torch.sigmoid(self.pool_logit.float())
                    c_pool = (ap * e_end.float() + (1.0 - ap) * e_mean).to(dt)
                else:
                    c_pool = (0.5 * (e_end.float() + e_mean)).to(dt)
        else:
            c_pool = e_end

        if m_fixed > 0:
            m_pad = max(m_fixed, M_real)
        elif self.training:
            bkt = 4096 if N >= 8192 else 64
            m_pad = max(bkt, ((M_real + bkt - 1) // bkt) * bkt)
        else:
            m_pad = ((max(M_real, N) + 255) // 256) * 256

        if not self.training and m_pad > M_real:
            # Suffix-invariant GEMM + FA3 shapes `[m_pad, ...]` in eval so H100 BF16 kernels match bit-for-bit
            c_pool_pad = F.pad(c_pool, (0, 0, 0, m_pad - M_real))
            c_up = F.linear(c_pool_pad, self.up_proj.weight.to(dt))
            c_in = _rms_norm_f32(c_up, self.up_norm, self.eps).to(dt) if self.up_norm is not None else c_up
            c_in = torch.cat([c_in[:M_real], c_in.new_zeros((m_pad - M_real, c_in.shape[-1]))], dim=0)
            if cu_inner.numel() > 1:
                cu_inner = cu_inner.clone()
                cu_inner[-1] = m_pad
            else:
                cu_inner = torch.tensor([0, m_pad], dtype=cu_inner.dtype, device=cu_inner.device)
        else:
            c_up = F.linear(c_pool, self.up_proj.weight.to(dt))
            c_in = _rms_norm_f32(c_up, self.up_norm, self.eps).to(dt) if self.up_norm is not None else c_up
            if m_pad > M_real:
                c_in = F.pad(c_in, (0, 0, 0, m_pad - M_real))
                if M_real + 512 < m_pad:
                    pad_ends = torch.arange(M_real + 512, m_pad, 512, dtype=cu_inner.dtype, device=cu_inner.device)
                    tail_cu = torch.cat([pad_ends, torch.tensor([m_pad], dtype=cu_inner.dtype, device=cu_inner.device)])
                else:
                    tail_cu = torch.tensor([m_pad], dtype=cu_inner.dtype, device=cu_inner.device)
                cu_inner = torch.cat([cu_inner, tail_cu])
        state = (e, h_r, p, b_bool, idx, chunk_of_outer, chunk_doc_start)
        return c_in, cu_inner, state

    def dechunk(self, hat_c: torch.Tensor, state) -> torch.Tensor:
        """Decompresses inner hidden states `hat_c` (`[M_pad, d_inner]`) -> outer residual `z` (`[N, d_outer]`)."""
        e, h_r, p, b_bool, idx, chunk_of_outer, chunk_doc_start = state
        m_in = int(hat_c.shape[0])
        M_real = int(idx.numel())
        if m_in > M_real:
            hat_c = hat_c[:M_real]
        dt = e.dtype
        p_chunk = p.index_select(0, idx).clamp(1e-4, 1.0)
        p_chunk = torch.where(chunk_doc_start, torch.ones_like(p_chunk), p_chunk)
        a_chunk = torch.where(chunk_doc_start, torch.zeros_like(p_chunk), 1.0 - p_chunk)
        x_chunk = p_chunk.unsqueeze(-1) * hat_c.float()
        # Causal chunk-level EMA (`bar_c_k = P_k * hat_c_k + (1 - P_k) * bar_c_{k-1}`, reset at chunk_doc_start)
        bar_c = causal_affine_scan(x_chunk, a_chunk.unsqueeze(-1).expand_as(x_chunk))
        if not self.training and m_in > M_real:
            bar_c_pad = F.pad(bar_c.to(dt), (0, 0, 0, m_in - M_real))
            u_chunk = F.linear(bar_c_pad, self.down_proj.weight.to(dt))[:M_real].float()
        else:
            u_chunk = F.linear(bar_c.to(dt), self.down_proj.weight.to(dt)).float()
        u_outer = u_chunk.index_select(0, chunk_of_outer)

        # STE confidence modulation + identity outer skip highway + causal boundary indicator + optional query-gated dechunk
        c_t = torch.where(b_bool, p, 1.0 - p)
        c_ste = c_t + (1.0 - c_t).detach()
        e_f32 = e.float()
        b_f32 = b_bool.to(torch.float32).unsqueeze(-1)
        e_res = e_f32 * self.res_scale.float() + b_f32 * self.bnd_embed.float()
        if self.intra_scale is not None:
            prev_bnd = idx.index_select(0, chunk_of_outer)
            z_open = open_prefix_mean(e, b_bool, prev_bnd, idx=idx, chunk_of_outer=chunk_of_outer)
            e_res = e_res + z_open * self.intra_scale.float()
        if self.dechunk_q is not None:
            q_g = F.linear(h_r, self.dechunk_q.weight.to(dt)).float() + b_f32 * self.bnd_gate_bias.float()
            u_outer = u_outer * (2.0 * torch.sigmoid(q_g))
        if self.age_trunk_scale is not None:
            last_bnd_pos = idx.index_select(0, chunk_of_outer)
            u_age = (torch.arange(e.shape[0], device=e.device, dtype=torch.int64) - last_bnd_pos).clamp(
                0, self.staleness_age - 1
            )
            t_sc = self.trunk_scale.float() * self.age_trunk_scale[0].index_select(0, u_age).float()
            e_res = e_res + self.age_embed[0].index_select(0, u_age).float()
            return (e_res + c_ste.unsqueeze(-1) * (u_outer * t_sc)).to(dt)
        return (e_res + c_ste.unsqueeze(-1) * (u_outer * self.trunk_scale.float())).to(dt)


# ============================================================================== ByteHNetInkling Wrapper
class ByteHNetInkling(nn.Module):
    """Byte-level H-Net (1-stage or 2-stage) wrapping the untouched `12L x 1024D` `Inkling2Mini` trunk."""

    def __init__(self, c: dict, model_mod):
        super().__init__()
        self._M = model_mod
        self.c = dict(model_mod.CONFIG)
        self.c.update(c)
        self.c["arch"] = "byte_hnet"

        V = int(self.c["vocab"])
        D_main = int(self.c["hidden"])
        D_byte = int(self.c.get("hnet_byte_dim", 1024))
        I_byte = int(self.c.get("hnet_byte_inter", D_byte * 2))
        n_enc = int(self.c.get("hnet_enc_layers", 1))
        n_dec = int(self.c.get("hnet_dec_layers", 2))
        n_stages = int(self.c.get("hnet_stages", 1))
        assert n_stages in (1, 2), f"hnet_stages must be 1 or 2, got {n_stages}"
        self.n_stages = n_stages
        self.D_byte = D_byte
        self.D_main = D_main
        self.eps = float(self.c["eps"])
        self.router_mode = str(self.c.get("hnet_router_mode", "cartesia26")).strip().lower()
        self.d0_mode = str(self.c.get("hnet_d0_mode", "hybrid")).strip().lower()
        self.coord_align = bool(self.c.get("hnet_coord_align", True))
        self.emb_1d_init = bool(self.c.get("hnet_emb_1d_init", True))
        self.intra_prefix = bool(self.c.get("hnet_intra_prefix", False))
        self.dechunk_qgate = bool(self.c.get("hnet_dechunk_qgate", False))
        self.trans_router = bool(self.c.get("hnet_trans_router", False))
        self.staleness_age = int(self.c.get("hnet_staleness_age", 0))
        sconv_k = int(self.c.get("sconv_kernel_size", 4))

        self.embed = nn.Embedding(V, D_byte)
        self.embed_norm = nn.Parameter(torch.ones(D_byte))

        self.enc0 = nn.ModuleList([ByteScanBlock(D_byte, I_byte, sconv_k=sconv_k, eps=self.eps) for _ in range(n_enc)])

        if n_stages == 1:
            r0 = float(self.c.get("hnet_ratio", 2.0))
            lock_half = bool(self.c.get("hnet_lock_half_n", True))
            self.stage0 = HNetStage(
                D_byte, D_main, ratio=r0, router_mode=self.router_mode, eps=self.eps,
                use_up_norm=True, lock_half_n=lock_half, coord_align=self.coord_align,
                intra_prefix=self.intra_prefix, dechunk_qgate=self.dechunk_qgate,
                trans_router=self.trans_router, staleness_age=self.staleness_age,
            )
            self.enc1 = None
            self.stage1 = None
            self.dec1 = None
        else:
            D_mid = int(self.c.get("hnet_mid_dim", 768))
            I_mid = int(self.c.get("hnet_mid_inter", D_mid * 3))
            r0 = float(self.c.get("hnet_ratio0", 2.0))
            r1 = float(self.c.get("hnet_ratio1", 2.25))
            self.stage0 = HNetStage(
                D_byte, D_mid, ratio=r0, router_mode=self.router_mode, eps=self.eps,
                use_up_norm=True, lock_half_n=False, coord_align=self.coord_align,
                intra_prefix=self.intra_prefix, dechunk_qgate=self.dechunk_qgate,
                trans_router=self.trans_router, staleness_age=self.staleness_age,
            )
            self.enc1 = nn.ModuleList([ByteScanBlock(D_mid, I_mid, sconv_k=sconv_k, eps=self.eps)])
            self.stage1 = HNetStage(
                D_mid, D_main, ratio=r1, router_mode=self.router_mode, eps=self.eps,
                use_up_norm=True, lock_half_n=False, coord_align=self.coord_align,
                intra_prefix=self.intra_prefix, dechunk_qgate=self.dechunk_qgate,
                trans_router=self.trans_router, staleness_age=self.staleness_age,
            )
            self.dec1 = nn.ModuleList([ByteScanBlock(D_mid, I_mid, sconv_k=sconv_k, eps=self.eps)])

        # Frozen 12L x 1024D Inkling2Mini trunk (exact architecture, zero dead BPE embed/head)
        trunk_cfg = dict(self.c)
        trunk_cfg["use_embed_head"] = False
        self.trunk = model_mod.Inkling2Mini(trunk_cfg)
        self.layers = self.trunk.layers  # preserves ShardedInklingMuonH exact Muon trunk parameter partition!

        dec0 = []
        d0_win = int(self.c.get("hnet_d0_window", 256))
        d0_heads = max(1, D_byte // 64)
        d0_kv = max(1, d0_heads // 4)
        for j in range(n_dec):
            if self.d0_mode == "hybrid" and j == n_dec - 1 and (D_byte % 64 == 0):
                dec0.append(
                    ByteSlidingAttnBlock(
                        D_byte, I_byte, heads=d0_heads, kv_heads=d0_kv, head_dim=64,
                        window=d0_win, rel_ext=d0_win, d_rel=int(self.c["d_rel"]),
                        sconv_k=sconv_k, eps=self.eps,
                    )
                )
            else:
                dec0.append(ByteScanBlock(D_byte, I_byte, sconv_k=sconv_k, eps=self.eps))
        self.dec0 = nn.ModuleList(dec0)

        self.norm_f = nn.Parameter(torch.ones(D_byte))
        self.lm_head = nn.Linear(D_byte, V, bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.h_drop_p = float(self.c.get("h_drop", 0.0))
        self._n_outer_blocks = n_enc + n_dec + (2 if n_stages == 2 else 0)

    def init_weights(self, seed: int = 0):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))
        if self.emb_1d_init:
            z = torch.empty(self.embed.weight.shape, device=dev)
            nn.init.trunc_normal_(z, 0.0, 1.0, -3.0, 3.0, generator=g)
            self.embed.weight.data.copy_(z / float(self.D_byte))
            if bool(self.c.get("indep_head", True)):
                g_head = torch.Generator(device=dev).manual_seed(int(seed) + 10007)
                z_h = torch.empty(self.lm_head.weight.shape, device=dev)
                nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
                self.lm_head.weight.data.copy_(z_h / math.sqrt(float(self.D_byte)))
            else:
                self.lm_head.weight.data.copy_(z / math.sqrt(float(self.D_byte)))
        else:
            self.embed.weight.data.normal_(0.0, 1.0 / math.sqrt(self.D_byte), generator=g)
            self.lm_head.weight.data.normal_(0.0, 1.0 / math.sqrt(self.D_byte), generator=g)
        self.embed_norm.data.fill_(1.0)
        self.norm_f.data.fill_(1.0)
        for b in self.enc0:
            b.init_weights(g, self._n_outer_blocks)
        self.stage0.init_weights(g)
        if self.enc1 is not None:
            for b in self.enc1:
                b.init_weights(g, self._n_outer_blocks)
            self.stage1.init_weights(g)
            for b in self.dec1:
                b.init_weights(g, self._n_outer_blocks)
        for b in self.dec0:
            b.init_weights(g, self._n_outer_blocks)
        self.trunk.init_weights(seed)

    def set_reg_rates(self, emb_drop: float = 0.0, h_drop: float = 0.0, mlp_drop: float = 0.0, drop_path: float = 0.0):
        self.emb_drop_p = float(emb_drop)
        self.h_drop_p = float(h_drop)
        self.trunk.set_reg_rates(emb_drop=0.0, h_drop=0.0, mlp_drop=mlp_drop, drop_path=drop_path)

    def mark_weights_dirty(self):
        self.trunk.mark_weights_dirty()

    def outer_muon_params(self):
        """Controls PE-NorMuonH assignment for outer H-Net `nn.Linear` 2D weights:
          - `"none"` / `0` / `False`: all outer `nn.Linear` weights on uP-scaled AdamW
          - `"blocks"`: outer encoder/decoder `ByteScanBlock` + `ByteSlidingAttnBlock` `nn.Linear` weights on PE-NorMuonH,
            while `HNetStage` (`W_q, W_k, up_proj, down_proj`) stays on AdamW
          - `"all"` / `1` / `True`: all outer `nn.Linear` 2D weights (`min(shape) >= 16`) on PE-NorMuonH
        """
        raw_mode = self.c.get("hnet_outer_muon", "blocks")
        if isinstance(raw_mode, bool):
            mode = "all" if raw_mode else "none"
        else:
            s = str(raw_mode).strip().lower()
            if s in ("0", "false", "none", "off", ""):
                mode = "none"
            elif s in ("1", "true", "all"):
                mode = "all"
            else:
                mode = s
        if mode == "none":
            return []
        out = []
        if mode == "blocks":
            roots = [m for m in (self.enc0, self.enc1, self.dec1, self.dec0) if m is not None]
            for rt in roots:
                for m in rt.modules():
                    if isinstance(m, nn.Linear) and m.weight.ndim == 2 and min(m.weight.shape) >= 16:
                        out.append(m.weight)
            return out
        for name, m in self.named_modules():
            if not name or name == "trunk" or name.startswith("trunk.") or name in ("embed", "lm_head") or name.endswith("dechunk_q"):
                continue
            if isinstance(m, nn.Linear) and m.weight.ndim == 2 and min(m.weight.shape) >= 16:
                out.append(m.weight)
        return out

    @torch.no_grad()
    def update_router_bias(self, obs_f_t: torch.Tensor, gain: float = 0.12):
        self.stage0.update_router_bias(obs_f_t, gain=gain)

    @torch.no_grad()
    def calibrate_router_quantile_(self, windows, eos_id: int) -> float:
        """Exact closed-form quantile calibration of `stage0.router_bias` on static `--data/train` windows.

        Restores exact `F_rate = 1 / R` after SWA/EMA linear weight averaging (where smoothed `enc0 / W_q / W_k`
        otherwise increases adjacent cosine similarity and over-compresses `r_emp` to `2.6x-2.9x`).
        """
        st0 = self.stage0
        if st0.router_mode != "cartesia26" or st0.W_pred_w is None or not windows:
            return float(st0.router_bias.item())
        was_training = self.training
        self.eval()
        is_dist = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0
        if rank == 0:
            dev = self.embed.weight.device
            dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
            scores_list = []
            for ids_1d in windows:
                if isinstance(ids_1d, np.ndarray):
                    arr_2d = ids_1d.reshape(1, -1)
                    ids_t = torch.from_numpy(ids_1d.astype(np.int64, copy=False)).to(dev)
                else:
                    ids_t = ids_1d.to(device=dev, dtype=torch.int64).reshape(-1)
                    arr_2d = ids_t.detach().cpu().numpy().reshape(1, -1)
                N = int(ids_t.numel())
                if N < 4:
                    continue
                cu_np, _, _, _ = self._M.doc_boundaries_and_pos_np(arr_2d, eos_id=int(eos_id))
                cu_t = torch.from_numpy(cu_np).to(dev)
                if self.surface_rows is not None and self.surface_rows.numel() > 0:
                    x = self._M.LEX.embed(ids_t, self.embed.weight, self.surface_rows).to(dt)
                else:
                    x = F.embedding(ids_t, self.embed.weight.to(dt))
                x = _rms_norm_f32(x, self.embed_norm, self.eps).to(dt)
                doc_start0, s1_0, s2_0, s3_0 = self._build_outer_flags(cu_t, N)
                for b in self.enc0:
                    x = b(x, doc_start0, s1_0, s2_0, s3_0)
                h_r = _rms_norm_f32(x, st0.router_norm, st0.eps).to(dt)
                q = F.normalize(F.linear(h_r, st0.W_q.weight.to(dt)).float(), dim=-1, eps=1e-6)
                k = F.normalize(F.linear(h_r, st0.W_k.weight.to(dt)).float(), dim=-1, eps=1e-6)
                k_prev = torch.zeros_like(k)
                k_prev[1:] = k[:-1]
                k_prev = torch.where(doc_start0.unsqueeze(-1), torch.zeros_like(k_prev), k_prev)
                cos_sim = (q * k_prev).sum(dim=-1)
                raw_s = torch.mv(h_r.float(), st0.W_pred_w.float())
                if st0.W_pred_prev is not None:
                    h_prev = torch.zeros_like(h_r, dtype=torch.float32)
                    h_prev[1:] = h_r[:-1].float()
                    h_prev = torch.where(doc_start0.unsqueeze(-1), torch.zeros_like(h_prev), h_prev)
                    raw_s = raw_s + torch.mv(h_prev, st0.W_pred_prev.float())
                s_no_bias = -4.0 * cos_sim + 1.5 * torch.tanh(raw_s * (1.0 / 1.5))
                non_ds = ~doc_start0
                if bool(non_ds.any().item()):
                    scores_list.append(s_no_bias[non_ds].detach().double().cpu())
            if scores_list:
                all_s = torch.cat(scores_list, dim=0)
                target_f = 1.0 / max(1.05, float(st0.ratio))
                q_lvl = max(0.01, min(0.99, 1.0 - target_f))
                b_star = float(-torch.quantile(all_s, q_lvl).item())
                b_star = max(-6.0, min(6.0, b_star))
                st0.router_bias.fill_(b_star)
        if is_dist:
            dist.broadcast(st0.router_bias, src=0)
        if was_training:
            self.train()
        return float(st0.router_bias.item())

    def outer_adam_params(self):
        """Returns `(outer_2d, outer_1d)` where `outer_2d` contains ONLY `nn.Linear` 2D weights
        (keeping all 1D/sconv/q_scale/rel_scale parameters at `weight_decay = 0.0`)."""
        skip = {id(self.embed.weight), id(self.lm_head.weight)}
        for p in self.trunk.parameters():
            skip.add(id(p))
        lin_2d_ids = {
            id(m.weight)
            for name, m in self.named_modules()
            if name and name != "trunk" and not name.startswith("trunk.") and name not in ("embed", "lm_head")
            and isinstance(m, nn.Linear) and m.weight.ndim == 2
        }
        p2d, p1d = [], []
        for p in self.parameters():
            if id(p) in skip:
                continue
            if id(p) in lin_2d_ids:
                p2d.append(p)
            else:
                p1d.append(p)
        return p2d, p1d

    def aux_loss(self) -> torch.Tensor:
        loss = self.stage0._last_lb_loss
        if self.stage1 is not None and self.stage1._last_lb_loss is not None:
            loss = loss + self.stage1._last_lb_loss
        return loss if loss is not None else torch.zeros((), device=self.embed.weight.device)

    def router_stats(self) -> list:
        out = []
        for st in (self.stage0, self.stage1):
            if st is None:
                continue
            if st._last_stats_t is not None:
                f_v = float(st._last_stats_t[0].item())
                g_v = float(st._last_stats_t[1].item())
                st._last_stats = (f_v, g_v, 1.0 / max(1e-4, f_v))
            out.append(st._last_stats)
        return out

    def _build_outer_flags(self, cu: torch.Tensor, N: int):
        doc_start = torch.zeros(N, dtype=torch.bool, device=cu.device)
        if N > 0:
            if cu.numel() > 1:
                raw_s = cu[:-1].long()
                starts = raw_s.clamp(max=N - 1)
                doc_start.scatter_(0, starts, raw_s < N)
            else:
                doc_start[0] = True
        same1 = ~doc_start
        same2 = torch.zeros(N, dtype=torch.bool, device=cu.device)
        same3 = torch.zeros(N, dtype=torch.bool, device=cu.device)
        if N > 1:
            same2[1:] = same1[1:] & same1[:-1]
        if N > 2:
            same3[2:] = same2[2:] & same1[:-2]
        return doc_start, same1, same2, same3

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int = None) -> torch.Tensor:
        N = ids.shape[0]
        dt = torch.bfloat16 if ids.is_cuda else torch.float32
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x = self._M.LEX.embed(ids, self.embed.weight, self.surface_rows).to(dt)
        else:
            x = F.embedding(ids, self.embed.weight.to(dt))
        x = _rms_norm_f32(x, self.embed_norm, self.eps).to(dt)
        if self.emb_drop_p > 0.0 and self.training:
            x = F.dropout(x, p=self.emb_drop_p, training=True)

        doc_start0, s1_0, s2_0, s3_0 = self._build_outer_flags(cu_seqlens, N)
        ckpt_min_n = int(self.c.get("hnet_ckpt_min_n", 65537))
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and bool(self.c.get("hnet_ckpt_outer", True))
            and (N >= ckpt_min_n)
        )
        for b in self.enc0:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(b, x, doc_start0, s1_0, s2_0, s3_0, use_reentrant=False)
            else:
                x = b(x, doc_start0, s1_0, s2_0, s3_0)

        c0_in, cu1, st0 = self.stage0.chunk(x, cu_seqlens, doc_start0)

        if self.n_stages == 1:
            hat_c0 = self.trunk.forward_embeds(c0_in, cu1, max_seqlen=0, num_passes=num_passes)
        else:
            M1 = c0_in.shape[0]
            ds1, s1_1, s2_1, s3_1 = self._build_outer_flags(cu1, M1)
            e1 = c0_in
            for b in self.enc1:
                if use_ckpt:
                    e1 = torch.utils.checkpoint.checkpoint(b, e1, ds1, s1_1, s2_1, s3_1, use_reentrant=False)
                else:
                    e1 = b(e1, ds1, s1_1, s2_1, s3_1)
            c1_in, cu2, st1 = self.stage1.chunk(e1, cu1, ds1)
            hat_c1 = self.trunk.forward_embeds(c1_in, cu2, max_seqlen=0, num_passes=num_passes)
            z1 = self.stage1.dechunk(hat_c1, st1)
            for b in self.dec1:
                if use_ckpt:
                    z1 = torch.utils.checkpoint.checkpoint(b, z1, ds1, s1_1, s2_1, s3_1, use_reentrant=False)
                else:
                    z1 = b(z1, ds1, s1_1, s2_1, s3_1)
            hat_c0 = z1

        z0 = self.stage0.dechunk(hat_c0, st0)

        need_attn_meta = any(isinstance(b, ByteSlidingAttnBlock) for b in self.dec0)
        if need_attn_meta:
            ds_m, de_m, ls_m, sm1_m, sm2_m, sm3_m = self._M.build_doc_meta(
                cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
            )
            meta0 = (ds_m, de_m, ls_m, sm1_m, sm2_m, sm3_m, cu_seqlens, None, None)
        else:
            meta0 = None
        for b in self.dec0:
            if isinstance(b, ByteSlidingAttnBlock):
                if use_ckpt:
                    z0 = torch.utils.checkpoint.checkpoint(
                        b, z0, meta0, s1_0, s2_0, s3_0,
                        self._M._attn_call, self._M.scaled_l2_clip, self._M.unweighted_rms_norm_f32,
                        use_reentrant=False,
                    )
                else:
                    z0 = b(
                        z0, meta0, s1_0, s2_0, s3_0,
                        self._M._attn_call, self._M.scaled_l2_clip, self._M.unweighted_rms_norm_f32,
                    )
            else:
                if use_ckpt:
                    z0 = torch.utils.checkpoint.checkpoint(b, z0, doc_start0, s1_0, s2_0, s3_0, use_reentrant=False)
                else:
                    z0 = b(z0, doc_start0, s1_0, s2_0, s3_0)

        h = _rms_norm_f32(z0, self.norm_f, self.eps).to(dt)
        if self.h_drop_p > 0.0 and self.training:
            h = F.dropout(h, p=self.h_drop_p, training=True)
        return h

    def forward(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int = None) -> torch.Tensor:
        h = self.hidden(ids, cu_seqlens, max_seqlen=max_seqlen, num_passes=num_passes)
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            W = self._M.LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows)
        else:
            W = self.lm_head.weight
        return F.linear(h, W.to(h.dtype))
