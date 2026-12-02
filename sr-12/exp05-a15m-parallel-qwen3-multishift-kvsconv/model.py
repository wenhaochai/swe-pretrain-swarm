"""Group A `[A][15m]` Parallel-Qwen3 + `<eos>`-Isolated Multi-Tap `{t-1, t-2}` FFN Shift + 4-Tap K/V ShortConv (`sr-12/exp05-a15m-parallel-qwen3-multishift-kvsconv`).

Architecture (`Parallel-Qwen3-MultiShift`, `16L x 1024D, I=3072`, `260.0M` total / `192.9M` active & stored non-embed params):
  - `16` Parallel-Residual Qwen3 blocks (`self.layers = nn.ModuleList`, 64 2-D BF16 matrices -> 2/rank ZERO-pad ZeRO-1 NorMuonH on 8xH100).
  - `SWA-1024 : Full-32K` `<eos>`-isolated GQA (`H=16, KV=4, hd=64`, global Full-32K at layers `5, 11, 15`, 13 SWA-1024 layers) via cached Hopper SM90
    `kernels-community/flash-attn3` (`version=1`, `window_size=(1023, 0)` on sliding layers, `causal=True` on global layers).
  - Validated across TWO 2-seed `GenericZeRO1MuonH` unseen-repo `/data/train` ablations (`seeds=1337, 2027`):
      1. `<eos>`-Isolated Multi-Tap `{t-1, t-2, t}` FFN Channel Shift on `h2` (`1/4` `t-1` + `1/4` `t-2` + `1/2` `t`, `-0.612` BPB `[2/2]` seeds vs unshifted `Parallel-Qwen3` at `0` extra params & `0` extra FLOPs; cures token-locality of parallel SwiGLU),
      2. `<eos>`-Isolated 4-Tap Identity-Residual K/V Causal ShortConv (`k_sconv`, `v_sconv` of shape `(4, 1, KV*hd)` in FP32 AdamW),
      3. Calibrated Spherical Hyperball Geometry: `embed_init_std = 0.02` (`embed_gain = 1.0`), `out_proj_scale = 0.25` on `o_proj` & `down_proj` (`-0.085` BPB `[2/2]` seeds vs `1/D + 8x` parent), and **ZERO logit softcap** (avoids the `+0.612` BPB spherical `AdamH` softcap temperature throttle),
      4. Shared `1xD` token-conditioned sigmoid attention output gate `2 * sigmoid(h1 @ head_gate)` + QK-RMSNorm + `<eos>`-reset RoPE (`theta=500,000`).
  - Rule-1 compliant pure static causal LM trunk (`ptr_enable=0, dyn_eval=0, test_time_adaptation=False`).
"""
import base64
import inspect
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ordered_mix import score_head

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="parallel_qwen3_multishift_kvsconv",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    rope_theta=500000.0,
    embed_gain=1.0,
    embed_init_std=0.02,
    out_proj_scale=0.25,
    ffn_shift_mode="multitap12",
    sconv_kernel_size=4,
    use_head_gate=True,
    full_attn_every=6,
    sliding_window_size=1024,
    loop_start=0,
    loop_end=0,
    loop_num_passes=1,
    loop_gate_rank=0,
    n_layers_per_attn_res_block=1,
    moe_experts=0,
    moe_top_k=0,
    moe_shared_inter=0,
    moe_expert_inter=0,
    eps=1e-6,
    seq_len=32768,
)


# -------------------------------------------------------------------------------------- Lossless IsoHomoCopyTikTok BPE
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                return pb[int(ids[0])].decode("utf-8", errors="replace")
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ------------------------------------------------------------------------------------------- Document Boundaries & Meta
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_seqlen). Strictly causal: position t checks ids[:, t-1] == eos_id."""
    B, T = ids_2d.shape
    if B * T == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    return cu, int((cu[1:] - cu[:-1]).max())


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int = 8192, alpha: float = 0.1):
    """Group D zero-sync document bounds & lag masks (`sr-54/inkling-docmeta@6f05c06` + `sr-56/inkling-linear-docmeta@181f88f6`)."""
    dev = cu_seqlens.device
    if n_tokens == 0:
        z = torch.zeros(0, dtype=torch.int32, device=dev)
        zf = torch.zeros(0, dtype=torch.float32, device=dev)
        zm = torch.zeros(0, 1, dtype=torch.float32, device=dev)
        return z, z, zf, zm, zm, zm
    idx = torch.arange(n_tokens, device=dev, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg].contiguous()
        doc_end = cu_seqlens[seg + 1].contiguous()
        pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (pos[1:] >= 1).float().unsqueeze(-1)
    same2 = (pos[2:] >= 2).float().unsqueeze(-1)
    same3 = (pos[3:] >= 3).float().unsqueeze(-1)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ---------------------------------------------------------------------------------------------- Norms, Clips, Softcaps
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)



# ---------------------------------------------------------------------------- RoPE & Hopper SM90 FlashAttention-3 Varlen
def rope_tables(max_len: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)))
    freqs = torch.outer(torch.arange(max_len, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().contiguous(), emb.sin().contiguous()   # [max_len, head_dim] float32


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [N, H, hd], cos/sin: [N, hd] float32
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)


def doc_local_positions(cu_seqlens: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Zero-sync `<eos>`-reset document-local positions `0..L_seg-1` (`sr-56/inkling-linear-docmeta@181f88f6`)."""
    dev = cu_seqlens.device
    if n_tokens == 0:
        return torch.zeros(0, dtype=torch.long, device=dev)
    idx = torch.arange(n_tokens, device=dev, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        return idx.long()
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    seg = torch.repeat_interleave(lengths, output_size=n_tokens)
    doc_start = cu_seqlens[seg]
    return (idx - doc_start).long()


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


_FA3_CAPS = {}


def get_fa3_caps(H: int, KV: int, hd: int):
    """Probe cached Hopper SM90 FlashAttention-3 (`KNOWN_FAILURES.md #6` + `sr-11/exp03-fa3rope-inkling2-900s`)."""
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_CAPS[key] = (None, False, False)
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win_arg = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            glob_ok, win_ok = False, False
            try:
                o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
                o = o[0] if isinstance(o, tuple) else o
                torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                glob_ok = True
            except Exception:
                glob_ok = False
            if glob_ok and has_win_arg:
                try:
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(32, 0))
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    win_ok = True
                except Exception:
                    win_ok = False
        _FA3_CAPS[key] = (mod if glob_ok else None, glob_ok, win_ok)
    except Exception:
        _FA3_CAPS[key] = (None, False, False)
    return _FA3_CAPS[key]


class _FA2VarlenFallback(torch.autograd.Function):
    """FlashAttention-2 ATen varlen fallback (never dense `bmm` on GPU, `KNOWN_FAILURES.md #6`)."""
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int, window: int):
        wl = int(window - 1) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        ctx.wl = wl
        ctx.wr = wr
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out, lse, dq, dk, dv,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, None, None,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _cpu_varlen_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, window: int):
    """Exact f32-accumulated tiled varlen causal + sliding-window attention for CPU preflight & CPU checks."""
    enable_gqa = q.shape[1] != k.shape[1]
    outs = []
    idx64 = torch.arange(64, device=q.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            q_idx = (t0 + idx64)[:, None]
            k0 = max(0, t0 - window + 1) if window > 0 else 0
            k_idx = torch.arange(k0, t1, device=q.device)[None, :]
            dist = q_idx - k_idx
            mask = dist >= 0
            if window > 0:
                mask = mask & (dist < window)
            ot = F.scaled_dot_product_attention(
                qs[:, :, t0:t1], ks[:, :, k0:t1], vs[:, :, k0:t1],
                attn_mask=mask, enable_gqa=enable_gqa,
            )
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


@torch._dynamo.disable
def _fa3_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window: int,
) -> torch.Tensor:
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if q.is_cuda:
        H, KV, hd = q.shape[1], k.shape[1], q.shape[2]
        fa3_mod, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
        if window > 0:
            if fa3_mod is not None and win_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                    causal=True, window_size=(int(window - 1), 0),
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        else:
            if fa3_mod is not None and glob_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                    causal=True,
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        return _EnsureContigGrad.apply(_FA2VarlenFallback.apply(q, k, v, cu_seqlens, int(max_seqlen), int(window)))
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, int(window))


# ------------------------------------------------------------------ Parallel-Qwen3-MultiShift Compiled Pre/Post & Decoder
def _shift_h2_eos(
    h2: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    shift_code: int,
) -> torch.Tensor:
    """Strictly causal, `<eos>`-isolated channel shift on parallel FFN input `h2` (`0` params, `0` FLOPs):
      - `shift_code == 1` (`"half1"`): `1/2` channels shifted by `t-1`, `1/2` unshifted `t`.
      - `shift_code == 2` (`"multitap12"`): `1/4` `t-1` + `1/4` `t-2` + `1/2` `t`.
    """
    if shift_code <= 0:
        return h2
    N, D = h2.shape
    if shift_code == 1:
        half = D // 2
        if N >= 2:
            s1 = torch.cat((h2.new_zeros((1, half)), h2[:-1, :half]), dim=0) * same1
        else:
            s1 = h2.new_zeros((N, half))
        return torch.cat((s1, h2[:, half:]), dim=-1)
    q1 = D // 4
    q2 = D // 2
    if N >= 2:
        s1 = torch.cat((h2.new_zeros((1, q1)), h2[:-1, :q1]), dim=0) * same1
    else:
        s1 = h2.new_zeros((N, q1))
    if N >= 3:
        s2 = torch.cat((h2.new_zeros((2, q2 - q1)), h2[:-2, q1:q2]), dim=0) * same2
    elif N == 2:
        s2 = torch.cat((h2.new_zeros((2, q2 - q1)),), dim=0)
    else:
        s2 = h2.new_zeros((N, q2 - q1))
    return torch.cat((s1, s2, h2[:, q2:]), dim=-1)


def _causal_sconv4_eos(
    u: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """`<eos>`-isolated 4-tap identity-residual depthwise causal short convolution (`w` shape `[4, 1, D_kv]`, zero-init)."""
    N, D_kv = u.shape
    wb = w.squeeze(1).to(u.dtype)
    out = u + u * wb[3]
    if N >= 2:
        u1 = torch.cat((u.new_zeros((1, D_kv)), u[:-1]), dim=0) * same1
        out = out + u1 * wb[2]
    if N >= 3:
        u2 = torch.cat((u.new_zeros((2, D_kv)), u[:-2]), dim=0) * same2
        out = out + u2 * wb[1]
    if N >= 4:
        u3 = torch.cat((u.new_zeros((3, D_kv)), u[:-3]), dim=0) * same3
        out = out + u3 * wb[0]
    return out


def _qwen_block_pre(
    x: torch.Tensor,
    n1: torch.Tensor,
    n2: torch.Tensor,
    w_qkv: torch.Tensor,
    w_gu: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    k_sconv: torch.Tensor | None,
    v_sconv: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    eps: float,
    shift_code: int,
):
    N = x.shape[0]
    h1 = rms_norm(x, n1, eps).to(torch.bfloat16)
    h2 = rms_norm(x, n2, eps).to(torch.bfloat16)
    if shift_code > 0:
        h2 = _shift_h2_eos(h2, same1, same2, shift_code)
    qkv = F.linear(h1, w_qkv.to(torch.bfloat16))
    q_flat, k_flat, v_flat = qkv.split((H * hd, KV * hd, KV * hd), dim=-1)
    if k_sconv is not None:
        k_flat = _causal_sconv4_eos(k_flat, k_sconv, same1, same2, same3)
    if v_sconv is not None:
        v_flat = _causal_sconv4_eos(v_flat, v_sconv, same1, same2, same3)
    q = apply_rope(rms_norm(q_flat.view(N, H, hd), q_norm, eps), cos, sin)
    k = apply_rope(rms_norm(k_flat.view(N, KV, hd), k_norm, eps), cos, sin)
    v = v_flat.view(N, KV, hd)
    gu = F.linear(h2, w_gu.to(torch.bfloat16))
    return h1, q, k, v, gu


def _qwen_block_post(
    x: torch.Tensor,
    h1: torch.Tensor,
    attn_out: torch.Tensor,
    w_o: torch.Tensor,
    head_gate: torch.Tensor | None,
    gu: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    N = x.shape[0]
    a_flat = attn_out.reshape(N, -1)
    if head_gate is not None:
        gain = 2.0 * torch.sigmoid((h1.float() * head_gate.float()).sum(dim=-1, keepdim=True))
        a_flat = (a_flat.float() * gain).to(torch.bfloat16)
    a_proj = F.linear(a_flat.to(torch.bfloat16), w_o.to(torch.bfloat16))
    g, u = gu.chunk(2, dim=-1)
    m_proj = F.linear(F.silu(g) * u, w_down.to(torch.bfloat16))
    return (x.float() + a_proj.float() + m_proj.float()).to(torch.bfloat16)


_QWEN_PRE = _qwen_block_pre
_QWEN_POST = _qwen_block_post


def compile_blocks(**kw):
    """Compile fixed-shape dense pre/post graphs; keep varlen FA3 eager (`/opt/start/arch/qwen3/model.py`)."""
    global _QWEN_PRE, _QWEN_POST
    if torch.cuda.is_available():
        get_fa3_caps(CONFIG["heads"], CONFIG["kv_heads"], CONFIG["head_dim"])
    _QWEN_PRE = torch.compile(_qwen_block_pre, **kw)
    _QWEN_POST = torch.compile(_qwen_block_post, **kw)


def uncompile_blocks():
    global _QWEN_PRE, _QWEN_POST
    _QWEN_PRE = _qwen_block_pre
    _QWEN_POST = _qwen_block_post


_SHIFT_MODE_MAP = {
    "none": 0,
    "0": 0,
    "half1": 1,
    "1": 1,
    "multitap12": 2,
    "2": 2,
}


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D = int(c["hidden"])
        I = int(c["inter"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        n_layers = int(c["layers"])
        assert H % KV == 0
        self.layer_idx = int(layer_idx)
        self.H, self.KV, self.hd = H, KV, hd
        self.eps = float(c["eps"])
        full_every = max(1, int(c.get("full_attn_every", 6)))
        self.is_sliding = (((layer_idx + 1) % full_every) != 0) and (layer_idx != n_layers - 1)
        self.window = int(c["sliding_window_size"]) if self.is_sliding else 0

        raw_shift = str(c.get("ffn_shift_mode", "multitap12")).strip().lower()
        self.shift_code = int(_SHIFT_MODE_MAP.get(raw_shift, 2))
        self.sconv_k = int(c.get("sconv_kernel_size", 4))

        # 1-D / 3-D FP32 parameters so `GenericZeRO1MuonH` routes to FP32 AdamW (`wd=0.0`), never NorMuonH!
        self.n1 = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.n2 = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.q_norm = nn.Parameter(torch.ones(hd, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(hd, dtype=torch.float32))
        if bool(c.get("use_head_gate", True)):
            self.head_gate = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        else:
            self.register_parameter("head_gate", None)

        if self.sconv_k == 4:
            self.k_sconv = nn.Parameter(torch.zeros((4, 1, KV * hd), dtype=torch.float32))
            self.v_sconv = nn.Parameter(torch.zeros((4, 1, KV * hd), dtype=torch.float32))
        elif self.sconv_k == 0:
            self.register_parameter("k_sconv", None)
            self.register_parameter("v_sconv", None)
        else:
            raise ValueError(f"Unsupported sconv_kernel_size={self.sconv_k}; expected 0 or 4")

        # 2-D BF16 projections (`name.startswith("layers.")` -> 16 per shape = 2 per GPU on 8xH100, ZERO Muon padding!)
        self.qkv_proj = nn.Linear(D, (H + 2 * KV) * hd, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(H * hd, D, bias=False, dtype=torch.bfloat16)
        self.gate_up = nn.Linear(D, 2 * I, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(I, D, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        h1, q, k, v, gu = _QWEN_PRE(
            x, self.n1, self.n2,
            self.qkv_proj.weight, self.gate_up.weight,
            self.q_norm, self.k_norm,
            self.k_sconv, self.v_sconv,
            cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, self.eps, self.shift_code,
        )
        attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        return _QWEN_POST(x, h1, attn_out, self.o_proj.weight, self.head_gate, gu, self.down_proj.weight)


class ParallelQwen3Winner(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        D = int(self.c["hidden"])
        self.embed_gain = float(self.c.get("embed_gain", 1.0))
        self.embed = nn.Embedding(int(self.c["vocab"]), D, dtype=torch.float32)
        # Named `self.layers` so `GenericZeRO1MuonH` (`name.startswith("layers.")`) shards all 2D matrices across 8 GPUs!
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(int(self.c["layers"]))])
        self.norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False, dtype=torch.bfloat16)
        max_ctx = max(int(self.c.get("seq_len", 32768)), 32768)
        cos, sin = rope_tables(max_ctx, int(self.c["head_dim"]), float(self.c.get("rope_theta", 500000.0)), torch.device("cpu"))
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        emb_std = float(self.c.get("embed_init_std", 0.02))
        out_scale = float(self.c.get("out_proj_scale", 0.25))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z * emb_std)
        self.lm_head.weight.copy_((z / math.sqrt(float(D))).to(self.lm_head.weight.dtype))
        self.norm.fill_(1.0)

        for blk in self.layers:
            for lin in (blk.qkv_proj, blk.gate_up):
                lin.weight.copy_((tn(lin.weight.shape) / math.sqrt(float(lin.weight.shape[1]))).to(lin.weight.dtype))
            for lin in (blk.o_proj, blk.down_proj):
                lin.weight.copy_((out_scale * tn(lin.weight.shape) / math.sqrt(float(lin.weight.shape[1]))).to(lin.weight.dtype))
            blk.n1.fill_(1.0)
            blk.n2.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.head_gate is not None:
                blk.head_gate.zero_()
            if blk.k_sconv is not None:
                blk.k_sconv.zero_()
            if blk.v_sconv is not None:
                blk.v_sconv.zero_()

    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.0, max_bias: float = 0.5, use_ddp: bool = False, return_stats: bool = False):
        return 1.0, 1.0

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_stored_non_embed=non_emb,
            logical_active_non_embed=non_emb,
        )

    def _ensure_rope(self, need_len: int, dev: torch.device):
        if self._rope_cos.device != dev or self._rope_cos.shape[0] < need_len:
            new_len = max(need_len, int(self.c.get("seq_len", 32768)), 32768)
            cos, sin = rope_tables(new_len, int(self.c["head_dim"]), float(self.c.get("rope_theta", 500000.0)), dev)
            self._rope_cos = cos
            self._rope_sin = sin

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        collect_moe_counts: bool = False,
    ) -> torch.Tensor:
        """ids [N] (flattened packed rows or scoring window) -> final-normed hidden states [N, D] in bf16."""
        n_tok = ids.numel()
        if n_tok == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=torch.bfloat16, device=ids.device)
        mx = int(max_seqlen) if int(max_seqlen) > 0 else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        self._ensure_rope(mx, ids.device)
        pos_raw = doc_local_positions(cu_seqlens, n_tok)
        pos = pos_raw.clamp(0, self._rope_cos.shape[0] - 1)
        cos = self._rope_cos.index_select(0, pos)
        sin = self._rope_sin.index_select(0, pos)
        same1 = (pos_raw >= 1).unsqueeze(-1).to(torch.bfloat16)
        same2 = (pos_raw >= 2).unsqueeze(-1).to(torch.bfloat16)
        same3 = (pos_raw >= 3).unsqueeze(-1).to(torch.bfloat16)

        x = (self.embed_gain * self.embed(ids)).to(torch.bfloat16)
        for blk in self.layers:
            x = blk(x, cos, sin, same1, same2, same3, cu_seqlens, mx)
        return rms_norm(x, self.norm, float(self.c["eps"])).to(torch.bfloat16)


# Compatibility aliases for shared training harness
Inkling2MoE = ParallelQwen3Winner
Inkling2Mini = ParallelQwen3Winner


# ------------------------------------------------------------------------------------------- Spec 8.2 Scoring Interface
class _M:
    """Stateless strictly-causal Spec 8.2 model object (`sr-53/inkling-score-head@ddffb469` BF16 logits on CUDA)."""

    def __init__(self, model: ParallelQwen3Winner, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.context = int(context)
        self.num_passes = num_passes
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.test_time_adaptation = False
        self._is_copy_tok = isinstance(tok, CopyTikTok)
        self._W_head = model.lm_head.weight.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_copy_tok:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, self._W_head.shape[0]), dtype=torch.bfloat16, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes, collect_moe_counts=False)
        if self.device.type == "cuda":
            return score_head(h, self._W_head, chunk=4096).view(B, T, -1)
        out = torch.empty((B * T, self._W_head.shape[0]), dtype=torch.float32, device=self.device)
        w_f32 = self._W_head.float()
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = h[i:i + 4096].float() @ w_f32.t()
        return out.view(B, T, -1)


def load(out_dir: str, device):
    """Required 2-arg Spec 8.2 loader (`load(out_dir, device)`)."""
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = dict(CONFIG, **cfg["model"])
    eval_passes = mcfg.get("eval_num_passes", None)

    custom_tok_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_tok_path):
        tok = CopyTikTok.load(custom_tok_path)
    else:
        from tokenizers import Tokenizer
        tok_path = cfg.get("tokenizer_path") or resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"))
        tok = Tokenizer.from_file(tok_path)

    model = ParallelQwen3Winner(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return _M(model, tok, dev, mcfg["seq_len"], num_passes=eval_passes)
