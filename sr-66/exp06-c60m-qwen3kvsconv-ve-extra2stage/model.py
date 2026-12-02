"""Group C `[C][unlimited]` 6h Flagship: Cross-Family Pure-Static K=2 Ensemble
(`Inkling2CoreMoE` + `DeepQwen3KVsconvVE`: Looped RelLag-SWA CoreMoE + Unlooped 24L Hopper-FA3 Qwen3 with
4-tap K/V ShortConv, Untied Token Value Embeddings, Asymmetric Sigmoid Logit Softcap, & Fused BlockAttnRes).

100% Rule 1 compliant: pure static causal LM trunks — ZERO copy / pointer / copy-mixer / TTA modules.
Spec 8.2 interface: `load(out_dir, device) -> _M / _MEns` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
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
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
    "/data/train/tokenizer.json",
)

CONFIG = dict(
    arch="inkling2_coremoe",
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=16,
    # Core-Only MoE: dense prelude (0..2) + looped MoE core (3..8) + dense coda (9..11)
    moe_enable=True,
    moe_start=3,
    moe_end=9,
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_inter=1024,
    moe_expert_inter=1024,
    checkpoint_loop=True,
    logit_softcap="none",
    eps=1e-6,
    seq_len=32768,
)

# Heterogeneous K=2 Pure-Trunk CoreMoE presets for [C][unlimited] 6h Flagship
CONFIG_WIDE_16E = dict(
    **CONFIG,
    # Member A: Wide 12L=24v D=1024, 16 fine-grained routed experts (505M phys / 241M act / 1.21B log)
)
CONFIG_WIDE_16E.update(
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=16,
    moe_enable=True,
    moe_start=3,
    moe_end=9,
    moe_num_experts=16,
    moe_top_k=2,
    moe_shared_inter=1024,
    moe_expert_inter=1024,
)

CONFIG_DEEP18_8E = dict(
    **CONFIG,
    # Member B: Deep 18L=30v D=896 (5 full-32K attn visits), 8 routed experts (339M phys / 252M act / 645M log)
)
CONFIG_DEEP18_8E.update(
    hidden=896,
    inter=2688,
    layers=18,
    heads=14,
    kv_heads=2,
    head_dim=64,
    loop_start=6,
    loop_end=12,
    loop_num_passes=3,
    loop_gate_rank=16,
    moe_enable=True,
    moe_start=6,
    moe_end=12,
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_inter=896,
    moe_expert_inter=896,
)

# Orthogonal Family B: Unlooped Deep Qwen3 + 4-tap K/V ShortConv + Untied Token VE + Asym Sigmoid Softcap + BlockAttnRes
CONFIG_DEEP24_QWEN_VE = dict(
    arch="qwen3_kvsconv_ve",
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    hidden=1280,
    inter=3072,
    layers=24,
    heads=20,
    kv_heads=4,
    head_dim=64,
    rope_theta=1000000.0,
    sliding_window_size=2048,
    global_every=4,                # layers 3, 7, 11, 15, 19, 23 are Full-32K global (3:1 SWA-2048:Full)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    ve_layers=[1, 2, 3, 4, 19, 20, 21, 22],
    ve_gate_dim=32,
    ve_init_std=0.02,
    n_layers_per_attn_res_block=4,
    out_init_scale=0.5,
    checkpoint_every=2,            # halves activation VRAM (~14 GiB) at <10% compute cost
    logit_softcap="asym_sigmoid",  # 23.0 * sigmoid((raw + 5.0) / 7.5)
    eps=1e-6,
    seq_len=32768,
)

CONFIG_DEEP16_QWEN_VE = dict(
    **CONFIG_DEEP24_QWEN_VE,
)
CONFIG_DEEP16_QWEN_VE.update(
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    ve_layers=[1, 2, 3, 12, 13, 14],
    checkpoint_every=0,
)

CONFIG_TINY_QWEN_VE = dict(
    **CONFIG_DEEP24_QWEN_VE,
)
CONFIG_TINY_QWEN_VE.update(
    hidden=128,
    inter=256,
    layers=4,
    heads=4,
    kv_heads=2,
    head_dim=32,
    sliding_window_size=64,
    global_every=2,
    ve_layers=[0, 3],
    ve_gate_dim=16,
    n_layers_per_attn_res_block=2,
    checkpoint_every=0,
    seq_len=256,
)


def apply_logit_softcap(logits: torch.Tensor, mode: str = "none") -> torch.Tensor:
    """Exact logit softcap (`asym_sigmoid`: `23.0 * sigmoid((raw + 5.0) / 7.5)` from GROUP_A controlled win)."""
    if mode == "asym_sigmoid":
        return 23.0 * torch.sigmoid((logits + 5.0) * (1.0 / 7.5))
    return logits


# ---------------------------------------------------------------------------------------------- CopyTikTok tokenizer
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(self, pat_str: str, mergeable_ranks: dict, special_tokens: dict, vocab_size: int, bos_id: int, eos_id: int):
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

    def encode_batch_numpy(self, texts: list, num_threads: int = 4, executor=None) -> list:
        """Native uint16 numpy retokenization via tiktoken.encode_to_numpy (~2.9x faster, bit-exact)."""
        enc = self._enc
        if not hasattr(enc, "encode_to_numpy"):
            return [np.asarray(x, dtype=np.uint16) for x in self.encode_batch(texts, num_threads=num_threads)]
        def _enc_one(s: str) -> np.ndarray:
            if not s:
                return np.empty(0, dtype=np.uint16)
            return enc.encode_to_numpy(s, allowed_special="all").astype(np.uint16, copy=False)
        nt = max(1, int(num_threads))
        if nt <= 1 or len(texts) <= 1:
            return [_enc_one(t) for t in texts]
        if executor is not None:
            return list(executor.map(_enc_one, texts))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=nt) as ex:
            return list(ex.map(_enc_one, texts))

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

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
        if src not in escaped_targets and bij_lut[src] < 0 and bij_lut[dst] < 0:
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
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"tokenizer.json not found in {candidates}")


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    if T == 0:
        cu = torch.zeros(1, dtype=torch.int32, device=ids_2d.device)
        return cu, 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Group-D zero-sync linear document-metadata expansion (from sr-54/inkling-docmeta)."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    start, end = (v.contiguous() for v in bounds.unbind(1))
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else start.new_zeros((0, 1), dtype=torch.float32)
    same2 = (pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else start.new_zeros((0, 1), dtype=torch.float32)
    same3 = (pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else start.new_zeros((0, 1), dtype=torch.float32)
    return start, end, scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# ------------------------------------------------------------------ Group-D SM90 Fused Inkling Triton Attention (sr-72)
if _HAS_TRITON:
    @triton.jit
    def _tile_bias(
        r, P_ptr, m0, n0,
        REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        # lag of (row mi, col ni) = m0 - n0 + mi - ni = base + (mi - ni + BN - 1)
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)   # [DR, LAGW]
        t = tl.dot(r, pseg.to(r.dtype))                                                            # [BM, LAGW] fp32
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)                    # [BM, BN]
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(
            R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(
            OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (acc / l_i[:, None]).to(q.dtype),
            mask=mask_m[:, None],
        )
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]                 # [BM, LAGW]
        inv_ok = (inv >= 0) & (inv < BN)
        inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            # Single branch: preserves SSA dominance on real CUDA sm_90 (sr-68 / sr-72)
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                dsb = tl.where(dist < REL, ds, 0.0)
                dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)           # [BM, LAGW]
                dtc = dt.to(r.dtype)
                dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                     # [BM, DR]
                dpseg = tl.dot(tl.trans(r), dtc)                                                  # [DR, LAGW] fp32
                lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(
            DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (dq * sm_scale).to(q.dtype),
            mask=mask_m[:, None],
        )
        tl.store(
            DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
            dr.to(r.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            for g in range(0, GQA):   # rolled GQA eliminates 2048-3248B sm_90 register spill (sr-59 / sr-72)
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(
            DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            (dk * sm_scale).to(k.dtype),
            mask=mask_n[:, None],
        )
        tl.store(
            DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            dv.to(v.dtype),
            mask=mask_n[:, None],
        )


def _attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """Precompute per-block kv_lo (floored to BN) and q_hi (one past last query)."""
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


class _InklingTritonAttn(torch.autograd.Function):
    """Group-D fused in-kernel rel-bias Inkling attention (sr-72): 0B rel_logits HBM, 0B fwd / <=24B bwd sm_90 spill."""
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
        is_sliding: bool, window: int, rel_ext: int,
        fwd_kv_lo=None, bwd_kv_lo=None, bwd_q_hi=None,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        N, H, HD = q.shape
        if N == 0:
            ctx.is_empty = True
            return torch.empty_like(q)
        ctx.is_empty = False
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()                     # [REL, DR]
        sinks_f = sinks.float().contiguous()
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = _InklingTritonAttn.FWD_TILE
        kv_lo = fwd_kv_lo if fwd_kv_lo is not None else _attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)[0]
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _inkling_attn_fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, bwd_kv_lo, bwd_q_hi)
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = _InklingTritonAttn.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.is_empty:
            return dout, None, None, None, None, None, None, None, None, None, None, None, None, None
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, bwd_kv_lo, bwd_q_hi = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        if bwd_kv_lo is not None and bwd_q_hi is not None:
            kv_lo, q_hi = bwd_kv_lo, bwd_q_hi
        else:
            kv_lo, q_hi = _attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = _InklingTritonAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _inkling_attn_bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common,
        )
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None, None, None


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# -------------------------------------------------------- Group-D SM90 Fused Block AttnRes (sr-71) & Message Gate
if _HAS_TRITON:
    @triton.jit
    def _ar_col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _ar_pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _ar_pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _ar_col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _ar_col(pr, cw, KP + NB)[:, None] * x
                acc2 = _ar_col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _ar_col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _ar_col(pr, cw, KP + k)[:, None] * x
                    acc2 += _ar_col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D
            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _ar_col(ds, cw, NB)
                dx = _ar_col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _ar_col(ds, cw, KP + NB)
                    ds2 = _ar_col(ds, cw, 2 * KP + NB)
                    dx += _ar_col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _ar_col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _ar_col(ds, cw, k)
                    dx = _ar_col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _ar_col(ds, cw, KP + k)
                        ds2 = _ar_col(ds, cw, 2 * KP + k)
                        dx += _ar_col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _ar_col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _ar_pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)

    class _BlockAttnRes(torch.autograd.Function):
        FWD_CFG = (8, 64, 4)
        BWD_CFG = (8, 64, 4)
        BWD_TILES = 16

        @staticmethod
        def forward(ctx, query, partial, eps, *blocks):
            nq = 1 if query.ndim == 1 else query.shape[0]
            D = partial.shape[-1]
            N = partial.numel() // D
            if N == 0:
                ctx.is_empty = True
                ctx.meta = (nq, D, query.shape, query.dtype, partial.dtype, tuple(b.dtype for b in blocks))
                return torch.empty((nq, 0, D), device=partial.device, dtype=torch.float32)
            ctx.is_empty = False
            partial_c = partial.contiguous()
            blocks_c = tuple(b.contiguous() for b in blocks)
            qw = query.reshape(nq, D).contiguous()
            nb = len(blocks_c)
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = triton.next_power_of_2(nq * kp)
            out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
            rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
            probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
            bn, bd, nw = _BlockAttnRes.FWD_CFG
            scale = D ** -0.5
            _ar_fwd_kernel[(triton.cdiv(N, bn),)](
                blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
                D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
            )
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (nq, kp, w, N, D, scale, query.shape)
            return out

        @staticmethod
        def backward(ctx, gout):
            if ctx.is_empty:
                nq, D, qshape, qdt, pdt, bdts = ctx.meta
                return (
                    torch.zeros(qshape, device=gout.device, dtype=qdt),
                    torch.empty((0, D), device=gout.device, dtype=pdt),
                    None,
                    *(torch.empty((0, D), device=gout.device, dtype=dt) for dt in bdts),
                )
            qw, partial, rstd, probs, *blocks = ctx.saved_tensors
            nq, kp, w, N, D, scale, qshape = ctx.meta
            g = gout.contiguous()
            bn, bd, nw = _BlockAttnRes.BWD_CFG
            grid = triton.cdiv(N, bn * _BlockAttnRes.BWD_TILES)
            d_blocks = tuple(torch.empty_like(b) for b in blocks)
            d_partial = torch.empty_like(partial)
            dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
            _ar_bwd_kernel[(grid,)](
                tuple(blocks) or (partial,), partial, qw, g, rstd, probs,
                d_blocks or (d_partial,), d_partial, dq_part,
                N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w,
                BLOCK_N=bn, BLOCK_D=bd, TILES=_BlockAttnRes.BWD_TILES, num_warps=nw,
            )
            dq = (dq_part.sum(0) * scale).reshape(qshape).to(qw.dtype)
            return (dq, d_partial, None, *d_blocks)


def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def _block_attn_res_dispatch(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    if (
        _HAS_TRITON
        and partial.is_cuda
        and partial.shape[-1] >= 16
        and (query.ndim == 1 or query.shape[0] in (1, 3))
        and len({b.dtype for b in normed_blocks}) <= 1
    ):
        out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
        return out[0] if query.ndim == 1 else out.unbind(0)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(h: torch.Tensor, m: torch.Tensor, w_down: torch.Tensor, w_forget: torch.Tensor, w_msg: torch.Tensor, eps: float) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_dispatch
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & CoreMoE
def _sliding_attn_pre(
    q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
    wsink, wrel, rel_scale, same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    q = scaled_l2_clip(F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd), q_scale.view(H, hd), qk_clip)
    k = l2_clip(static_sconv(F.linear(k_in, wk.to(torch.bfloat16)), k_sconv_w, same1, same2, same3).view(N, KV, hd), qk_clip)
    v = unweighted_rms_norm_f32(static_sconv(F.linear(v_in, wv.to(torch.bfloat16)), v_sconv_w, same1, same2, same3).view(N, KV, hd), eps).to(q_in.dtype)
    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_states = scaled_l2_clip(F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in, k_in, v_in, wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj,
    wsink, wrel, rel_scale, log_scale, same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q = (scaled_l2_clip(F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)
    k = l2_clip(dynamic_sconv(F.linear(k_in, wk.to(torch.bfloat16)), k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd), qk_clip)
    v = unweighted_rms_norm_f32(dynamic_sconv(F.linear(v_in, wv.to(torch.bfloat16)), v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd), eps).to(q_in.dtype)
    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_states = (scaled_l2_clip(F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _softcap_swiglu_act(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gf, uf = gate.float(), up.float()
    return (softcap(gf, gate_cap) * torch.sigmoid(gf) * softcap(uf, up_cap)).to(torch.bfloat16)


def _mlp_and_sconv(mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, eps: float):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16))
    up = F.linear(h, wu.to(torch.bfloat16))
    act = _softcap_swiglu_act(gate, up, gate_cap, up_cap)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _moe_shared_fn(h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gate = F.linear(h, wg.to(torch.bfloat16))
    up = F.linear(h, wu.to(torch.bfloat16))
    act = _softcap_swiglu_act(gate, up, gate_cap, up_cap)
    return F.linear(act, wd.to(torch.bfloat16))


def _moe_post_sconv(out: torch.Tensor, pm_sconv_w: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _apply_rope_fn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat((-xf[..., d:], xf[..., :d]), dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _qwen_attn_pre(
    h_in: torch.Tensor,
    ln_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    qn_w: torch.Tensor,
    kn_w: torch.Tensor,
    k_sconv_w: torch.Tensor,
    v_sconv_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    eps: float,
):
    N = h_in.shape[0]
    xn = rms_norm_f32(h_in, ln_w, eps).to(torch.bfloat16)
    q = F.linear(xn, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(xn, wk.to(torch.bfloat16))
    v_raw = F.linear(xn, wv.to(torch.bfloat16))
    k = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    q = rms_norm_f32(q, qn_w, eps).to(torch.bfloat16)
    k = rms_norm_f32(k, kn_w, eps).to(torch.bfloat16)
    q = _apply_rope_fn(q, cos, sin)
    k = _apply_rope_fn(k, cos, sin)
    return xn, q, k, v


def _qwen_attn_out(h_res: torch.Tensor, attn_out: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    N = h_res.shape[0]
    y = F.linear(attn_out.reshape(N, -1).to(torch.bfloat16), wo.to(torch.bfloat16))
    return (h_res.float() + y.float()).to(torch.bfloat16)


def _qwen_mlp_stage(
    h_res: torch.Tensor,
    h_in: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    xn = rms_norm_f32(h_in, ln_w, eps).to(torch.bfloat16)
    g = F.linear(xn, wg.to(torch.bfloat16))
    u = F.linear(xn, wu.to(torch.bfloat16))
    act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    y = F.linear(act, wd.to(torch.bfloat16))
    return (h_res.float() + y.float()).to(torch.bfloat16)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MOE_ACT = _softcap_swiglu_act
_MOE_SHARED = _moe_shared_fn
_MOE_POST = _moe_post_sconv
_QWEN_PRE = _qwen_attn_pre
_QWEN_OUT = _qwen_attn_out
_QWEN_MLP = _qwen_mlp_stage


_COMPILED_CACHE = None
_IS_COMPILED = False


def compile_blocks(**kw):
    """Compile fixed-shape dense stages; Triton/FA3 attention, fused BlockAttnRes, & grouped_mm run directly."""
    global _COMPILED_CACHE
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.cache_size_limit = max(64, int(_dynamo.config.cache_size_limit))
        if hasattr(_dynamo.config, "accumulated_cache_size_limit"):
            _dynamo.config.accumulated_cache_size_limit = max(256, int(_dynamo.config.accumulated_cache_size_limit))
    except Exception:
        pass
    _COMPILED_CACHE = (
        torch.compile(_sliding_attn_pre, **kw),
        torch.compile(_full_attn_pre, **kw),
        torch.compile(_attn_out_and_sconv, **kw),
        torch.compile(_mlp_and_sconv, **kw),
        torch.compile(_msg_gate_fn, **kw),
        _block_attn_res_dispatch if _HAS_TRITON else torch.compile(_block_attn_res_impl, **kw),
        torch.compile(_softcap_swiglu_act, **kw),
        torch.compile(_moe_shared_fn, **kw),
        torch.compile(_moe_post_sconv, **kw),
        torch.compile(_qwen_attn_pre, **kw),
        torch.compile(_qwen_attn_out, **kw),
        torch.compile(_qwen_mlp_stage, **kw),
    )
    set_compiled_blocks(True)


def set_compiled_blocks(enabled: bool) -> bool:
    """Zero-cost toggle between compiled fixed-shape stages and eager stages (prevents variable-len eval recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _BLOCK_AR, _MOE_ACT, _MOE_SHARED, _MOE_POST
    global _QWEN_PRE, _QWEN_OUT, _QWEN_MLP, _IS_COMPILED
    prev = _IS_COMPILED
    if enabled and _COMPILED_CACHE is not None:
        (
            _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST,
            _MSG_GATE, _BLOCK_AR, _MOE_ACT, _MOE_SHARED, _MOE_POST,
            _QWEN_PRE, _QWEN_OUT, _QWEN_MLP,
        ) = _COMPILED_CACHE
        _IS_COMPILED = True
    else:
        _SLIDE_PRE = _sliding_attn_pre
        _FULL_PRE = _full_attn_pre
        _ATTN_POST = _attn_out_and_sconv
        _MLP_POST = _mlp_and_sconv
        _MSG_GATE = _msg_gate_fn
        _BLOCK_AR = _block_attn_res_dispatch if _HAS_TRITON else _block_attn_res_impl
        _MOE_ACT = _softcap_swiglu_act
        _MOE_SHARED = _moe_shared_fn
        _MOE_POST = _moe_post_sconv
        _QWEN_PRE = _qwen_attn_pre
        _QWEN_OUT = _qwen_attn_out
        _QWEN_MLP = _qwen_mlp_stage
        _IS_COMPILED = False
    return prev


def reset_compiled_blocks():
    """Clear compiled primitive wrappers and reset TorchDynamo state (clean VRAM/cache handoff between K=2 members)."""
    global _COMPILED_CACHE
    set_compiled_blocks(False)
    _COMPILED_CACHE = None
    try:
        import torch._dynamo as _dynamo
        _dynamo.reset()
    except Exception:
        pass


if _HAS_TRITON:
    @triton.jit
    def _causal_linear_bf16_kernel(
        X_ptr, W_ptr, Y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fixed-tile zero-split-K BF16 matmul Y[M, N] = X[M, K] @ W[N, K]^T for 0.00e+00 bitwise causal eval."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(
                X_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                W_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(
            Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _causal_linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Prefix-invariant fixed-tile BF16 linear on CUDA (exact F.linear on CPU)."""
    M, K = x.shape
    N = w.shape[0]
    if M == 0:
        return x.new_empty((0, N), dtype=torch.bfloat16)
    if _HAS_TRITON and x.is_cuda:
        xc = x.to(torch.bfloat16).contiguous()
        wc = w.to(torch.bfloat16).contiguous()
        y = torch.empty((M, N), device=xc.device, dtype=torch.bfloat16)
        BM, BN, BK = 32, 64, 64
        _causal_linear_bf16_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            xc, wc, y,
            M, N, K,
            xc.stride(0), xc.stride(1),
            wc.stride(0), wc.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
        return y
    return F.linear(x, w.to(x.dtype))


class _ContiguousGrad(torch.autograd.Function):
    """Identity in forward; guarantees contiguous grad_output in backward for SM90 F.grouped_mm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.contiguous()


class CoreMoE(nn.Module):
    """Pass-Conditioned Shared + Top-K Sigmoid-SqrtGate Softcapped-SwiGLU MoE (`1s@1024 + top2/8@1024`).

    - Routed expert weights `[E, out, in]` are marked `_is_moe_expert = True` so `ShardedMuonH` updates each
      expert independently on its own Frobenius sphere with zero padding across `world=8`.
    - `load_bias[P, E]` is strictly READ-ONLY inside `forward()` (100% safe under gradient checkpointing
      and DDP) and updated once per optimizer step in `train.py` from global `all_reduce` token counts.
    - Training (CUDA): zero-sync 16-row-aligned 2-GEMM fused `F.grouped_mm` (SM90 CUTLASS WGMMA) with
      `_ContiguousGrad` backward safety and tail zero-masking.
    - Eval: fixed-tile zero-split-K `_causal_linear_bf16` for `0.00e+00` bitwise prefix invariance at all `N`.
    """

    def __init__(self, D: int, I_s: int, I_e: int, E: int, top_k: int, num_passes: int, gate_cap: float, up_cap: float):
        super().__init__()
        self.D = int(D)
        self.I_s = int(I_s)
        self.I_e = int(I_e)
        self.E = int(E)
        self.top_k = int(top_k)
        self.num_passes = int(num_passes)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)

        # Always-active shared expert
        self.shared_gate = nn.Linear(D, I_s, bias=False)
        self.shared_up = nn.Linear(D, I_s, bias=False)
        self.shared_down = nn.Linear(I_s, D, bias=False)

        # Routed experts in nn.Linear [E, out, in] layout -> transpose(-1, -2) is col-major for F.grouped_mm
        self.w_gate = nn.Parameter(torch.empty(E, I_e, D))
        self.w_up = nn.Parameter(torch.empty(E, I_e, D))
        self.w_down = nn.Parameter(torch.empty(E, D, I_e))
        self.w_gate._is_moe_expert = True
        self.w_up._is_moe_expert = True
        self.w_down._is_moe_expert = True

        # Pass-conditioned lightweight router (3D -> Adam) + loss-free load balance bias buffer
        self.router_w = nn.Parameter(torch.empty(num_passes, E, D))
        self.register_buffer("load_bias", torch.zeros(num_passes, E, dtype=torch.float32))
        self._last_counts: list[torch.Tensor | None] = [None] * num_passes

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        N, D = h.shape
        if N == 0:
            return h.new_empty((0, D))
        p_idx = pass_idx if pass_idx < self.num_passes else (self.num_passes - 1)
        E, K = self.E, self.top_k

        # Shared expert
        y_shared = _MOE_SHARED(h, self.shared_gate.weight, self.shared_up.weight, self.shared_down.weight, self.gate_cap, self.up_cap)

        # Pass-conditioned Sigmoid-SqrtGate routing (load_bias used ONLY for top-k selection)
        r_logits = F.linear(h, self.router_w[p_idx].to(h.dtype)).float()      # [N, E]
        scores = torch.sigmoid(r_logits)                                       # [N, E]
        choice = scores + self.load_bias[p_idx]                                # [N, E]
        _, topk_idx = torch.topk(choice, k=K, dim=-1)                          # [N, K]
        g = scores.gather(1, topk_idx)                                         # [N, K] unbiased sigmoid
        g_norm = g / g.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = torch.sqrt((float(K) * g_norm).clamp(min=1e-4))              # [N, K], sum(w^2) == K

        wg = self.w_gate.to(torch.bfloat16)
        wu = self.w_up.to(torch.bfloat16)
        wd = self.w_down.to(torch.bfloat16)

        if not self.training:
            # Prefix-invariant fixed-tile BF16 linear on CUDA (0.00e+00 bitwise causal_check across all N)
            y_routed = torch.zeros((N, D), device=h.device, dtype=torch.float32)
            for e in range(E):
                tok_pos, slot_pos = torch.nonzero(topk_idx == e, as_tuple=True)
                if tok_pos.numel() == 0:
                    continue
                he = h.index_select(0, tok_pos)
                ge = _causal_linear_bf16(he, wg[e])
                ue = _causal_linear_bf16(he, wu[e])
                ae = _softcap_swiglu_act(ge, ue, self.gate_cap, self.up_cap)
                ye = _causal_linear_bf16(ae, wd[e]).float()
                ye = ye * weights[tok_pos, slot_pos].unsqueeze(-1)
                y_routed.index_add_(0, tok_pos, ye)
            return (y_shared.float() + y_routed).to(h.dtype)

        flat_e = topk_idx.reshape(-1)                                          # [M = N*K]
        flat_w = weights.reshape(-1)                                           # [M]
        M = flat_e.shape[0]
        counts = torch.bincount(flat_e, minlength=E)                           # [E] int64
        self._last_counts[p_idx] = counts.detach()

        if not (h.is_cuda and hasattr(F, "grouped_mm")):
            # Exact per-expert fallback for CPU training / parity tests
            y_routed = torch.zeros((N, D), device=h.device, dtype=torch.float32)
            for e in range(E):
                tok_pos, slot_pos = torch.nonzero(topk_idx == e, as_tuple=True)
                if tok_pos.numel() == 0:
                    continue
                he = h.index_select(0, tok_pos)
                ge = F.linear(he, wg[e])
                ue = F.linear(he, wu[e])
                ae = _softcap_swiglu_act(ge, ue, self.gate_cap, self.up_cap)
                ye = F.linear(ae, wd[e]).float()
                ye = ye * weights[tok_pos, slot_pos].unsqueeze(-1)
                y_routed.index_add_(0, tok_pos, ye)
            return (y_shared.float() + y_routed).to(h.dtype)

        # Zero-sync 16-row-aligned 2-GEMM fused F.grouped_mm fast path (SM90 CUTLASS)
        pad_counts = ((counts + 15) // 16) * 16
        offs_pad = pad_counts.cumsum(0, dtype=torch.int32)
        max_M_pad = ((M + 16 * E + 15) // 16) * 16

        perm = torch.argsort(flat_e, stable=False)                             # [M]
        eid_s = flat_e[perm]
        raw_starts = counts.cumsum(0) - counts
        pad_starts = offs_pad.to(torch.int64) - pad_counts
        dst = torch.arange(M, device=h.device, dtype=torch.int64) + (pad_starts - raw_starts)[eid_s]

        tok_src = perm // K
        x_pad = torch.zeros((max_M_pad, D), device=h.device, dtype=torch.bfloat16)
        x_pad.index_copy_(0, dst, h.index_select(0, tok_src))

        w_gu = torch.cat([wg, wu], dim=1).contiguous()
        gu_pad = _ContiguousGrad.apply(F.grouped_mm(x_pad, w_gu.transpose(-1, -2), offs=offs_pad))
        valid_mask = (torch.arange(max_M_pad, device=h.device, dtype=torch.int32) < offs_pad[-1]).unsqueeze(1)
        gu_pad = torch.where(valid_mask, gu_pad, torch.zeros_like(gu_pad))
        gate_p, up_p = gu_pad.chunk(2, dim=-1)
        act_p = _MOE_ACT(gate_p, up_p, self.gate_cap, self.up_cap).contiguous()
        y_pad = _ContiguousGrad.apply(F.grouped_mm(act_p, wd.transpose(-1, -2), offs=offs_pad))

        y_sorted = y_pad.index_select(0, dst).float() * flat_w.index_select(0, perm).unsqueeze(-1)
        y_routed = torch.zeros((N, D), device=h.device, dtype=torch.float32)
        y_routed.index_add_(0, tok_src, y_sorted)
        return (y_shared.float() + y_routed).to(h.dtype)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.is_moe = bool(c.get("moe_enable", True)) and (c.get("moe_start", 3) <= layer_idx < c.get("moe_end", 9))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        if layer_idx > 0:
            self.attn_res_query = nn.Parameter(torch.zeros(D) if self.is_sliding else torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        if self.is_moe:
            n_p = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.moe = CoreMoE(
                D=D,
                I_s=int(c.get("moe_shared_inter", 1024)),
                I_e=int(c.get("moe_expert_inter", 1024)),
                E=int(c.get("moe_num_experts", 8)),
                top_k=int(c.get("moe_top_k", 2)),
                num_passes=n_p,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            )
        else:
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta, pass_idx: int = 0):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, attn_bounds = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if _HAS_TRITON and q.is_cuda and self.hd >= 16 and self.d_rel >= 16:
            if attn_bounds is not None:
                b_sf, b_sb, b_ff, b_fb = attn_bounds
                f_lo = b_sf[0] if self.is_sliding else b_ff[0]
                b_pair = b_sb if self.is_sliding else b_fb
                b_lo, b_hi = (b_pair[0], b_pair[1]) if b_pair is not None else (None, None)
            else:
                f_lo, b_lo, b_hi = None, None, None
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                f_lo, b_lo, b_hi,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                           self.post_attn_sconv, same1, same2, same3)
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])

        if self.is_moe:
            mh = rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(torch.bfloat16)
            m_raw = self.moe(mh, pass_idx=pass_idx)
            m_f32 = _MOE_POST(m_raw, self.post_mlp_sconv, same1, same2, same3)
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2CoreMoE(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed.weight._is_embed = True
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.surface_rows = None       # training-only compile-away input surface channels
        self.head_surface_rows = None  # training-only compile-away output SurfHead channels

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.is_moe:
                moe = blk.moe
                I_active = float(moe.I_s + moe.top_k * moe.I_e)
                # Variance-matched down_proj Frobenius sphere radius: matches Dense I = I_active exactly
                moe.shared_down.weight.copy_(tn(moe.shared_down.weight.shape) / math.sqrt(I_active))
                moe.w_gate.copy_(tn(moe.w_gate.shape) / math.sqrt(D))
                moe.w_up.copy_(tn(moe.w_up.shape) / math.sqrt(D))
                moe.w_down.copy_(tn(moe.w_down.shape) / math.sqrt(I_active))
                moe.router_w.copy_(tn(moe.router_w.shape) * (0.5 / math.sqrt(D)))
                moe.load_bias.zero_()
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

    def moe_blocks(self):
        return [blk.moe for blk in self.layers if blk.is_moe]

    @torch.no_grad()
    def collect_moe_counts(self) -> torch.Tensor | None:
        """Harvest exact per-layer, per-pass expert token counts from the most recent forward pass."""
        moes = self.moe_blocks()
        if not moes:
            return None
        P = max(m.num_passes for m in moes)
        E = moes[0].E
        out = torch.zeros((len(moes), P, E), device=self.embed.weight.device, dtype=torch.float32)
        for i, m in enumerate(moes):
            for p in range(m.num_passes):
                c = m._last_counts[p]
                if c is not None:
                    out[i, p] = c.float()
                    m._last_counts[p] = None
        return out

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        inactive_moe = 0
        for blk in self.layers:
            if blk.is_moe:
                m = blk.moe
                inactive_moe += (m.E - m.top_k) * (3 * m.D * m.I_e)
        active_non_emb = non_emb - inactive_moe
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=active_non_emb,
            active_total_params=active_non_emb + emb + head,
            logical_non_embed_activations=logical_non_emb,
            logical_total_params=logical_non_emb + emb + head,
        )

    @torch.no_grad()
    def prepare_bf16_eval(self):
        """Group-D one-shot BF16 weight cast at eval load (sr-56/inkling-score-cast): bitwise-exact, ~45% less VRAM."""
        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj", "sink_proj", "rel_linear"):
                mod = getattr(blk, name, None)
                if mod is not None and mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.is_moe:
                m = blk.moe
                for name in ("shared_gate", "shared_up", "shared_down"):
                    mod = getattr(m, name)
                    if mod.weight.dtype != torch.bfloat16:
                        mod.weight.data = mod.weight.data.to(torch.bfloat16)
                for p in (m.w_gate, m.w_up, m.w_down):
                    if p.dtype != torch.bfloat16:
                        p.data = p.data.to(torch.bfloat16)
            else:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    mod = getattr(blk, name)
                    if mod.weight.dtype != torch.bfloat16:
                        mod.weight.data = mod.weight.data.to(torch.bfloat16)
        if self.lm_head.weight.dtype != torch.bfloat16:
            self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16)
        return self

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        emb_drop_p: float = 0.0,
        head_drop_p: float = 0.0,
    ):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        N = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_bounds = None
        if _HAS_TRITON and ids.is_cuda and N > 0:
            win = self.c["sliding_window_size"]
            f_bm, f_bn = _InklingTritonAttn.FWD_TILE[:2]
            b_sf = _attn_block_bounds(doc_start, doc_end, N, True, win, f_bm, f_bn)
            b_ff = _attn_block_bounds(doc_start, doc_end, N, False, win, f_bm, f_bn)
            if torch.is_grad_enabled():
                b_bm, b_bn = _InklingTritonAttn.BWD_TILE[:2]
                b_sb = _attn_block_bounds(doc_start, doc_end, N, True, win, b_bm, b_bn)
                b_fb = _attn_block_bounds(doc_start, doc_end, N, False, win, b_bm, b_bn)
            else:
                b_sb = b_fb = None
            attn_bounds = (b_sf, b_sb, b_ff, b_fb)
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, attn_bounds)

        if self.surface_rows is not None:
            import lexical as LEX
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        hidden_states = rms_norm(emb_raw, self.embed_norm, eps).to(torch.bfloat16)
        if self.training and emb_drop_p > 0.0:
            hidden_states = F.dropout(hidden_states, p=float(emb_drop_p), training=True)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        # Prelude layers (1 pass)
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        # Pass 0 over looped core (deterministic blocks -> preserve_rng_state=False, sr-56/inkling-checkpoint-rng)
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, 0,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes over looped core with cross-pass messages
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, p_idx,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Coda layers (1 pass)
        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_h = rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)
        if self.training and head_drop_p > 0.0:
            out_h = F.dropout(out_h, p=float(head_drop_p), training=True)
        return out_h


# ---------------------------------------------- Orthogonal Family B: DeepQwen3KVsconvVE (FA3 + KVsconv + VE + Softcap)
_FA3_CAPS: dict[tuple[int, int, int], tuple] = {}


def _probe_fa3(H: int, KV: int, hd: int):
    key = (int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    try:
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
        has_win = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False), torch.enable_grad():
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
            if glob_ok and has_win:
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


def _rope_tables(max_t: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(max_t, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _cpu_varlen_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    window_size: int = -1,
) -> torch.Tensor:
    """Exact document-isolated causal/sliding-window varlen attention fallback (CPU & non-FA3 fallback)."""
    N, H, hd = q.shape
    KV = k.shape[1]
    scale = hd ** -0.5
    cu_cpu = cu_seqlens.detach().cpu().tolist()
    outs = []
    for i in range(len(cu_cpu) - 1):
        a, b = int(cu_cpu[i]), int(cu_cpu[i + 1])
        L = b - a
        if L <= 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()      # [1, H, L, hd]
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()      # [1, KV, L, hd]
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()      # [1, KV, L, hd]
        if H != KV:
            rep = H // KV
            ki = ki.repeat_interleave(rep, dim=1)
            vi = vi.repeat_interleave(rep, dim=1)
        if window_size > 0 and window_size < L:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < window_size)
            oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, scale=scale)
        else:
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale)
        outs.append(oi.squeeze(0).transpose(0, 1).to(q.dtype))
    if not outs:
        return q.new_zeros((N, H, hd))
    return torch.cat(outs, dim=0)


def _fa3_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window_size: int = -1,
) -> torch.Tensor:
    """Native Hopper FlashAttention-3 varlen attention with automatic sliding-window probe & exact fallback."""
    if q.is_cuda:
        N, H, hd = q.shape
        KV = k.shape[1]
        mod, glob_ok, win_ok = _probe_fa3(H, KV, hd)
        if glob_ok and mod is not None:
            kw = dict(softmax_scale=hd ** -0.5, causal=True)
            if window_size > 0 and win_ok:
                kw["window_size"] = (int(window_size) - 1, 0)
            o = mod.flash_attn_varlen_func(
                q.contiguous(), k.contiguous(), v.contiguous(),
                cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                **kw,
            )
            return o[0] if isinstance(o, tuple) else o
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, window_size=window_size)


class Qwen3KVsconvVEBlock(nn.Module):
    """Unlooped Qwen3 layer with 4-tap K/V ShortConv, QK-RMSNorm, RoPE, Fused BlockAttnRes, & Optional Untied VE."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        sconv_k = int(c.get("sconv_kernel_size", 4))
        self.layer_idx = int(layer_idx)
        self.H, self.KV, self.hd = int(H), int(KV), int(hd)
        self.eps = float(c.get("eps", 1e-6))
        glob_every = int(c.get("global_every", 4))
        self.is_global = ((layer_idx + 1) % glob_every == 0)
        self.window = -1 if self.is_global else int(c.get("sliding_window_size", 2048))
        blk_sz = int(c.get("n_layers_per_attn_res_block", 4))
        self.is_block_boundary = (layer_idx % blk_sz == 0)

        self.attn_res_query = None if self.is_block_boundary else nn.Parameter(torch.zeros(D))
        self.mlp_res_query = nn.Parameter(torch.zeros(D))
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.k_sconv = nn.Parameter(torch.zeros(sconv_k, 1, KV * hd))
        self.v_sconv = nn.Parameter(torch.zeros(sconv_k, 1, KV * hd))

        ve_layers = set(c.get("ve_layers", ()))
        self.has_ve = (layer_idx in ve_layers)
        self.ve_gate_dim = int(c.get("ve_gate_dim", 32))
        if self.has_ve:
            self.ve_embed = nn.Embedding(int(c["vocab"]), KV * hd)
            self.ve_embed.weight._adam_only = True
            self.ve_embed.weight._is_embed = True
            self.ve_gate = nn.Linear(self.ve_gate_dim, KV, bias=False)
            self.ve_gate.weight._adam_only = True
        else:
            self.ve_embed = None
            self.ve_gate = None

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
    ):
        eps = self.eps
        nbr = None
        if self.is_block_boundary:
            nbr = unweighted_rms_norm_f32(hidden_states, eps).to(hidden_states.dtype)
            cur_blocks = [*normed_blocks, nbr]
            h_attn_in = hidden_states
        else:
            cur_blocks = normed_blocks
            h_attn_in = (
                _BLOCK_AR(cur_blocks, hidden_states, self.attn_res_query, eps)
                if self.attn_res_query is not None
                else hidden_states
            )

        xn, q, k, v = _QWEN_PRE(
            h_attn_in, self.input_layernorm,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, self.k_sconv, self.v_sconv,
            cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, eps,
        )

        if self.has_ve:
            ve = F.embedding(ids, self.ve_embed.weight).to(v.dtype).view(-1, self.KV, self.hd)
            g = (2.0 * torch.sigmoid(
                F.linear(xn[:, :self.ve_gate_dim], self.ve_gate.weight.to(xn.dtype)).float()
            )).to(v.dtype).unsqueeze(-1)
            v = v + g * ve

        attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen, window_size=self.window)
        hidden_states = _QWEN_OUT(hidden_states, attn_out, self.o_proj.weight)

        h_mlp_in = _BLOCK_AR(cur_blocks, hidden_states, self.mlp_res_query, eps)
        hidden_states = _QWEN_MLP(
            hidden_states, h_mlp_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, eps,
        )
        return hidden_states, nbr


class DeepQwen3KVsconvVE(nn.Module):
    """Orthogonal Family B: Unlooped Deep Qwen3 + 4-tap K/V ShortConv + Untied VE + Softcap + Fused BlockAttnRes."""

    def __init__(self, c=CONFIG_DEEP24_QWEN_VE):
        super().__init__()
        self.c = dict(c)
        D = int(self.c["hidden"])
        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        self.embed.weight._is_embed = True
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Qwen3KVsconvVEBlock(self.c, i) for i in range(int(self.c["layers"]))])
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False)
        self.surface_rows = None
        self.head_surface_rows = None
        self._rope_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        ve_std = float(self.c.get("ve_init_std", 0.02))
        out_scale = float(self.c.get("out_init_scale", 0.5))

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()

        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                m = getattr(blk, name)
                m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            for name in ("o_proj", "down_proj"):
                m = getattr(blk, name)
                m.weight.copy_(tn(m.weight.shape) * (out_scale / math.sqrt(m.weight.shape[1])))
            blk.input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
            blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            if blk.has_ve:
                blk.ve_embed.weight.copy_(tn(blk.ve_embed.weight.shape) * ve_std)
                blk.ve_gate.weight.zero_()

    def moe_blocks(self):
        return []

    @torch.no_grad()
    def collect_moe_counts(self):
        return None

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        ve_p = sum(blk.ve_embed.weight.numel() for blk in self.layers if blk.has_ve)
        non_emb = total - emb - head - ve_p
        return dict(
            total_params=total,
            embed_params=emb,
            ve_params=ve_p,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            active_total_params=total,
            logical_non_embed_activations=non_emb,
            logical_total_params=total,
        )

    @torch.no_grad()
    def prepare_bf16_eval(self):
        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                mod = getattr(blk, name)
                if mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.has_ve and blk.ve_embed.weight.dtype != torch.bfloat16:
                blk.ve_embed.weight.data = blk.ve_embed.weight.data.to(torch.bfloat16)
        if self.lm_head.weight.dtype != torch.bfloat16:
            self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16)
        return self

    def _get_rope(self, need_t: int, device: torch.device):
        max_t = max(int(self.c.get("seq_len", 32768)), int(need_t))
        key = (device, max_t)
        cached = self._rope_cache.get(key)
        if cached is None:
            cached = _rope_tables(max_t, int(self.c["head_dim"]), float(self.c.get("rope_theta", 1000000.0)), device)
            self._rope_cache[key] = cached
        return cached

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        emb_drop_p: float = 0.0,
        head_drop_p: float = 0.0,
    ):
        eps = float(self.c.get("eps", 1e-6))
        N = ids.numel()
        if max_seqlen <= 0 and N > 0:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        doc_start, _, _, same1, same2, same3 = build_doc_meta(cu_seqlens, N, 8192, 0.0)
        pos_in_doc = (torch.arange(N, dtype=torch.int32, device=ids.device) - doc_start).long()
        cos_tbl, sin_tbl = self._get_rope(max(max_seqlen, 1), ids.device)
        cos = cos_tbl.index_select(0, pos_in_doc)
        sin = sin_tbl.index_select(0, pos_in_doc)

        if self.surface_rows is not None:
            import lexical as LEX
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        hidden_states = rms_norm(emb_raw, self.embed_norm, eps).to(torch.bfloat16)
        if self.training and emb_drop_p > 0.0:
            hidden_states = F.dropout(hidden_states, p=float(emb_drop_p), training=True)

        normed_blocks: list[torch.Tensor] = []
        ckpt_every = int(self.c.get("checkpoint_every", 0))
        use_ckpt = torch.is_grad_enabled() and ckpt_every > 0

        for li, blk in enumerate(self.layers):
            if use_ckpt and (li % ckpt_every == 0):
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, ids, cos, sin, cu_seqlens, max_seqlen,
                    same1, same2, same3,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(
                    hidden_states, normed_blocks, ids, cos, sin, cu_seqlens, max_seqlen,
                    same1, same2, same3,
                )
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_h = rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)
        if self.training and head_drop_p > 0.0:
            out_h = F.dropout(out_h, p=float(head_drop_p), training=True)
        return out_h


def build_model(cfg: dict) -> nn.Module:
    arch = cfg.get("arch", "inkling2_coremoe")
    if arch == "qwen3_kvsconv_ve":
        return DeepQwen3KVsconvVE(cfg)
    return Inkling2CoreMoE(cfg)


@torch.no_grad()
def _score_head(
    h: torch.Tensor,
    weight: torch.Tensor,
    softcap_mode: str = "none",
    chunk: int = 4096,
) -> torch.Tensor:
    """Chunked stateless scoring head supporting exact FP32 logit softcap (zero BF16 quantization loss)."""
    W = weight.to(torch.bfloat16)
    if softcap_mode == "none" or not softcap_mode:
        if h.shape[0] <= chunk:
            return h.to(torch.bfloat16) @ W.t()
        out = h.new_empty((h.shape[0], W.shape[0]), dtype=torch.bfloat16)
        for i in range(0, h.shape[0], chunk):
            out[i:i + chunk] = h[i:i + chunk].to(torch.bfloat16) @ W.t()
        return out
    out = torch.empty((h.shape[0], W.shape[0]), device=h.device, dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        lg = (h[i:i + chunk].to(torch.bfloat16) @ W.t()).float()
        out[i:i + chunk] = apply_logit_softcap(lg, softcap_mode)
    return out


class _M:
    """Spec 8.2 strictly stateless pure-trunk causal LM model wrapper."""

    def __init__(self, model: nn.Module, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.softcap_mode = str(model.c.get("logit_softcap", "none"))
        self.context = int(context)
        self.num_passes = num_passes
        self.test_time_adaptation = False
        self._is_custom = isinstance(tok, CopyTikTok)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"sequence length {T} exceeds context {self.context}"
        cu, mx = doc_boundaries(ids, self.eos_id)
        h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        out = _score_head(h, self.model.lm_head.weight, softcap_mode=self.softcap_mode, chunk=4096)
        return out.view(B, T, -1)


@torch.no_grad()
def _score_ensemble_logprobs(
    h_list: list[torch.Tensor],
    w_list: list[torch.Tensor],
    weights: list[float],
    temps: list[float],
    softcap_modes: list[str] | None = None,
    chunk: int = 4096,
) -> torch.Tensor:
    """Chunked exact probability-space log-mixture: log(sum_k w_k * softmax(softcap_k(logits_k) / tau_k)).

    Returns FP32 normalized log-probabilities [N, V] (exact under judge cross_entropy, ~512 MiB scratch).
    Strictly causal and strictly stateless.
    """
    N = h_list[0].shape[0]
    V = w_list[0].shape[0]
    out = torch.empty((N, V), device=h_list[0].device, dtype=torch.float32)
    w_sum = sum(max(float(wi), 1e-12) for wi in weights)
    log_w = [math.log(max(float(wi), 1e-12) / w_sum) for wi in weights]
    inv_t = [1.0 / max(float(ti), 1e-4) for ti in temps]
    w_bf16 = [w.to(torch.bfloat16) for w in w_list]
    sc_modes = softcap_modes if softcap_modes is not None else ["none"] * len(h_list)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        acc = None
        for h, wb, lw, it, scm in zip(h_list, w_bf16, log_w, inv_t, sc_modes):
            lg = F.linear(h[i:j].to(torch.bfloat16), wb).float()
            if scm and scm != "none":
                lg = apply_logit_softcap(lg, scm)
            if abs(it - 1.0) > 1e-6:
                lg.mul_(it)
            lp = F.log_softmax(lg, dim=-1).add_(lw)
            acc = lp if acc is None else torch.logaddexp(acc, lp)
        out[i:j] = acc
    return out


class _MEns:
    """Spec 8.2 strictly stateless K-member pure-trunk causal LM probability-mixture ensemble."""

    def __init__(
        self,
        models: list[nn.Module],
        weights: list[float],
        temps: list[float],
        tok,
        device: torch.device,
        context: int,
        num_passes: int | None = None,
    ):
        self.models = models
        self.weights = [float(w) for w in weights]
        self.temps = [float(t) for t in temps]
        self.softcap_modes = [str(m.c.get("logit_softcap", "none")) for m in models]
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.eos_id = int(models[0].c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self.test_time_adaptation = False
        self._is_custom = isinstance(tok, CopyTikTok)

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"sequence length {T} exceeds context {self.context}"
        cu, mx = doc_boundaries(ids, self.eos_id)
        flat = ids.flatten()
        h_list = [m.hidden(flat, cu, mx, num_passes=self.num_passes) for m in self.models]
        w_list = [m.lm_head.weight for m in self.models]
        out = _score_ensemble_logprobs(
            h_list, w_list, self.weights, self.temps, softcap_modes=self.softcap_modes, chunk=4096
        )
        return out.view(B, T, -1)


def load(out_dir: str, device, num_passes: int | None = None):
    ctok_path = os.path.join(out_dir, "copy_tokenizer.json")
    if os.path.isfile(ctok_path):
        tok = CopyTikTok.load(ctok_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))

    ens_path = os.path.join(out_dir, "ensemble.json")
    if os.path.isfile(ens_path):
        emeta = json.load(open(ens_path))
        models = []
        weights = []
        temps = []
        for mem in emeta["members"]:
            m = build_model(mem["model_config"]).to(device)
            sd = torch.load(os.path.join(out_dir, mem["weights_file"]), map_location=device, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            if torch.device(device).type == "cuda":
                m.prepare_bf16_eval()
            models.append(m)
            weights.append(float(mem["weight"]))
            temps.append(float(mem["temp"]))
        if len(models) == 1 and abs(temps[0] - 1.0) < 1e-6:
            return _M(models[0], tok, torch.device(device), emeta["seq_len"], num_passes=num_passes)
        return _MEns(models, weights, temps, tok, torch.device(device), emeta["seq_len"], num_passes=num_passes)

    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = build_model(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    if torch.device(device).type == "cuda":
        model.prepare_bf16_eval()
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"], num_passes=num_passes)
