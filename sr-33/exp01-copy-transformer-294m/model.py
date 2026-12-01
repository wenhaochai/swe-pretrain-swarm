"""Exp01 Open-Track Hybrid Copy-Transformer (`CopyTransformer-294M`) + `IsoHomoCopyTikTok`
+ Gen-10 Hopper SM90 Parallel-Scan `Holo-PPM*` + `AtomBridge` + `LexMix-V` + `LexSym Init`
+ `U-Net Skips` + `Gated Attention Output` + Dedicated `SwiGLU MLP` + Native 32K Context.

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize`, `detokenize`, `token_offsets`, `bos_id`, `context`, `logits`.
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

import triton_kernels as TK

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
    "<root>/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=2560,
    layers=16,
    heads=16,
    kv_heads=16,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    unet_skips=True,
    use_holo=True,
    use_lexmix_v=True,
    use_recency=True,
    use_lexsym_init=True,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, -1),
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}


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
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism."""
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
    """Constructs escape-conjugate & canonicalization tables over `CopyTikTok`."""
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


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int = 16, KV: int = 16, hd: int = 64):
    key = (H, KV, hd)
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
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int, window: int):
        wl = int(window) if window > 0 else None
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
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _sdpa_varlen_fallback(q, k, v, cu_seqlens, window: int):
    outs = []
    enable_gqa = q.shape[1] != k.shape[1]
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if window < 0 or window >= L:
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        else:
            idx = torch.arange(L, device=q.device)
            mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) <= window)
            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], q.shape[2]))


def varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(window, 0),
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, window)
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens, window)


def rms_norm(x, w, eps: float):
    return TK.fused_rms_norm(x, w, eps)


def _rms_norm_pt(x, w, eps: float):
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()


def apply_partial_rope_f32(xf, cos, sin, r_dim: int):
    if r_dim <= 0:
        return xf
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], -1)
    xr_out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr_out, xs], -1)


def _apply_holo_ref(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
):
    """Exact eager/CPU reference for Spectral Negacyclic Holo-PPM* + AtomBridge + 1-hop KeyShift."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    sqr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    sqi = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    skr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    ski = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)

    yq_list = []
    yk_list = []
    for t in range(N):
        if bool(dk[t].item()):
            nsqr = xqr[t] + (ar * sqr - ai * sqi)
            nsqi = xqi[t] + (ai * sqr + ar * sqi)
            nskr = xkr[t] + (ar * skr - ai * ski)
            nski = xki[t] + (ai * skr + ar * ski)
            sqr, sqi, skr, ski = nsqr, nsqi, nskr, nski
        else:
            sqr, sqi = xqr[t], xqi[t]
            skr, ski = xkr[t], xki[t]
        rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        yq_list.append(torch.cat([sqr * rsq, sqi * rsq], dim=-1))
        yk_list.append(torch.cat([skr * rsk, ski * rsk], dim=-1))

    yq = torch.stack(yq_list, dim=0)
    yk = torch.stack(yk_list, dim=0)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc

    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def copy_post_mlp(
    x: torch.Tensor,
    av: torch.Tensor,
    g_attn: torch.Tensor,
    W_o: torch.Tensor,
    ln_pa: torch.Tensor,
    ln_pre_mlp: torch.Tensor,
    W_gu: torch.Tensor,
    W_down: torch.Tensor,
    ln_pm: torch.Tensor,
    I: int,
    eps: float,
):
    """Fused Attention Output Gate + O-Proj + Hybrid Post-Attn Norm + SwiGLU MLP + Hybrid Post-MLP Norm."""
    N = x.shape[0]
    av_gated = (av.reshape(N, -1).float() * torch.sigmoid(g_attn.float())).to(x.dtype)
    a = F.linear(av_gated, W_o)
    x = x + _rms_norm_pt(a, ln_pa, eps)
    h = _rms_norm_pt(x, ln_pre_mlp, eps)
    gu = F.linear(h, W_gu)
    g = gu[:, :I]
    u = gu[:, I:]
    m_act = (F.silu(g.float()) * u.float()).to(x.dtype)
    m = F.linear(m_act, W_down)
    return x + _rms_norm_pt(m, ln_pm, eps)


_COPY_POST_MLP = copy_post_mlp


def compile_blocks(**kw):
    global _COPY_POST_MLP
    _COPY_POST_MLP = torch.compile(copy_post_mlp, **kw)


def resolve_window_schedule(c) -> list:
    L = int(c["layers"])
    sched = c.get("window_schedule")
    if sched:
        if isinstance(sched, str):
            sched = [int(tok.strip()) for tok in sched.split(",") if tok.strip()]
        else:
            sched = [int(v) for v in sched]
        out = [sched[i % len(sched)] for i in range(L)]
        if out and all(w > 0 for w in out):
            out[-1] = -1
        return out
    return [1024, 2048, 4096, -1][:L]


class CopyTransformerLayer(nn.Module):
    def __init__(self, c, layer_idx: int, window: int):
        super().__init__()
        D = int(c["hidden"])
        I = int(c["inter"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        r_dim = int(c.get("rope_dim", 32))
        veg_dim = int(c.get("ve_gate_dim", 32))

        self.layer_idx = layer_idx
        self.D, self.I = D, I
        self.H, self.KV, self.hd = H, KV, hd
        self.EU = H * hd          # g_attn width (g_u = 1)
        self.EQ = H * hd
        self.EKV = KV * hd
        self.r_dim = r_dim
        self.veg_dim = veg_dim
        self.eps = float(c["eps"])
        self.window = int(window)
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= int(c["layers"]) // 2)
        self.use_holo = bool(c.get("use_holo", True)) and (r_dim == 32) and (H == KV) and (H >= 4)
        self.use_lexmix_v = bool(c.get("use_lexmix_v", True))
        self.use_recency = bool(c.get("use_recency", True)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", True))
        self.holo_gammas = tuple(float(x) for x in c.get("holo_gammas", (0.35, 0.65, 0.82)))
        self.atom_init = float(c.get("atom_init", 0.25))

        # Attention projections (g_attn plays the exact role of w_u with g_u=1 in _GGPreFn)
        self.w_g = nn.Linear(D, self.EU, bias=False)
        self.w_v = nn.Linear(D, self.EKV, bias=False)
        self.w_q = nn.Linear(D, self.EQ, bias=False)
        self.w_k = nn.Linear(D, self.EKV, bias=False)
        self.w_o = nn.Linear(self.EQ, D, bias=False)
        self.w_ve = nn.Linear(D, self.EKV, bias=False)

        # Dedicated SwiGLU MLP projections
        self.w_gate = nn.Linear(D, I, bias=False)
        self.w_up = nn.Linear(D, I, bias=False)
        self.w_down = nn.Linear(I, D, bias=False)

        # Copy / induction / residual parameters
        self.ve_gate = nn.Parameter(torch.zeros(KV, veg_dim))
        self.q_norm = nn.Parameter(torch.ones(self.EQ))
        self.k_norm = nn.Parameter(torch.ones(self.EKV))
        self.resid_scale = nn.Parameter(torch.tensor(1.1))
        self.x0_scale = nn.Parameter(torch.tensor(0.1))
        self.skip_scale = nn.Parameter(torch.tensor(1.0)) if self.use_skip else None

        if self.use_recency:
            self.rec_lin = nn.Parameter(torch.zeros(H))
            self.rec_log = nn.Parameter(torch.zeros(H))
        else:
            self.rec_lin = None
            self.rec_log = None

        if self.use_holo:
            self.holo_logit = nn.Parameter(self._make_holo_logit_init())
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(self._make_atom_init())
            self.atom_k = nn.Parameter(self._make_atom_init())
        else:
            self.holo_logit = None
            self.holo_scale_q = None
            self.holo_scale_k = None
            self.atom_q = None
            self.atom_k = None

        # Hybrid Pre/Post RMSNorms
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.pre_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))

    def _make_holo_logit_init(self) -> torch.Tensor:
        out = torch.zeros(self.H, dtype=torch.float32)
        q_sz = max(1, self.H // 4)
        gammas = self.holo_gammas if len(self.holo_gammas) == 3 else (0.35, 0.65, 0.82)
        for q_idx in range(1, 4):
            lo = q_idx * q_sz
            hi = self.H if q_idx == 3 else min(self.H, (q_idx + 1) * q_sz)
            g = min(0.895, max(0.05, float(gammas[q_idx - 1])))
            p = g / 0.90
            out[lo:hi] = math.log(p / (1.0 - p))
        return out

    def _make_atom_init(self) -> torch.Tensor:
        out = torch.zeros(self.H, dtype=torch.float32)
        q_sz = max(1, self.H // 4)
        if self.atom_init > 0.0:
            out[:q_sz] = 0.5 * self.atom_init
            out[q_sz:] = self.atom_init
        return out

    def forward_eager(self, x, x0, skip, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen: int):
        """Exact CPU / eager reference matching the SM90 Triton fast path."""
        N = x.shape[0]
        dt = x.dtype
        xi = self.resid_scale.float() * x.float() + self.x0_scale.float() * x0.float()
        if skip is not None and self.skip_scale is not None:
            xi = xi + self.skip_scale.float() * skip.float()
        h = _rms_norm_pt(xi.to(dt), self.input_layernorm, self.eps)

        g_attn = F.linear(h, self.w_g.weight.to(dt))
        v_raw = F.linear(h, self.w_v.weight.to(dt)).view(N, self.KV, self.hd)
        q_raw = F.linear(h, self.w_q.weight.to(dt))
        k_raw = F.linear(h, self.w_k.weight.to(dt))
        ve = F.linear(x0, self.w_ve.weight.to(dt)).view(N, self.KV, self.hd)

        q = F.rms_norm(q_raw.view(N, self.H, self.hd).float(), (self.hd,), eps=self.eps) * self.q_norm.float().view(1, self.H, self.hd)
        k = F.rms_norm(k_raw.view(N, self.KV, self.hd).float(), (self.hd,), eps=self.eps) * self.k_norm.float().view(1, self.KV, self.hd)

        if self.r_dim > 0:
            q = apply_partial_rope_f32(q, cos, sin, self.r_dim)
            k = apply_partial_rope_f32(k, cos, sin, self.r_dim)
            if self.use_recency and lp_flat is not None:
                lp = lp_flat.view(N, 1).float()
                q = q.clone()
                k = k.clone()
                q[:, :, 15] = q[:, :, 15] + self.rec_lin.float().view(1, self.H)
                k[:, :, 15] = k[:, :, 15] + lp
                q[:, :, 31] = q[:, :, 31] + self.rec_log.float().view(1, self.H)
                k[:, :, 31] = k[:, :, 31] + torch.log1p(lp)

        if self.use_holo:
            q, k = _apply_holo_ref(
                q, k, ve.float(), dk_flat,
                self.holo_logit, self.holo_scale_q, self.holo_scale_k,
                self.atom_q, self.atom_k,
            )

        gv = F.linear(h[:, :self.veg_dim].float(), self.ve_gate)
        gate_v = 2.0 * torch.sigmoid(gv).view(N, self.KV, 1)
        if self.use_lexmix_v:
            v = ((2.0 - gate_v) * v_raw.float() + gate_v * ve.float()).to(dt)
        else:
            v = (v_raw.float() + gate_v * ve.float()).to(dt)

        av = varlen_attn(q.to(dt), k.to(dt), v, cu_seqlens, max_seqlen, self.window)
        W_gu = torch.cat([self.w_gate.weight, self.w_up.weight], dim=0).to(dt)
        return copy_post_mlp(
            x, av, g_attn,
            self.w_o.weight.to(dt), self.post_attn_layernorm,
            self.pre_mlp_layernorm, W_gu, self.w_down.weight.to(dt), self.post_mlp_layernorm,
            self.I, self.eps,
        )


class CopyTransformer(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        self.windows = resolve_window_schedule(self.c)
        self.c["resolved_windows"] = list(self.windows)
        V, D = int(self.c["vocab"]), int(self.c["hidden"])
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList(
            [CopyTransformerLayer(self.c, i, self.windows[i]) for i in range(int(self.c["layers"]))]
        )
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._packed_ws = None
        self._ws_dirty = True

    def invalidate_packed_cache(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        w_ve_all = torch.cat([blk.w_ve.weight.to(torch.bfloat16) for blk in self.layers], dim=0).contiguous()
        w_uvqk = [
            torch.cat(
                [
                    blk.w_g.weight.to(torch.bfloat16),
                    blk.w_v.weight.to(torch.bfloat16),
                    blk.w_q.weight.to(torch.bfloat16),
                    blk.w_k.weight.to(torch.bfloat16),
                ],
                dim=0,
            ).contiguous()
            for blk in self.layers
        ]
        w_o = [blk.w_o.weight.to(torch.bfloat16).contiguous() for blk in self.layers]
        w_gu = [
            torch.cat(
                [blk.w_gate.weight.to(torch.bfloat16), blk.w_up.weight.to(torch.bfloat16)],
                dim=0,
            ).contiguous()
            for blk in self.layers
        ]
        w_down = [blk.w_down.weight.to(torch.bfloat16).contiguous() for blk in self.layers]
        self._packed_ws = {
            "w_ve_all": w_ve_all,
            "w_uvqk": w_uvqk,
            "w_o": w_o,
            "w_gu": w_gu,
            "w_down": w_down,
        }
        self._ws_dirty = False
        return self._packed_ws

    @torch.no_grad()
    def init_weights(self, seed: int):
        D = int(self.c["hidden"])
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        for blk in self.layers:
            for lin in (blk.w_g, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve, blk.w_gate, blk.w_up, blk.w_down):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.resid_scale.fill_(1.1)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            if blk.rec_lin is not None:
                blk.rec_lin.zero_()
                blk.rec_log.zero_()
            if blk.holo_logit is not None:
                blk.holo_logit.copy_(blk._make_holo_logit_init().to(blk.holo_logit.device))
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                blk.atom_q.copy_(blk._make_atom_init().to(blk.atom_q.device))
                blk.atom_k.copy_(blk._make_atom_init().to(blk.atom_k.device))
            if blk.use_lexsym_init and blk.use_holo:
                q_sz = blk.H // 4
                wq_v = blk.w_q.weight.view(blk.H, blk.hd, -1)
                wk_v = blk.w_k.weight.view(blk.KV, blk.hd, -1)
                wk_v[q_sz:, blk.r_dim:, :].copy_(wq_v[q_sz:, blk.r_dim:, :])
            blk.input_layernorm.fill_(1.0)
            blk.post_attn_layernorm.fill_(1.0)
            blk.pre_mlp_layernorm.fill_(1.0)
            blk.post_mlp_layernorm.fill_(1.0)
        self._ws_dirty = True

    def _resolve_aux_masks(self, ids_flat, doc_keep, log_pos):
        dk_flat = doc_keep.reshape(-1)
        if log_pos is None:
            N = ids_flat.shape[0]
            if N == 0:
                log_pos = torch.zeros(0, dtype=torch.float32, device=ids_flat.device)
            else:
                s_flat = (~dk_flat).clone()
                s_flat[0] = True
                pos_starts = torch.nonzero(s_flat).reshape(-1)
                seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
                pos_ids = torch.arange(N, dtype=torch.long, device=ids_flat.device) - pos_starts[seg_id]
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        else:
            log_pos = log_pos.reshape(-1)
        return dk_flat, log_pos

    def hidden(
        self,
        ids_flat,
        cos,
        sin,
        doc_keep,
        cu_seqlens,
        max_seqlen: int,
        log_pos=None,
        bf16_layer_views=None,
        w_ve_all_leaf=None,
    ):
        use_bf16 = ids_flat.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed(ids_flat).to(dt)
        dk_flat, lp_flat = self._resolve_aux_masks(ids_flat, doc_keep, log_pos)

        L = len(self.layers)
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
        )
        if use_triton_fast:
            direct_leaf = (bf16_layer_views is not None) and (w_ve_all_leaf is not None)
            if direct_leaf:
                w_ve_all = w_ve_all_leaf
                w_ve_params = ()
            else:
                if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                    ws = self._refresh_packed_bf16()
                else:
                    ws = self._packed_ws
                w_ve_all = ws["w_ve_all"]
                w_ve_params = tuple(blk.w_ve.weight for blk in self.layers)

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            n_enc = L // 2
            skips = []
            x = raw

            for i, blk in enumerate(self.layers):
                sk = skips.pop() if (blk.use_skip and skips) else None
                h = TK.fused_gg_res_mix_norm(
                    x, x0, sk,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )
                if direct_leaf:
                    W_uvqk_l, W_o_l, W_gu_l, W_down_l = bf16_layer_views[i]
                else:
                    W_uvqk_l = ws["w_uvqk"][i]
                    W_o_l = ws["w_o"][i]
                    W_gu_l = ws["w_gu"][i]
                    W_down_l = ws["w_down"][i]

                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    None if direct_leaf else blk.w_g.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    None, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, None,
                    holo_cs, cos, sin, dk_flat, lp_flat, None,
                    blk.layer_idx, blk.H, blk.KV, 1, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                )
                av = varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                g_attn = proj[:, :blk.EU]
                x = _COPY_POST_MLP(
                    x, av, g_attn,
                    W_o_l, blk.post_attn_layernorm,
                    blk.pre_mlp_layernorm, W_gu_l, W_down_l, blk.post_mlp_layernorm,
                    blk.I, blk.eps,
                )
                if i < n_enc:
                    skips.append(x)
            return TK.fused_rms_norm(x, self.norm, self.c["eps"])

        x0 = _rms_norm_pt(raw, self.emb_norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            x = blk.forward_eager(x, x0, sk, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        return _rms_norm_pt(x, self.norm, self.c["eps"])


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T]).
    Strictly causal: every element at index t depends only on ids_2d[:, :t].
    """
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
        starts[:, 1:] = ids_2d[:, :-1] == eos_id
    s_flat = starts.reshape(-1)
    pos = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max().item())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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


class _M:
    """Spec 8.2 model object."""

    def __init__(self, model: CopyTransformer, tok, device, context: int):
        self.model = model
        self.tok = tok
        self.device = device
        self._is_copy_tok = isinstance(tok, CopyTikTok)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        r_dim = int(model.c.get("rope_dim", 32))
        self._rope = rope_tables(self.context, r_dim, float(model.c["rope_theta"]), device)

    def tokenize(self, text: str):
        if self._is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_copy_tok:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context, f"Input length {T} exceeds context {self.context}"
        cu, mx, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        if self._rope[0].shape[1] > 0:
            cos = self._rope[0][pos_ids]
            sin = self._rope[1][pos_ids]
        else:
            cos = sin = self._rope[0][:B * T]
        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        h = self.model.hidden(ids.reshape(-1), cos, sin, doc_keep, cu, mx, log_pos=lp)
        dt = h.dtype
        W = self.model.lm_head.weight.to(dt)
        V = W.shape[0]
        N = B * T
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        for i in range(0, N, 4096):
            out[i:i + 4096] = F.linear(h[i:i + 4096], W).float()
        return out.view(B, T, V)


def load(out_dir: str, device):
    cfg_path = os.path.join(out_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = cfg["model"]
    dev = torch.device(device)
    model = CopyTransformer(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.invalidate_packed_cache()

    copy_tok_path = os.path.join(out_dir, "copy_tokenizer.json")
    if os.path.isfile(copy_tok_path):
        tok = CopyTikTok.load(copy_tok_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(resolve_tokenizer_path(out_dir))
    return _M(model, tok, dev, int(mcfg["seq_len"]))
