"""CopyFormer: Scaled 32K-Native Copy-Enhanced Transformer (Hopper FA3 + SM90 Parallel-Scan Holo-PPM*
+ AtomBridge + LexMix-V + Headwise Gated Attention + ReLU^2 MLP + U-Net Skips + Optional FP8).

Combines:
  - Dedicated ReLU^2 MLP sublayers (`W_up: D->I`, `W_down: I->D`, 2 GEMMs/layer) for uncopied synthesis/reasoning,
  - Zero-spill Hopper SM90 O(log N) parallel-scan `Holo-PPM*` + `AtomBridge` + `LexMix-V` + `SSMax` + `Recency` + `PtrSink`,
  - Headwise Gated Attention (`2*sigmoid(W_agate(h)) * (av + diag_beta * v)`) + U-Net encoder-decoder residual skips,
  - Periodic 32K-native sliding/global FA3 windows `(1024, 2048, 4096, -1)`,
  - `IsoHomoCopyTikTok` lossless byte-level BPE + transducer conjugate tables,
  - Optional dynamic per-tensor Hopper FP8 GEMMs (`use_fp8=True`) via `torch._scaled_mm`.

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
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

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    layers=16,
    heads=16,
    kv_heads=16,
    head_dim=64,
    rope_dim=32,
    inter=2560,
    ve_gate_dim=32,
    unet_skips=True,
    use_holo=True,
    use_lexmix_v=True,
    use_ssmax=True,
    use_ptr_sink=True,
    use_recency=True,
    use_attn_gate=True,
    use_fp8=False,
    diag_beta_init=0.15,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, -1),
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}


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
    V = int(vocab_size)
    phi_train = np.full(V, -1, dtype=np.int64)
    bij_lut = np.full(V, -1, dtype=np.int64)
    canon_lut = np.arange(V, dtype=np.int64)
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, {"primary_pairs": 0, "double_links": 0, "gutter_links": 0}

    mr = tok.mergeable_ranks
    raw_nl_id = mr.get(b"\n")
    esc_nl_id = mr.get(b"\\n")

    primary_pairs = 0
    for b_raw, tid_raw in mr.items():
        if not b_raw or tid_raw >= V:
            continue
        b_esc = rfc8259_escape_bytes(b_raw)
        if b_esc == b_raw:
            continue
        tid_esc = mr.get(b_esc)
        if tid_esc is not None and tid_esc < V and tid_esc != tid_raw:
            if bij_lut[tid_raw] < 0 and bij_lut[tid_esc] < 0:
                bij_lut[tid_raw] = tid_esc
                bij_lut[tid_esc] = tid_raw
                phi_train[tid_raw] = tid_esc
                phi_train[tid_esc] = tid_raw
                canon_lut[tid_esc] = tid_raw
                primary_pairs += 1

    double_links = 0
    for b_single, tid_single in mr.items():
        if not b_single or tid_single >= V:
            continue
        if b_single.startswith((b"\\n", b"\\r", b"\\t", b'\\"', b"\\\\")):
            b_dbl = rfc8259_escape_bytes(b_single)
            if b_dbl != b_single:
                tid_dbl = mr.get(b_dbl)
                if tid_dbl is not None and tid_dbl < V and tid_dbl != tid_single:
                    if phi_train[tid_dbl] < 0:
                        phi_train[tid_dbl] = tid_single
                        double_links += 1
                    canon_lut[tid_dbl] = canon_lut[tid_single]

    gutter_links = 0
    if raw_nl_id is not None and raw_nl_id < V:
        for b_seq, tid in mr.items():
            if tid >= V or not b_seq or not b_seq.endswith(b"\t"):
                continue
            if _RE_GUTTER_BYTES.match(b_seq):
                canon_lut[tid] = raw_nl_id
                if esc_nl_id is not None and esc_nl_id < V and phi_train[tid] < 0:
                    phi_train[tid] = esc_nl_id
                    gutter_links += 1

    return phi_train, bij_lut, canon_lut, {
        "primary_pairs": int(primary_pairs),
        "double_links": int(double_links),
        "gutter_links": int(gutter_links),
    }


def rope_tables(T: int, r_dim: int, theta: float, device: torch.device):
    half = r_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, r_dim, 2, device=device, dtype=torch.float32) / r_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()   # [T, r_dim//2] f32


def apply_partial_rope_f32(x_f: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, r_dim: int):
    if r_dim <= 0:
        return x_f
    half = r_dim // 2
    x0 = x_f[..., :half]
    x1 = x_f[..., half:r_dim]
    c = cos[:, None, :half]
    s = sin[:, None, :half]
    r0 = x0 * c - x1 * s
    r1 = x0 * s + x1 * c
    if r_dim < x_f.shape[-1]:
        return torch.cat([r0, r1, x_f[..., r_dim:]], dim=-1)
    return torch.cat([r0, r1], dim=-1)


def _apply_holo_ref(
    qf, kf, ve_f, dk_flat,
    log_pos, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
):
    """Exact eager/CPU reference for Spectral Negacyclic Holo-PPM* + AtomBridge."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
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
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def _cf_pre_eager(
    h, ve, wv, wq, wk, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    use_holo: bool, use_lexmix_v: bool, eps: float,
):
    N = h.shape[0]
    dt = h.dtype
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)

    has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_f32(qf, cos, sin, r_dim)
    kf = apply_partial_rope_f32(kf, cos, sin, r_dim)

    has_rec = (rec_lin is not None) and (rec_log is not None) and (log_pos is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    if has_holo:
        qf, kf = _apply_holo_ref(
            qf, kf, ve.view(N, KV, hd).float(), doc_keep.reshape(-1),
            log_pos, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
        )

    q_out = qf.to(dt).contiguous()
    if k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return q_out, k_out, v


def _sdpa_varlen_cpu(q, k, v, cu_seqlens, window: int):
    """Exact causal (+ sliding window) varlen SDPA fallback for CPU tests."""
    N, H, hd = q.shape
    KV = k.shape[1]
    out = torch.empty_like(q)
    cu = cu_seqlens.tolist()
    for s_i in range(len(cu) - 1):
        a, b = cu[s_i], cu[s_i + 1]
        L = b - a
        if L <= 0:
            continue
        qs = q[a:b].transpose(0, 1).unsqueeze(0).float()   # [1, H, L, hd]
        ks = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vs = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if KV != H:
            rep = H // KV
            ks = ks.repeat_interleave(rep, dim=1)
            vs = vs.repeat_interleave(rep, dim=1)
        if window > 0 and window < L:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff <= window)
            os_ = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
        else:
            os_ = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        out[a:b] = os_[0].transpose(0, 1).to(q.dtype)
    return out


def _cf_post_attn_impl(x, h, av, v, w_agate, diag_beta, wo, ln_post_attn, eps: float):
    N = x.shape[0]
    dt = x.dtype
    H = av.shape[1]
    y = av + diag_beta.to(dt).view(1, H, 1) * v
    if w_agate is not None:
        g_o = (2.0 * torch.sigmoid(F.linear(h.float(), w_agate.float()))).to(dt).unsqueeze(-1)
        y = g_o * y
    a = F.linear(y.reshape(N, -1), wo)
    return x + F.rms_norm(a.float(), (a.shape[-1],), weight=ln_post_attn, eps=eps).to(dt)


def _cf_mlp_impl(x, ln_mlp, w_up_t, w_down, ln_post_mlp, eps: float):
    dt = x.dtype
    hm = F.rms_norm(x.float(), (x.shape[-1],), weight=ln_mlp, eps=eps).to(dt)
    m = F.linear(F.relu(torch.mm(hm, w_up_t)).square(), w_down)
    return x + F.rms_norm(m.float(), (m.shape[-1],), weight=ln_post_mlp, eps=eps).to(dt)


_CF_POST_ATTN = _cf_post_attn_impl
_CF_MLP = _cf_mlp_impl


def compile_blocks(**kw):
    """torch.compile the post-attention gating + ReLU^2 MLP sublayers (FA3 and Triton Holo-PPM* stay eager)."""
    global _CF_POST_ATTN, _CF_MLP
    _CF_POST_ATTN = torch.compile(_cf_post_attn_impl, **kw)
    _CF_MLP = torch.compile(_cf_mlp_impl, **kw)


def _layer_window(c, layer_idx: int) -> int:
    sched = c.get("window_schedule")
    if sched:
        return int(sched[layer_idx % len(sched)])
    return -1


class CopyFormerBlock(nn.Module):
    def __init__(self, c, layer_idx: int, has_skip: bool):
        super().__init__()
        D = int(c["hidden"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        I = int(c["inter"])
        self.D, self.H, self.KV, self.hd, self.I = D, H, KV, hd, I
        self.r_dim = int(c["rope_dim"])
        self.veg_dim = int(c["ve_gate_dim"])
        self.eps = float(c["eps"])
        self.layer_idx = int(layer_idx)
        self.window = _layer_window(c, layer_idx)
        self.has_skip = bool(has_skip)
        self.use_holo = bool(c.get("use_holo", True))
        self.use_lexmix_v = bool(c.get("use_lexmix_v", True))
        self.use_attn_gate = bool(c.get("use_attn_gate", True))
        self.use_fp8 = bool(c.get("use_fp8", False))

        # Residual mix scalars (Modded-NanoGPT / U-Net style)
        self.r_scale = nn.Parameter(torch.ones(1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        self.skip_scale = nn.Parameter(torch.zeros(1)) if self.has_skip else None

        # Pre/post norms
        self.ln_attn = nn.Parameter(torch.ones(D))
        self.ln_post_attn = nn.Parameter(torch.ones(D))
        self.ln_mlp = nn.Parameter(torch.ones(D))
        self.ln_post_mlp = nn.Parameter(torch.ones(D))

        # Attention & VE projections
        self.w_v = nn.Linear(D, KV * hd, bias=False)
        self.w_q = nn.Linear(D, H * hd, bias=False)
        self.w_k = nn.Linear(D, KV * hd, bias=False)
        self.w_o = nn.Linear(H * hd, D, bias=False)
        self.w_ve = nn.Linear(D, KV * hd, bias=False)

        # ReLU^2 MLP projections
        self.w_up = nn.Linear(D, I, bias=False)
        self.w_down = nn.Linear(I, D, bias=False)

        # Copy/induction & gating parameters
        self.ve_gate = nn.Parameter(torch.zeros(KV, self.veg_dim))
        self.q_norm = nn.Parameter(torch.ones(H * hd))
        self.k_norm = nn.Parameter(torch.ones(KV * hd))
        self.diag_beta = nn.Parameter(torch.full((H,), float(c.get("diag_beta_init", 0.15))))
        self.w_agate = nn.Parameter(torch.zeros(H, D)) if self.use_attn_gate else None

        self.ss_gain = nn.Parameter(torch.zeros(H)) if c.get("use_ssmax", True) else None
        self.rec_lin = nn.Parameter(torch.zeros(H)) if c.get("use_recency", True) else None
        self.rec_log = nn.Parameter(torch.zeros(H)) if c.get("use_recency", True) else None
        self.k_sink = nn.Parameter(torch.zeros(KV * hd)) if c.get("use_ptr_sink", True) else None

        if self.use_holo:
            self.holo_logit = nn.Parameter(torch.zeros(H))
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(torch.full((H,), float(c.get("atom_init", 0.25))))
            self.atom_k = nn.Parameter(torch.full((H,), float(c.get("atom_init", 0.25))))
        else:
            self.holo_logit = self.holo_scale_q = self.holo_scale_k = self.atom_q = self.atom_k = None

        # Direct BF16 leaf views populated by ShardedSplitMuonH (None on CPU/eval)
        self._W_vqk_bf16 = None
        self._W_o_bf16 = None
        self._W_up_bf16 = None
        self._W_down_bf16 = None
        self._direct_leaf = False

    def forward(
        self, x, x0, skip, ve_track_or_none, ve_all_detached, dve_all_box,
        cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen, holo_cs,
    ):
        dt = x.dtype
        use_triton_path = TK._use_triton(x) and dt == torch.bfloat16 and x.shape[0] > 0

        # 1. Pre-Attn ResMix + RMSNorm
        h = TK.fused_gg_res_mix_norm(x, x0, skip, self.r_scale, self.x0_scale, self.skip_scale, self.ln_attn, self.eps)

        # 2. QKV + Copy-Induction Prep (Holo-PPM* + AtomBridge + LexMix-V + Recency + SSMax + PtrSink)
        if use_triton_path:
            W_vqk = (
                self._W_vqk_bf16
                if self._W_vqk_bf16 is not None
                else torch.cat([self.w_v.weight, self.w_q.weight, self.w_k.weight], dim=0).to(dt)
            )
            q, k, v = TK.fused_cf_pre(
                h, ve_track_or_none, ve_all_detached, dve_all_box,
                W_vqk, self.w_v.weight, self.w_q.weight, self.w_k.weight,
                self.ve_gate, self.q_norm, self.k_norm,
                self.ss_gain, self.rec_lin, self.rec_log,
                self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
                holo_cs, cos, sin, doc_keep, log_pos, sink_mask,
                self.layer_idx, self.H, self.KV, self.r_dim, self.veg_dim,
                self.use_holo, self.use_lexmix_v, self._direct_leaf, self.use_fp8, self.eps,
            )
        else:
            ve_l = F.linear(x0, self.w_ve.weight.to(dt))
            q, k, v = _cf_pre_eager(
                h, ve_l, self.w_v.weight, self.w_q.weight, self.w_k.weight,
                self.ve_gate, self.q_norm, self.k_norm,
                self.ss_gain, self.rec_lin, self.rec_log,
                self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
                cos, sin, doc_keep, log_pos, sink_mask,
                self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
                self.use_holo, self.use_lexmix_v, self.eps,
            )

        # 3. Causal Attention (Hopper FA3 varlen -> FA2 varlen -> CPU SDPA)
        if x.is_cuda:
            mod, glob_ok, win_ok = get_fa3_caps(self.H, self.KV, self.hd)
            if self.window <= 0 and glob_ok and mod is not None:
                av = mod.flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
                av = av[0] if isinstance(av, tuple) else av
            elif self.window > 0 and win_ok and mod is not None:
                av = mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(self.window, 0),
                )
                av = av[0] if isinstance(av, tuple) else av
            else:
                av = _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, self.window)
        else:
            av = _sdpa_varlen_cpu(q, k, v, cu_seqlens, self.window)

        # 4. Headwise Gated Attention + Local V-Bypass + W_o + Post-Attn Residual
        wo = self._W_o_bf16 if self._W_o_bf16 is not None else self.w_o.weight.to(dt)
        if self.use_fp8 and x.is_cuda and dt == torch.bfloat16:
            N = x.shape[0]
            y = av + self.diag_beta.to(dt).view(1, self.H, 1) * v
            if self.w_agate is not None:
                g_o = (2.0 * torch.sigmoid(F.linear(h.float(), self.w_agate.float()))).to(dt).unsqueeze(-1)
                y = g_o * y
            a = TK.linear_opt(y.reshape(N, -1), wo, use_fp8=True)
            x = TK.fused_rms_norm_add(x, a, self.ln_post_attn, self.eps)
        else:
            x = _CF_POST_ATTN(x, h, av, v, self.w_agate, self.diag_beta, wo, self.ln_post_attn, self.eps)

        # 5. Dedicated ReLU^2 MLP + Post-MLP Residual
        wup_t = self._W_up_bf16 if self._W_up_bf16 is not None else self.w_up.weight.to(dt).t()
        wdn = self._W_down_bf16 if self._W_down_bf16 is not None else self.w_down.weight.to(dt)
        if self.use_fp8 and x.is_cuda and dt == torch.bfloat16:
            hm = TK.fused_rms_norm(x, self.ln_mlp, self.eps)
            u_m = F.relu(TK.linear_opt(hm, wup_t.t(), use_fp8=True)).square()
            m = TK.linear_opt(u_m, wdn, use_fp8=True)
            x = TK.fused_rms_norm_add(x, m, self.ln_post_mlp, self.eps)
        else:
            x = _CF_MLP(x, self.ln_mlp, wup_t, wdn, self.ln_post_mlp, self.eps)

        return x


class CopyFormer(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        D = int(self.c["hidden"])
        L = int(self.c["layers"])
        V = int(self.c["vocab"])
        self.L = L
        self.unet_skips = bool(self.c.get("unet_skips", True))
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([
            CopyFormerBlock(self.c, l, has_skip=(self.unet_skips and l >= L // 2))
            for l in range(L)
        ])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._W_ve_all_bf16 = None
        self._direct_leaf = False

    def attach_direct_bf16_views(self, ve_all, vqk_list, o_list, up_list, down_list):
        self._W_ve_all_bf16 = ve_all
        self._direct_leaf = ve_all is not None
        for l, blk in enumerate(self.layers):
            blk._W_vqk_bf16 = vqk_list[l] if vqk_list is not None else None
            blk._W_o_bf16 = o_list[l] if o_list is not None else None
            blk._W_up_bf16 = up_list[l] if up_list is not None else None
            blk._W_down_bf16 = down_list[l] if down_list is not None else None
            blk._direct_leaf = self._direct_leaf

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        H = int(self.c["heads"])
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.emb_norm.fill_(1.0)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.norm.fill_(1.0)

        gammas = self.c.get("holo_gammas", (0.35, 0.65, 0.82))
        q_sz = H // 4
        for blk in self.layers:
            for lin in (blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve, blk.w_up, blk.w_down):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.r_scale.fill_(1.0)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.zero_()
            blk.ln_attn.fill_(1.0)
            blk.ln_post_attn.fill_(0.5)
            blk.ln_mlp.fill_(1.0)
            blk.ln_post_mlp.fill_(0.5)
            blk.ve_gate.zero_()
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.diag_beta.fill_(float(self.c.get("diag_beta_init", 0.15)))
            if blk.w_agate is not None:
                blk.w_agate.zero_()
            if blk.ss_gain is not None:
                blk.ss_gain.zero_()
            if blk.rec_lin is not None:
                blk.rec_lin.zero_()
                blk.rec_log.zero_()
            if blk.k_sink is not None:
                blk.k_sink.zero_()
            if blk.holo_logit is not None:
                blk.holo_logit.zero_()
                for h_i in range(q_sz, H):
                    g_val = float(gammas[(h_i - q_sz) % len(gammas)])
                    p_val = max(1e-3, min(1.0 - 1e-3, g_val / 0.90))
                    blk.holo_logit[h_i] = math.log(p_val / (1.0 - p_val))
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                blk.atom_q.fill_(float(self.c.get("atom_init", 0.25)))
                blk.atom_k.fill_(float(self.c.get("atom_init", 0.25)))

    reset_parameters = init_weights

    def hidden(self, ids_flat, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen):
        act_dtype = torch.bfloat16 if ids_flat.is_cuda else torch.float32
        x0 = TK.fused_rms_norm(self.embed(ids_flat).to(act_dtype), self.emb_norm, float(self.c["eps"]))
        x = x0
        use_triton_path = TK._use_triton(x) and act_dtype == torch.bfloat16 and x.shape[0] > 0

        ve_all = None
        ve_all_det = None
        dve_all_box = [None]
        holo_cs = TK.get_holo_cs(x.device) if use_triton_path else None
        if use_triton_path:
            EKV = int(self.c["kv_heads"]) * int(self.c["head_dim"])
            W_ve_all = (
                self._W_ve_all_bf16
                if self._W_ve_all_bf16 is not None
                else torch.cat([blk.w_ve.weight for blk in self.layers], dim=0).to(act_dtype)
            )
            ve_all = TK._VEAllProjFn.apply(
                x0, W_ve_all, EKV, self._direct_leaf, *[blk.w_ve.weight for blk in self.layers],
            )
            ve_all_det = ve_all.detach()

        half_L = self.L // 2
        saved = []
        for l, blk in enumerate(self.layers):
            if self.unet_skips and l < half_L:
                saved.append(x)
            skip = saved[self.L - 1 - l] if (self.unet_skips and l >= half_L) else None
            ve_track = ve_all if (l == 0 and use_triton_path) else None
            x = blk(
                x, x0, skip, ve_track, ve_all_det, dve_all_box,
                cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen, holo_cs,
            )
        return TK.fused_rms_norm(x, self.norm, float(self.c["eps"]))


def resolve_tokenizer_path(tok_path: str, data_dir: str) -> str:
    cands = [
        tok_path,
        os.path.join(data_dir, "tokenizer", "tokenizer.json"),
        os.path.join(data_dir, "tokenizer.json"),
        *DEFAULT_TOKENIZER_PATHS,
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Tokenizer not found in any of: {cands}")


def resolve_layer_windows(c: dict) -> list:
    L = int(c["layers"])
    return [_layer_window(c, l) for l in range(L)]


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int):
    """Exact NumPy doc boundaries, per-doc positions, and doc_keep mask for StageLoader."""
    B, T = ids_2d.shape
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    starts_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(starts_flat).astype(np.int32)
    cu = np.concatenate([pos_starts, np.array([B * T], dtype=np.int32)])
    mx = int((cu[1:] - cu[:-1]).max()) if len(cu) > 1 else 0
    idx = np.arange(B * T, dtype=np.int64)
    seg = np.cumsum(starts_flat, dtype=np.int64) - 1
    rel_pos = idx - pos_starts.astype(np.int64)[seg]
    dk = ~starts_flat
    return cu, mx, rel_pos, dk


def doc_boundaries_and_meta(ids_2d: torch.Tensor, eos_id: int, rope_cos: torch.Tensor, rope_sin: torch.Tensor, eot_id: int = -1):
    """ids_2d [B, T] -> cu_seqlens, max_len, doc_keep [B*T], log_pos [B*T], sink_mask [B*T], cos [B*T, r/2], sin [B*T, r/2].
    Strictly causal within each document (new doc at t=0 and after EOS).
    """
    B, T = ids_2d.shape
    dev = ids_2d.device
    starts = torch.zeros((B, T), dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    starts_flat = starts.flatten()
    pos_starts = torch.nonzero(starts_flat).flatten().to(torch.int32)
    cu = torch.cat([pos_starts, torch.tensor([B * T], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max().item()) if len(cu) > 1 else 0

    idx = torch.arange(B * T, dtype=torch.int64, device=dev)
    seg = torch.cumsum(starts_flat.to(torch.int64), dim=0) - 1
    doc_start = pos_starts.to(torch.int64)[seg]
    rel_pos = (idx - doc_start).clamp(min=0, max=rope_cos.shape[0] - 1)
    doc_keep = ~starts_flat
    log_pos = torch.log1p(rel_pos.float() * (1.0 / 16.0))
    ids_flat = ids_2d.flatten()
    sink_mask = (~doc_keep) | (ids_flat == int(eot_id)) if int(eot_id) >= 0 else (~doc_keep)
    cos = rope_cos[rel_pos]
    sin = rope_sin[rel_pos]
    return cu, max_len, doc_keep, log_pos, sink_mask, cos, sin


class _M:
    """Spec 8.2 model wrapper for CopyFormer."""

    def __init__(self, model: CopyFormer, tok: CopyTikTok, device: torch.device, context: int):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = int(model.c["bos_id"])
        self.eos_id = int(model.c["eos_id"])
        self.eot_id = int(model.c.get("eot_id", -1))
        self.context = int(context)
        self._rope = rope_tables(self.context + 4, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)

    def tokenize(self, text: str):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)

    def token_offsets(self, text: str):
        return self.tok.token_offsets(text)

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context, f"T={T} > context={self.context}"
        cu, mx, dk, lp, sm, cos, sin = doc_boundaries_and_meta(
            ids, self.eos_id, self._rope[0], self._rope[1], eot_id=self.eot_id,
        )
        h = self.model.hidden(ids.flatten(), cos, sin, dk, lp, sm, cu, mx)
        W = self.model.lm_head.weight.to(h.dtype)
        out = torch.empty((B * T, W.shape[0]), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = dict(cfg["model"])
    mcfg["use_fp8"] = False  # exact BF16/FP32 inference at scoring time
    model = CopyFormer(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev)
    model.load_state_dict(sd)
    model.eval()
    tok_p = os.path.join(out_dir, "custom_tok.json")
    if not os.path.isfile(tok_p):
        tok_p = os.path.join(out_dir, "tokenizer.json")
    tok = CopyTikTok.load(tok_p)
    return _M(model, tok, dev, int(mcfg["seq_len"]))
