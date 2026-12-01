"""Heterogeneous 2-Member `DeltaPKM-CopyFormer` (`sr-19/exp02`):
  1. `PAT_TRUE_SYM` (`CopyTikTok`): full `[\\p{L}_][\\p{L}\\p{N}_]*` identifier & multi-char operator BPE
     with 4-way `cat -n` / JSON-escape line-prefix token isomorphism (`sr-69@221e792d`, `sr-45@c63d73f`).
  2. 2-Member `902.6M` Heterogeneous `DeltaPKM-CopyFormer` Ensemble (`0.00%` 8-GPU Muon & PKM ZeRO-1 padding):
       - Member 0 (`CONFIG_DEEP16`, `449.1M` = `344.2M` active + `104.9M` PKM):
         `D=1024, I=3072, L=16, H=16` (`12` CopyGAU + `4` GatedDelta + `16` SwiGLU + `4` PKM at `(3, 7, 11, 14)`).
       - Member 1 (`CONFIG_WIDE12`, `453.5M` = `369.6M` active + `83.9M` PKM):
         `D=1280, I=4608, L=12, H=20` (`8` CopyGAU + `4` GatedDelta + `8` SwiGLU + `4` PKM at `(2, 5, 8, 10)`).
  3. Post-RMSNorm annealed MLP dropout (`0.04 -> 0.0`), Zero-Stale-KV `Last-SwiGLU + 3TS` Causal Dynamic Evaluation,
     2-Head 7-Gram 4-Channel `SessionPointer`, probability-space `logaddexp` ensembling, and `<eos>`-safe `RenderCopy`.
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

# PAT_TRUE_SYM:
#   Preserves full snake_case / identifier atoms `[ \t]?[\p{L}_][\p{L}\p{N}_]*` and multi-character operators
#   while isolating `[\r\n]+ *\p{N}{1,6}\t` (`cat -n` gutters) and JSON escape runs.
PAT_TRUE_SYM = "|".join(
    [
        r"""[\r\n]+ *\p{N}{1,6}\t""",
        r"""(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+""",
        r""" ?(?:\\\\["'\\])+| ?(?:\\["'\\])+| ?"|\\u[0-9a-fA-F]{4}""",
        r"""(?:'s|'t|'re|'ve|'m|'ll|'d)""",
        r"""[ \t]?[\p{L}_][\p{L}\p{N}_]*""",
        r"""\p{N}{1,3}""",
        r"""[ \t]?(?:==|!=|<=|>=|->|=>|::|\.\.\.|\+=|-=|\*=|/=|&&|\|\||<<|>>|\*\*)""",
        r"""[ \t]?[^\s\\"\p{L}\p{N}_]""",
        r"""\\+|[\t ]+|\s+""",
    ]
)
ISO_LINE_COPY_BPE_PAT = PAT_TRUE_SYM
ISO_HOMO_COPY_BPE_PAT = PAT_TRUE_SYM
HOMO_COPY_BPE_PAT = PAT_TRUE_SYM
COPY_BPE_PAT = PAT_TRUE_SYM

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

# Member 0 (`Deep-16`, `449.1M` = `344.2M` active + `104.9M` PKM):
#   Muon buckets (`world=8`): `(1024, 1024)=72` (`9/GPU`), `(1024, 2048)=24` (`3/GPU`), `(1024, 3072)=48` (`6/GPU`).
CONFIG_DEEP16 = dict(
    arch_name="deep16",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    unet_skips=True,
    global_shift_nope=True,
    diag_beta_low=0.05,
    diag_beta_high=0.80,
    use_ctw_isocopy=True,
    use_holo=True,
    use_lexmix_v=True,
    use_ssmax=True,
    use_ptr_sink=True,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    mixer_types=(
        "gau", "gau", "gau", "delta",
        "gau", "gau", "gau", "delta",
        "gau", "gau", "gau", "delta",
        "gau", "gau", "delta", "gau",
    ),
    gau_windows=(1024, 2048, -1, 2048, 4096, -1, 2048, 4096, -1, 2048, 4096, -1),
    mlp_layers=tuple(range(16)),
    pkm_layers=(3, 7, 11, 14),
    pkm_heads=4,
    pkm_k_sub=320,
    pkm_d_q=64,
    pkm_d_v=256,
    pkm_topk=8,
    pkm_ln_init=0.05,
    mlp_dropout=0.0,
    delta_chunk=64,
    delta_beta_max=1.95,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
    bos_align=False,
)

# Member 1 (`Wide-12`, `453.5M` = `369.6M` active + `83.9M` PKM):
#   Muon buckets (`world=8`): `(1280, 1280)=56` (`7/GPU`), `(1280, 2560)=16` (`2/GPU`), `(1280, 4608)=24` (`3/GPU`).
CONFIG_WIDE12 = dict(
    CONFIG_DEEP16,
    arch_name="wide12",
    hidden=1280,
    inter=4608,
    layers=12,
    heads=20,
    kv_heads=20,
    mixer_types=("gau", "delta", "gau", "gau", "gau", "delta", "gau", "gau", "delta", "gau", "delta", "gau"),
    gau_windows=(1024, 2048, -1, 1536, 4096, -1, 3072, -1),
    mlp_layers=(1, 3, 5, 7, 8, 9, 10, 11),
    pkm_layers=(2, 5, 8, 10),
    pkm_heads=4,
    pkm_k_sub=256,
    pkm_d_q=64,
    pkm_d_v=320,
)

CONFIG = dict(CONFIG_DEEP16)

_FA3_CAPS = {}
_DELTA_IDX_CACHE = {}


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


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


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
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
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


def gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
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
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
):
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


def gau_pre(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
):
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)

    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt))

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
    elif do_shift and r_dim < hd and N > 1:
        k_hi = kf[:, :, r_dim:]
        k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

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
    return u, v, q_out, k_out


def gau_post(
    x, u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    N = x.shape[0]
    dt = x.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)
        p0 = torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float()))
        c0 = (p0 * s_iso.float().view(1, KV)).unsqueeze(-1)
        c1 = (2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))).unsqueeze(-1)
        db = diag_beta.view(1, KV, 2).to(dt).float()
        u_f = u.view(N, KV, 2, hd).float()
        g0 = ((u_f[:, :, 0, :] + c0) * (av_f + db[:, :, 0:1] * v_f)).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f)).to(dt)
        gated = torch.stack([g0, g1], dim=2).reshape(N, -1)
        o = F.linear(gated, wo.to(dt))
        return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


def compile_blocks(**kw):
    """No-op: custom Triton SM90 kernels run with 0.0s Inductor compilation overhead."""
    return


def _delta_static_masks(C: int, device):
    key = (C, device)
    if key not in _DELTA_IDX_CACHE:
        idx = torch.arange(C, device=device)
        strict_tril = (idx[:, None] > idx[None, :]).unsqueeze(0).unsqueeze(0)
        tril_inc = (idx[:, None] >= idx[None, :]).unsqueeze(0).unsqueeze(0)
        eye = torch.eye(C, dtype=torch.float32, device=device)
        _DELTA_IDX_CACHE[key] = (strict_tril, tril_inc, eye)
    return _DELTA_IDX_CACHE[key]


class _PackedQKVGFn(torch.autograd.Function):
    """Single TensorCore GEMM `h @ W_qkvg^T` (`[N, D] @ [D, 4*E]`) supporting persistent BF16 leaf views."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, W_qkvg_bf16: torch.Tensor, w_q, w_k, w_v, w_g, E: int, direct_leaf: bool):
        h_c = h.contiguous()
        qkvg = torch.mm(h_c, W_qkvg_bf16.t())
        ctx.save_for_backward(h_c, W_qkvg_bf16)
        ctx.E = E
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtypes = (
            (w_q.dtype, w_k.dtype, w_v.dtype, w_g.dtype)
            if (not direct_leaf and w_q is not None)
            else (torch.bfloat16,) * 4
        )
        return qkvg

    @staticmethod
    def backward(ctx, dqkvg: torch.Tensor):
        h_c, W_qkvg_bf16 = ctx.saved_tensors
        dqkvg_c = dqkvg.contiguous()
        dh = torch.mm(dqkvg_c, W_qkvg_bf16)
        dw = torch.mm(dqkvg_c.t(), h_c)
        if ctx.direct_leaf:
            return dh, dw, None, None, None, None, None, None
        E = ctx.E
        dt_q, dt_k, dt_v, dt_g = ctx.w_dtypes
        return (
            dh, None,
            dw[:E].to(dt_q),
            dw[E : 2 * E].to(dt_k),
            dw[2 * E : 3 * E].to(dt_v),
            dw[3 * E :].to(dt_g),
            None, None,
        )


class _LinearLeafFn(torch.autograd.Function):
    """Single TensorCore GEMM `x @ W_bf16^T` supporting persistent BF16 leaf views (`direct_leaf=True`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, W_bf16: torch.Tensor, w_orig, direct_leaf: bool):
        x_c = x.contiguous()
        y = torch.mm(x_c, W_bf16.t())
        ctx.save_for_backward(x_c, W_bf16)
        ctx.direct_leaf = bool(direct_leaf)
        ctx.w_dtype = w_orig.dtype if (not direct_leaf and w_orig is not None) else torch.bfloat16
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, W_bf16 = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.mm(dy_c, W_bf16)
        dw = torch.mm(dy_c.t(), x_c)
        if ctx.direct_leaf:
            return dx, dw, None, None
        return dx, None, dw.to(ctx.w_dtype), None


def chunkwise_gated_delta_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_g: torch.Tensor,
    doc_keep: torch.Tensor,
    C: int = 64,
    n_seqs: int = 1,
) -> torch.Tensor:
    """Exact chunkwise WY Gated DeltaNet (`C = 64`) with multi-reset intra-chunk segment isolation:
      - Zero `-inf`/`NaN` even when multiple `<eos>` resets occur inside the same 64-token chunk.
      - Arbitrary `N` (`1 <= N <= 32768*B`) via zero-leak tail padding (`dk_pad = False`).
      - Launches `B_scan * H` parallel Triton SM90 TensorCore programs when `N % (n_seqs * C) == 0`.
    """
    N, H, hd = q.shape
    if N == 0:
        return torch.empty_like(q)
    dt = q.dtype
    dk = doc_keep.reshape(N).bool()

    pad = (C - (N % C)) % C
    if pad > 0:
        q_p = F.pad(q, (0, 0, 0, 0, 0, pad))
        k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
        b_p = F.pad(beta, (0, 0, 0, pad))
        lg_p = F.pad(log_g, (0, 0, 0, pad))
        dk_p = F.pad(dk, (0, pad), value=False)
    else:
        q_p, k_p, v_p, b_p, lg_p, dk_p = q, k, v, beta, log_g, dk

    N_p = q_p.shape[0]
    nC = N_p // C
    qc = q_p.view(nC, C, H, hd).permute(0, 2, 1, 3).float()
    kc = k_p.view(nC, C, H, hd).permute(0, 2, 1, 3).float()
    vc = v_p.view(nC, C, H, hd).permute(0, 2, 1, 3).float()
    bc = b_p.view(nC, C, H).permute(0, 2, 1).float()
    lgc = lg_p.view(nC, C, H).permute(0, 2, 1).float()
    rst = (~dk_p).view(nC, C)
    seg = torch.cumsum(rst.to(torch.int32), dim=-1)

    lg_clean = torch.where(rst[:, None, :], torch.zeros_like(lgc), lgc.clamp(min=-30.0, max=0.0))
    g_cum = torch.cumsum(lg_clean, dim=-1)

    strict_tril, tril_inc, eye_C = _delta_static_masks(C, q.device)
    same_seg = seg[:, None, :, None] == seg[:, None, None, :]
    diff = (g_cum[:, :, :, None] - g_cum[:, :, None, :]).clamp(max=0.0)
    exp_diff = torch.exp(diff)
    gam_strict = torch.where(strict_tril & same_seg, exp_diff, torch.zeros_like(exp_diff))
    gam_inc = torch.where(tril_inc & same_seg, exp_diff, torch.zeros_like(exp_diff))

    kb = kc * bc.unsqueeze(-1)
    vb = vc * bc.unsqueeze(-1)
    A = torch.matmul(kb, kc.transpose(-1, -2)) * gam_strict

    # Exact unit-lower-triangular WY solve `(I + A) [u, w] = [vb, kb * from_start]`:
    # immune to the `10^21` FP32 cancellation blowup of Neumann squaring when `beta > 1` on repeated code tokens.
    from_start = torch.where(seg[:, None, :] == 0, torch.exp(g_cum), torch.zeros_like(g_cum))
    rhs = torch.cat([vb, kb * from_start.unsqueeze(-1)], dim=-1)
    uw = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
    u = uw[..., :hd]
    w = uw[..., hd:]

    no_rst = seg[:, -1] == 0
    a_chunk = torch.where(no_rst[:, None], torch.exp(g_cum[:, :, -1]), torch.zeros_like(g_cum[:, :, -1]))
    to_end = torch.where(
        seg[:, None, :] == seg[:, None, -1:],
        torch.exp((g_cum[:, :, -1:] - g_cum).clamp(max=0.0)),
        torch.zeros_like(g_cum),
    )
    k_end = kc * to_end.unsqueeze(-1)

    # Multi-sequence parallel scan when sequence boundaries align with `nC // B_scan`
    B_scan = int(n_seqs) if (int(n_seqs) > 1 and pad == 0 and (nC % int(n_seqs) == 0)) else 1
    nC_s = nC // B_scan
    scan_dt = torch.bfloat16 if (dt == torch.bfloat16 and q.is_cuda) else torch.float32
    keep_c0 = (~rst[:, 0]).to(torch.float32).view(B_scan, nC_s, 1).expand(B_scan, nC_s, H).permute(0, 2, 1).contiguous()
    u_s = u.view(B_scan, nC_s, H, C, hd).permute(0, 2, 1, 3, 4).to(scan_dt).contiguous()
    w_s = w.view(B_scan, nC_s, H, C, hd).permute(0, 2, 1, 3, 4).to(scan_dt).contiguous()
    ke_s = k_end.view(B_scan, nC_s, H, C, hd).permute(0, 2, 1, 3, 4).to(scan_dt).contiguous()
    ac_s = a_chunk.view(B_scan, nC_s, H).permute(0, 2, 1).contiguous()

    S_prev_s, v_new_s = TK.delta_interchunk_scan(u_s, w_s, ke_s, ac_s, keep_c0)
    S_prev = S_prev_s.permute(0, 2, 1, 3, 4).reshape(nC, H, hd, hd).float()
    v_new = v_new_s.permute(0, 2, 1, 3, 4).reshape(nC, H, C, hd).float()

    q_sc = qc * from_start.unsqueeze(-1)
    M_qk = torch.matmul(qc, kc.transpose(-1, -2)) * gam_inc
    o_chunk = torch.matmul(q_sc, S_prev) + torch.matmul(M_qk, v_new)
    out = o_chunk.permute(0, 2, 1, 3).reshape(N_p, H, hd)[:N]
    return out.to(dt)


class CopyGAUMixer(nn.Module):
    """CopyGAU mixer (`gau_idx = 0..7`) with Holo-PPM*, AtomBridge, LexMix-V, and IsoCTW gating."""

    def __init__(self, c: dict, layer_idx: int, gau_idx: int, window: int):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        self.gau_idx = gau_idx
        self.window = int(window)
        self.H, self.KV, self.G_q, self.g_u, self.hd = H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, c["eps"]
        self.beta_low = float(c.get("diag_beta_low", 0.05))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_holo = (
            bool(c.get("use_holo", True))
            and (gau_idx >= 1 or self.window < 0 or self.window >= 4096)
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", True))
        self.use_ssmax = bool(c.get("use_ssmax", True)) and (self.window < 0)
        self.use_recency = bool(c.get("use_recency", True)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", True))
        self.use_ptr_sink = bool(c.get("use_ptr_sink", True))
        self.use_ctw = bool(c.get("use_ctw_isocopy", True)) and (g_u == 2) and (H == KV)
        self.holo_gammas = tuple(float(x) for x in c.get("holo_gammas", (0.35, 0.65, 0.82)))
        self.atom_init = float(c.get("atom_init", 0.25))
        self.s_iso_init = float(c.get("s_iso_init", 0.25))
        self.ctw0_diag_init = float(c.get("ctw0_diag_init", 0.5))
        self.ctw0_bias_init = float(c.get("ctw0_bias_init", -2.0))

        self.w_u = nn.Linear(D, EU, bias=False)
        self.w_v = nn.Linear(D, EKV, bias=False)
        self.w_q = nn.Linear(D, EQ, bias=False)
        self.w_k = nn.Linear(D, EKV, bias=False)
        self.w_o = nn.Linear(EU, D, bias=False)
        self.w_ve = nn.Linear(D, EKV, bias=False)

        self.ve_gate = nn.Parameter(torch.zeros(KV * veg_dim))
        self.diag_beta = nn.Parameter(self._make_beta_init())
        self.q_norm = nn.Parameter(torch.ones(EQ))
        self.k_norm = nn.Parameter(torch.ones(EKV))
        if self.use_ssmax:
            self.ss_gain = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("ss_gain", None)
        if self.use_recency:
            self.rec_lin = nn.Parameter(torch.zeros(H))
            self.rec_log = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("rec_lin", None)
            self.register_parameter("rec_log", None)
        if self.use_holo:
            self.holo_logit = nn.Parameter(self._make_holo_logit_init())
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(self._make_atom_init())
            self.atom_k = nn.Parameter(self._make_atom_init())
        else:
            self.register_parameter("holo_logit", None)
            self.register_parameter("holo_scale_q", None)
            self.register_parameter("holo_scale_k", None)
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)
        if self.use_ptr_sink:
            self.k_sink = nn.Parameter(torch.zeros(EKV))
        else:
            self.register_parameter("k_sink", None)
        if self.use_ctw:
            self.w_ctw0 = nn.Parameter((torch.eye(H) * self.ctw0_diag_init).reshape(-1))
            self.b_ctw0 = nn.Parameter(torch.full((H,), self.ctw0_bias_init))
            self.w_ctw1 = nn.Parameter(torch.zeros(H * H))
            self.b_ctw1 = nn.Parameter(torch.zeros(H))
            self.s_iso = nn.Parameter(torch.full((H,), self.s_iso_init))
        else:
            self.register_parameter("w_ctw0", None)
            self.register_parameter("b_ctw0", None)
            self.register_parameter("w_ctw1", None)
            self.register_parameter("b_ctw1", None)
            self.register_parameter("s_iso", None)
        self.post_layernorm = nn.Parameter(torch.ones(D))

    def _make_beta_init(self) -> torch.Tensor:
        if self.g_u == 1:
            return torch.full((self.H,), 0.5 * (self.beta_low + self.beta_high), dtype=torch.float32)
        ramp = torch.linspace(self.beta_low, self.beta_high, steps=self.g_u, dtype=torch.float32)
        return ramp.repeat(self.H)

    def _make_holo_logit_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        q_sz = self.H // 4
        for q_idx, g_val in enumerate(self.holo_gammas[:3], start=1):
            p = min(max(g_val / 0.90, 1e-4), 1.0 - 1e-4)
            logit = math.log(p / (1.0 - p))
            t[q_idx * q_sz : (q_idx + 1) * q_sz] = logit
        return t

    def _make_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        t[self.H // 4 :] = self.atom_init
        return t


class GatedDeltaMixer(nn.Module):
    """Chunkwise WY Gated DeltaNet mixer (`H=16, hd=64, C=64`) with negative-eigenvalue `beta in (0, 1.95)`."""

    def __init__(self, c: dict, layer_idx: int, delta_idx: int):
        super().__init__()
        D, H, hd = c["hidden"], c["heads"], c["head_dim"]
        E = H * hd
        self.layer_idx = layer_idx
        self.delta_idx = delta_idx
        self.H, self.hd, self.E = H, hd, E
        self.C = int(c.get("delta_chunk", 64))
        self.beta_max = float(c.get("delta_beta_max", 1.95))
        self.eps = float(c["eps"])

        # Five `[1024, 768]` Muon matrices (`w_o` transposed in `(1024, 768)` bucket)
        self.w_q = nn.Linear(D, E, bias=False)
        self.w_k = nn.Linear(D, E, bias=False)
        self.w_v = nn.Linear(D, E, bias=False)
        self.w_g = nn.Linear(D, E, bias=False)
        self.w_o = nn.Linear(E, D, bias=False)

        # Lightweight scalar gate projections (`24.6K` params in AdamW)
        self.w_bg = nn.Linear(D, 2 * H, bias=False)
        self.b_beta = nn.Parameter(torch.zeros(H))
        self.b_decay = nn.Parameter(torch.zeros(H))
        self.a_log = nn.Parameter(self._make_a_log_init())
        self.conv_weight = nn.Parameter(self._make_conv_init())
        self.q_scale = nn.Parameter(torch.full((H,), 1.0 / math.sqrt(hd)))
        self.out_norm = nn.Parameter(torch.ones(E))
        self.post_layernorm = nn.Parameter(torch.ones(D))

    def _make_a_log_init(self) -> torch.Tensor:
        # Multi-timescale half-lives spanning `16 .. 8192` tokens across the 16 heads
        half_lives = torch.logspace(math.log10(16.0), math.log10(8192.0), steps=self.H, dtype=torch.float32)
        rates = math.log(2.0) / half_lives
        # At `b_decay = 0`, `softplus(0) = ln(2)`, so `exp(a_log) * ln(2) = rates => a_log = log(rates / ln(2))`
        return torch.log(rates / math.log(2.0))

    def _make_conv_init(self) -> torch.Tensor:
        w = torch.zeros((4, 3 * self.E), dtype=torch.float32)
        w[0].fill_(1.0)
        return w

    def forward_from_h(
        self, x: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor,
        n_seqs: int = 1, W_qkvg_leaf=None, W_o_leaf=None,
    ) -> torch.Tensor:
        N = h.shape[0]
        dt = h.dtype
        E, H, hd = self.E, self.H, self.hd
        direct_leaf = (W_qkvg_leaf is not None) and (W_o_leaf is not None)
        if direct_leaf:
            qkvg = _PackedQKVGFn.apply(h, W_qkvg_leaf, None, None, None, None, E, True)
        elif W_qkvg_leaf is not None:
            qkvg = _PackedQKVGFn.apply(
                h, W_qkvg_leaf, self.w_q.weight, self.w_k.weight, self.w_v.weight, self.w_g.weight, E, False
            )
        else:
            qkvg = torch.cat(
                [
                    F.linear(h, self.w_q.weight.to(dt)),
                    F.linear(h, self.w_k.weight.to(dt)),
                    F.linear(h, self.w_v.weight.to(dt)),
                    F.linear(h, self.w_g.weight.to(dt)),
                ],
                dim=-1,
            )

        qkv_conv = TK.causal_conv4_silu(qkvg[:, : 3 * E].contiguous(), self.conv_weight, doc_keep)
        g_out = qkvg[:, 3 * E :]

        q_raw = qkv_conv[:, :E].view(N, H, hd).float()
        k_raw = qkv_conv[:, E : 2 * E].view(N, H, hd).float()
        v = qkv_conv[:, 2 * E :].view(N, H, hd)

        # L2-normalized Q and K so `(I - beta k k^T)` has exact spectrum `{1, ..., 1, 1 - beta}`
        q = (F.normalize(q_raw, p=2.0, dim=-1, eps=1e-6) * self.q_scale.float().view(1, H, 1)).to(dt)
        k = F.normalize(k_raw, p=2.0, dim=-1, eps=1e-6).to(dt)

        bg = F.linear(h.float(), self.w_bg.weight.float())
        beta = self.beta_max * torch.sigmoid(bg[:, :H] + self.b_beta.float())
        log_g = -F.softplus(bg[:, H:] + self.b_decay.float()) * torch.exp(
            self.a_log.float().clamp(min=-20.0, max=8.0)
        ).view(1, H)

        o_delta = chunkwise_gated_delta_wy(q, k, v, beta, log_g, doc_keep, C=self.C, n_seqs=n_seqs)
        o_flat = o_delta.reshape(N, E).float()
        # Head-wise RMSNorm * SiLU(g_out) readout (`Yang et al., ICLR 2025`)
        o_normed = (
            F.rms_norm(o_flat.view(N, H, hd), (hd,), eps=self.eps).reshape(N, E) * self.out_norm.float().view(1, E)
        )
        gated = (o_normed * F.silu(g_out.float())).to(dt).contiguous()

        if direct_leaf:
            proj_o = _LinearLeafFn.apply(gated, W_o_leaf, None, True)
        elif W_o_leaf is not None:
            proj_o = _LinearLeafFn.apply(gated, W_o_leaf, self.w_o.weight, False)
        else:
            proj_o = F.linear(gated, self.w_o.weight.to(dt))
        return TK.fused_rms_norm_add(x, proj_o, self.post_layernorm, self.eps)


class SwiGLUMLP(nn.Module):
    """Fused SwiGLU MLP (`D -> I -> D`) with post-RMSNorm annealed residual dropout (`Xue et al. 2023`)."""

    def __init__(self, c: dict):
        super().__init__()
        D, I = c["hidden"], c["inter"]
        self.D, self.I, self.eps = D, I, float(c["eps"])
        self.drop_p = float(c.get("mlp_dropout", 0.0))
        self.pre_layernorm = nn.Parameter(torch.ones(D))
        self.w_gate = nn.Linear(D, I, bias=False)
        self.w_up = nn.Linear(D, I, bias=False)
        self.w_down = nn.Linear(I, D, bias=False)
        self.post_layernorm = nn.Parameter(torch.ones(D))

    def forward(self, x: torch.Tensor, W_gu_leaf=None, W_down_leaf=None) -> torch.Tensor:
        dt = x.dtype
        h = rms_norm(x, self.pre_layernorm, self.eps)
        if TK._use_triton(x) and dt == torch.bfloat16 and W_gu_leaf is not None and W_down_leaf is not None:
            direct_leaf = W_gu_leaf.requires_grad
            m = TK._FusedSwiGLUFn.apply(
                h, W_gu_leaf, W_down_leaf,
                None if direct_leaf else self.w_gate.weight,
                None if direct_leaf else self.w_up.weight,
                None if direct_leaf else self.w_down.weight,
                direct_leaf,
            )
        else:
            m = F.linear(
                F.silu(F.linear(h, self.w_gate.weight.to(dt))) * F.linear(h, self.w_up.weight.to(dt)),
                self.w_down.weight.to(dt),
            )
        if self.training and self.drop_p > 0.0:
            return x + F.dropout(TK.fused_rms_norm(m, self.post_layernorm, self.eps), p=self.drop_p, training=True)
        return TK.fused_rms_norm_add(x, m, self.post_layernorm, self.eps)


_PKM_BAG_CHUNK = 16384


def _weighted_pkm_bag_forward_impl(
    bag_in: torch.Tensor, pkm_values: torch.Tensor, bag_w_fp32: torch.Tensor
) -> torch.Tensor:
    R = bag_in.shape[0]
    D_v = pkm_values.shape[1]
    out_dt = pkm_values.dtype
    out = torch.empty((R, D_v), dtype=out_dt, device=pkm_values.device)
    for s in range(0, R, _PKM_BAG_CHUNK):
        e = min(R, s + _PKM_BAG_CHUNK)
        idx_c = bag_in[s:e]
        if idx_c.dtype != torch.long:
            idx_c = idx_c.to(torch.long)
        vals_c = F.embedding(idx_c, pkm_values)
        w_c = bag_w_fp32[s:e]
        out[s:e] = (vals_c.float() * w_c.unsqueeze(-1)).sum(dim=1).to(out_dt)
    return out


class _WeightedPKMBagFn(torch.autograd.Function):
    """Chunked FP32-accumulated weighted Product-Key Memory gather/scatter.

    Replaces `F.embedding_bag(..., per_sample_weights=...)`, whose CUDA backward
    (`_embedding_bag_per_sample_weights_backward_cuda`) only dispatches FP32/FP64
    and raises `NotImplementedError` on `BFloat16`. Saves only `(int32 indices, fp32 weights)`
    (`~8.4 MB`/layer at `N_loc=32,768`), preserves exact row-independent FP32 weighted sums
    (`causal_max_diff == 0.0`), and accumulates colliding PKM slot gradients in FP32 via `index_add_`.
    """

    @staticmethod
    def forward(ctx, bag_in: torch.Tensor, pkm_values: torch.Tensor, bag_w_fp32: torch.Tensor):
        w_f32 = bag_w_fp32.float().contiguous()
        idx_i32 = bag_in.to(torch.int32).contiguous()
        ctx.save_for_backward(idx_i32, pkm_values, w_f32)
        return _weighted_pkm_bag_forward_impl(bag_in, pkm_values, w_f32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        idx_i32, pkm_values, w_f32 = ctx.saved_tensors
        need_pkm = ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        R, K = idx_i32.shape
        D_v = pkm_values.shape[1]
        dev = pkm_values.device

        d_pkm_fp32 = (
            torch.zeros(pkm_values.shape, dtype=torch.float32, device=dev)
            if need_pkm
            else None
        )
        d_w = torch.empty((R, K), dtype=torch.float32, device=dev) if need_w else None

        if need_pkm or need_w:
            for s in range(0, R, _PKM_BAG_CHUNK):
                e = min(R, s + _PKM_BAG_CHUNK)
                m = e - s
                idx_c = idx_i32[s:e].to(torch.long)
                go_f = grad_out[s:e].float()
                if need_w:
                    vals_c = F.embedding(idx_c, pkm_values).float()
                    d_w[s:e] = (vals_c * go_f.unsqueeze(1)).sum(dim=-1)
                if need_pkm:
                    w_c = w_f32[s:e]
                    upd = (go_f.unsqueeze(1) * w_c.unsqueeze(-1)).reshape(m * K, D_v)
                    d_pkm_fp32.index_add_(0, idx_c.reshape(-1), upd)

        d_pkm = d_pkm_fp32.to(pkm_values.dtype) if d_pkm_fp32 is not None else None
        return None, d_pkm, d_w


def _weighted_pkm_bag(
    bag_in: torch.Tensor, pkm_values: torch.Tensor, bag_w_fp32: torch.Tensor
) -> torch.Tensor:
    if torch.is_grad_enabled() and (pkm_values.requires_grad or bag_w_fp32.requires_grad):
        return _WeightedPKMBagFn.apply(bag_in, pkm_values, bag_w_fp32)
    return _weighted_pkm_bag_forward_impl(bag_in, pkm_values, bag_w_fp32.float())


class ContextualPKM(nn.Module):
    """Strictly Causal RMSNorm-Query Contextual Product-Key Memory (`Lample et al., NeurIPS 2019` [unverified],
    upgraded with per-token sub-query RMSNorm instead of BatchNorm so `causal_max_diff == 0.0`):
      - `n_heads=4`, `k_sub=320` (`Deep-16`, `102,400` slots/layer) or `256` (`Wide-12`, `65,536` slots/layer).
      - Queries shared `model.pkm_values` slice `[pkm_idx * n_slots : (pkm_idx + 1) * n_slots]` with `top_k = 8`,
        accumulates weighted values in FP32 via `_weighted_pkm_bag` (BF16-safe backward), and projects via Muon `w_o`.
    """

    def __init__(self, c: dict, pkm_idx: int):
        super().__init__()
        D = c["hidden"]
        self.pkm_idx = int(pkm_idx)
        self.n_heads = int(c.get("pkm_heads", 4))
        self.k_sub = int(c.get("pkm_k_sub", 128))
        self.n_slots = self.k_sub * self.k_sub
        self.d_q = int(c.get("pkm_d_q", 64))
        self.d_sub = self.d_q // 2
        self.d_v = int(c.get("pkm_d_v", 256))
        self.top_k = int(c.get("pkm_topk", 8))
        self.ln_init = float(c.get("pkm_ln_init", 0.05))
        self.eps = float(c["eps"])

        self.pre_layernorm = nn.Parameter(torch.ones(D))
        self.w_q = nn.Linear(D, self.n_heads * self.d_q, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.n_heads, 2, self.d_sub))
        self.keys = nn.Parameter(torch.empty(self.n_heads, 2, self.k_sub, self.d_sub))
        self.w_o = nn.Linear(self.n_heads * self.d_v, D, bias=False)
        self.post_layernorm = nn.Parameter(torch.full((D,), self.ln_init))

    def forward(self, x: torch.Tensor, pkm_values: torch.Tensor, W_o_leaf=None) -> torch.Tensor:
        N = x.shape[0]
        if N == 0:
            return x
        dt = x.dtype
        H_p, K_s, d_s, top_k = self.n_heads, self.k_sub, self.d_sub, self.top_k
        h = rms_norm(x, self.pre_layernorm, self.eps)
        q = F.linear(h, self.w_q.weight.to(dt)).view(N, H_p, 2, d_s).float()
        q = F.rms_norm(q, (d_s,), eps=self.eps) * self.q_norm.float().unsqueeze(0)

        # Sub-key dot products: `[N, H_p, 2, d_s]` x `[H_p, 2, K_s, d_s]` -> `[N, H_p, 2, K_s]`
        scores = torch.einsum("nhpd,hpkd->nhpk", q, self.keys.float())
        v1, i1 = scores[:, :, 0, :].topk(top_k, dim=-1)
        v2, i2 = scores[:, :, 1, :].topk(top_k, dim=-1)

        # Cartesian `top_k x top_k = 64` candidate grid -> exact global `top_k = 8` per head
        cand_s = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(N, H_p, top_k * top_k)
        cand_i = (i1.unsqueeze(-1) * K_s + i2.unsqueeze(-2)).reshape(N, H_p, top_k * top_k)
        best_s, best_loc = cand_s.topk(top_k, dim=-1)
        best_i = cand_i.gather(-1, best_loc) + (self.pkm_idx * self.n_slots)
        attn_w = F.softmax(best_s, dim=-1)

        bag_in = best_i.reshape(N * H_p, top_k)
        bag_w = attn_w.reshape(N * H_p, top_k)
        mem = _weighted_pkm_bag(bag_in, pkm_values, bag_w)
        mem_cat = mem.view(N, H_p * self.d_v).to(dt).contiguous()

        if W_o_leaf is not None:
            direct_leaf = W_o_leaf.requires_grad
            out = _LinearLeafFn.apply(mem_cat, W_o_leaf, None if direct_leaf else self.w_o.weight, direct_leaf)
        else:
            out = F.linear(mem_cat, self.w_o.weight.to(dt))
        return TK.fused_rms_norm_add(x, out, self.post_layernorm, self.eps)


class HybridBlock(nn.Module):
    """Single layer of `DeltaPKMCopyFormer`:
      `PreNorm(resid + x0 + skip) -> (CopyGAU | GatedDelta) -> [SwiGLUMLP] -> [ContextualPKM]`.
    """

    def __init__(
        self, c: dict, layer_idx: int, mixer_type: str,
        gau_idx: int = -1, gau_win: int = -1, delta_idx: int = -1,
        has_mlp: bool = False, pkm_idx: int = -1,
    ):
        super().__init__()
        D = c["hidden"]
        self.layer_idx = layer_idx
        self.mixer_type = mixer_type
        self.gau_idx = gau_idx
        self.delta_idx = delta_idx
        self.pkm_idx = pkm_idx
        self.eps = float(c["eps"])
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)

        self.resid_scale = nn.Parameter(torch.full((1,), 1.05))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.10))
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
        self.input_layernorm = nn.Parameter(torch.ones(D))

        if mixer_type == "gau":
            self.mixer = CopyGAUMixer(c, layer_idx=layer_idx, gau_idx=gau_idx, window=gau_win)
            self.window = self.mixer.window
        elif mixer_type == "delta":
            self.mixer = GatedDeltaMixer(c, layer_idx=layer_idx, delta_idx=delta_idx)
            self.window = -1
        else:
            raise ValueError(f"Unknown mixer_type={mixer_type!r}")

        self.mlp = SwiGLUMLP(c) if has_mlp else None
        self.pkm = ContextualPKM(c, pkm_idx=pkm_idx) if pkm_idx >= 0 else None

    def forward_eager(
        self, x, x0, skip, pkm_values, cos, sin, doc_keep, log_pos, sink_mask,
        cu_seqlens, max_seqlen: int, n_seqs: int = 1,
    ):
        dt = x.dtype
        if self.mixer_type == "gau":
            m = self.mixer
            u, v, q, k = gau_pre(
                x, x0, skip,
                self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
                m.w_u.weight, m.w_v.weight, m.w_q.weight, m.w_k.weight, m.w_ve.weight,
                m.ve_gate, m.q_norm, m.k_norm,
                m.ss_gain, m.rec_lin, m.rec_log,
                m.holo_logit, m.holo_scale_q, m.holo_scale_k, m.atom_q, m.atom_k, m.k_sink,
                cos, sin, doc_keep, log_pos, sink_mask,
                m.H, m.KV, m.hd, m.r_dim, m.veg_dim,
                m.do_shift, m.use_holo, m.use_lexmix_v, m.eps,
            )
            av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, m.window)
            x = gau_post(
                x, u, av, v, m.diag_beta, m.w_o.weight, m.post_layernorm,
                m.KV, m.G_q, m.g_u, m.hd, m.eps,
                m.w_ctw0, m.b_ctw0, m.w_ctw1, m.b_ctw1, m.s_iso,
            )
        else:
            x_in = x * self.resid_scale.to(dt) + x0 * self.x0_scale.to(dt)
            if skip is not None and self.skip_scale is not None:
                x_in = x_in + skip * self.skip_scale.to(dt)
            h = rms_norm(x_in, self.input_layernorm, self.eps)
            x = self.mixer.forward_from_h(x, h, doc_keep, n_seqs=n_seqs)

        if self.mlp is not None:
            x = self.mlp(x)
        if self.pkm is not None:
            x = self.pkm(x, pkm_values)
        return x


class DeltaPKMCopyFormer(nn.Module):
    """DeltaPKM-CopyFormer (`223.2M` total = `156.1M` active + `67.1M` zero-FLOP Contextual PKM)."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D, L = int(c["vocab"]), int(c["hidden"]), int(c["layers"])
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))

        mixer_types = list(c.get("mixer_types", ("gau",) * L))
        assert len(mixer_types) == L
        gau_windows = list(c.get("gau_windows", (1024, 2048, -1, 2048, 4096, -1, 4096, -1)))
        mlp_set = set(int(x) for x in c.get("mlp_layers", (1, 3, 5, 7, 8, 9, 10, 11)))
        pkm_list = list(int(x) for x in c.get("pkm_layers", (2, 5, 8, 11)))
        pkm_map = {l_idx: p_idx for p_idx, l_idx in enumerate(pkm_list)}

        blocks = []
        g_cnt = 0
        d_cnt = 0
        for i in range(L):
            mt = mixer_types[i]
            if mt == "gau":
                w_val = int(gau_windows[g_cnt % len(gau_windows)])
                if i == L - 1:
                    w_val = -1
                blk = HybridBlock(
                    c, layer_idx=i, mixer_type="gau",
                    gau_idx=g_cnt, gau_win=w_val,
                    has_mlp=(i in mlp_set), pkm_idx=pkm_map.get(i, -1),
                )
                g_cnt += 1
            else:
                blk = HybridBlock(
                    c, layer_idx=i, mixer_type="delta",
                    delta_idx=d_cnt,
                    has_mlp=(i in mlp_set), pkm_idx=pkm_map.get(i, -1),
                )
                d_cnt += 1
            blocks.append(blk)

        self.n_gau = g_cnt
        self.n_delta = d_cnt
        self.n_pkm = len(pkm_list)
        self.layers = nn.ModuleList(blocks)
        assert self.n_gau > 0 and self.layers[0].mixer_type == "gau", "Layer 0 must be CopyGAU (ve_all owner)"

        pkm_slots = int(c.get("pkm_k_sub", 128)) ** 2
        pkm_dv = int(c.get("pkm_d_v", 256))
        if self.n_pkm > 0:
            self.pkm_values = nn.Parameter(torch.empty(self.n_pkm * pkm_slots, pkm_dv))
        else:
            self.register_parameter("pkm_values", None)

        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._ws_dirty = True
        return res

    def disable_compile(self):
        self._compile_disabled = True

    def set_mlp_dropout(self, p: float):
        p_f = max(0.0, float(p))
        self.c["mlp_dropout"] = p_f
        for blk in self.layers:
            if blk.mlp is not None:
                blk.mlp.drop_p = p_f

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            dev = self.embed.weight.device
            D = self.c["hidden"]
            I = self.c["inter"]
            m0 = self.layers[0].mixer
            EKV, EU, EQ = m0.EKV, m0.EU, m0.EQ
            if self._packed_ws is None:
                layer_ws = []
                for blk in self.layers:
                    d_blk = {}
                    if blk.mixer_type == "gau":
                        d_blk["w_uvqk"] = torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev)
                        d_blk["w_o"] = torch.empty((D, EU), dtype=torch.bfloat16, device=dev)
                    else:
                        E = blk.mixer.E
                        d_blk["w_qkvg"] = torch.empty((4 * E, D), dtype=torch.bfloat16, device=dev)
                        d_blk["w_o"] = torch.empty((D, E), dtype=torch.bfloat16, device=dev)
                    if blk.mlp is not None:
                        d_blk["w_gu"] = torch.empty((2 * I, D), dtype=torch.bfloat16, device=dev)
                        d_blk["w_down"] = torch.empty((D, I), dtype=torch.bfloat16, device=dev)
                    if blk.pkm is not None:
                        d_blk["w_pkm_o"] = torch.empty_like(blk.pkm.w_o.weight, dtype=torch.bfloat16, device=dev)
                    layer_ws.append(d_blk)
                gau_ve_params = tuple(blk.mixer.w_ve.weight for blk in self.layers if blk.mixer_type == "gau")
                self._packed_ws = {
                    "w_ve_all": torch.empty((self.n_gau * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": gau_ve_params,
                    "layers": layer_ws,
                    "pkm_values": (
                        torch.empty_like(self.pkm_values, dtype=torch.bfloat16, device=dev)
                        if self.pkm_values is not None else None
                    ),
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            for i, blk in enumerate(self.layers):
                d_blk = ws["layers"][i]
                if blk.mixer_type == "gau":
                    m = blk.mixer
                    g_idx = blk.gau_idx
                    w_ve_all[g_idx * EKV : (g_idx + 1) * EKV].copy_(m.w_ve.weight)
                    w_uvqk = d_blk["w_uvqk"]
                    w_uvqk[:EU].copy_(m.w_u.weight)
                    w_uvqk[EU : EU + EKV].copy_(m.w_v.weight)
                    w_uvqk[EU + EKV : EU + EKV + EQ].copy_(m.w_q.weight)
                    w_uvqk[EU + EKV + EQ :].copy_(m.w_k.weight)
                    d_blk["w_o"].copy_(m.w_o.weight)
                else:
                    m = blk.mixer
                    E = m.E
                    w_qkvg = d_blk["w_qkvg"]
                    w_qkvg[:E].copy_(m.w_q.weight)
                    w_qkvg[E : 2 * E].copy_(m.w_k.weight)
                    w_qkvg[2 * E : 3 * E].copy_(m.w_v.weight)
                    w_qkvg[3 * E :].copy_(m.w_g.weight)
                    d_blk["w_o"].copy_(m.w_o.weight)
                if blk.mlp is not None:
                    w_gu = d_blk["w_gu"]
                    w_gu[:I].copy_(blk.mlp.w_gate.weight)
                    w_gu[I:].copy_(blk.mlp.w_up.weight)
                    d_blk["w_down"].copy_(blk.mlp.w_down.weight)
                if blk.pkm is not None:
                    d_blk["w_pkm_o"].copy_(blk.pkm.w_o.weight)
            if self.pkm_values is not None and ws["pkm_values"] is not None:
                ws["pkm_values"].copy_(self.pkm_values)
            self._ws_dirty = False
            return ws

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = self.c["hidden"]

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        if self.pkm_values is not None:
            pkm_dv = self.pkm_values.shape[1]
            self.pkm_values.copy_(tn(self.pkm_values.shape) / math.sqrt(pkm_dv))

        for blk in self.layers:
            blk.resid_scale.fill_(1.05)
            blk.x0_scale.fill_(0.10)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            blk.input_layernorm.fill_(1.0)

            if blk.mixer_type == "gau":
                m = blk.mixer
                for lin in (m.w_u, m.w_v, m.w_q, m.w_k, m.w_o, m.w_ve):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                m.ve_gate.zero_()
                m.diag_beta.copy_(m._make_beta_init().to(m.diag_beta.device))
                m.q_norm.fill_(1.0)
                m.k_norm.fill_(1.0)
                if m.ss_gain is not None:
                    m.ss_gain.zero_()
                if m.rec_lin is not None:
                    m.rec_lin.zero_()
                    m.rec_log.zero_()
                if m.holo_logit is not None:
                    m.holo_logit.copy_(m._make_holo_logit_init().to(m.holo_logit.device))
                    m.holo_scale_q.fill_(1.0)
                    m.holo_scale_k.fill_(1.0)
                    m.atom_q.copy_(m._make_atom_init().to(m.atom_q.device))
                    m.atom_k.copy_(m._make_atom_init().to(m.atom_k.device))
                if m.use_lexsym_init and m.use_holo:
                    q_sz = m.H // 4
                    wq_v = m.w_q.weight.view(m.H, m.hd, -1)
                    wk_v = m.w_k.weight.view(m.KV, m.hd, -1)
                    wk_v[q_sz:, m.r_dim :, :].copy_(wq_v[q_sz:, m.r_dim :, :])
                if m.k_sink is not None:
                    m.k_sink.zero_()
                if m.w_ctw0 is not None:
                    m.w_ctw0.copy_(
                        (torch.eye(m.H, device=m.w_ctw0.device, dtype=m.w_ctw0.dtype) * m.ctw0_diag_init).reshape(-1)
                    )
                    m.b_ctw0.fill_(m.ctw0_bias_init)
                    m.w_ctw1.zero_()
                    m.b_ctw1.zero_()
                    m.s_iso.fill_(m.s_iso_init)
                m.post_layernorm.fill_(1.0)
            else:
                m = blk.mixer
                for lin in (m.w_q, m.w_k, m.w_v, m.w_g, m.w_o, m.w_bg):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                m.b_beta.zero_()
                m.b_decay.zero_()
                m.a_log.copy_(m._make_a_log_init().to(m.a_log.device))
                m.conv_weight.copy_(m._make_conv_init().to(m.conv_weight.device))
                m.q_scale.fill_(1.0 / math.sqrt(m.hd))
                m.out_norm.fill_(1.0)
                m.post_layernorm.fill_(1.0)

            if blk.mlp is not None:
                for lin in (blk.mlp.w_gate, blk.mlp.w_up, blk.mlp.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp.pre_layernorm.fill_(1.0)
                blk.mlp.post_layernorm.fill_(1.0)

            if blk.pkm is not None:
                p = blk.pkm
                p.pre_layernorm.fill_(1.0)
                p.w_q.weight.copy_(tn(p.w_q.weight.shape) / math.sqrt(p.w_q.weight.shape[1]))
                p.q_norm.fill_(1.0)
                k_raw = tn(p.keys.shape)
                p.keys.copy_(F.normalize(k_raw, p=2.0, dim=-1))
                p.w_o.weight.copy_(tn(p.w_o.weight.shape) / math.sqrt(p.w_o.weight.shape[1]))
                p.post_layernorm.fill_(p.ln_init)

        self._ws_dirty = True

    def _resolve_aux_masks(self, ids_flat, doc_keep, log_pos, sink_local):
        dk_flat = doc_keep.reshape(-1)
        sink_global = ~dk_flat
        if sink_local is None:
            eot_id = int(self.c.get("eot_id", -1))
            sink_local = (sink_global | (ids_flat == eot_id)) if eot_id >= 0 else sink_global
        else:
            sink_local = sink_local.reshape(-1)
        if log_pos is None:
            N = ids_flat.shape[0]
            if N == 0:
                log_pos = torch.zeros(0, dtype=torch.float32, device=ids_flat.device)
            else:
                s_flat = sink_global.clone()
                s_flat[0] = True
                pos_starts = torch.nonzero(s_flat).reshape(-1)
                seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
                pos_ids = torch.arange(N, dtype=torch.long, device=ids_flat.device) - pos_starts[seg_id]
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        else:
            log_pos = log_pos.reshape(-1)
        return dk_flat, log_pos, sink_global, sink_local

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None, n_seqs: int = 1,
        bf16_layer_views=None, w_ve_all_leaf=None, pkm_values_leaf=None,
        stop_before_last_mlp: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        L = len(self.layers)
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(
                not (blk.mixer.do_shift and not blk.mixer.use_holo)
                for blk in self.layers if blk.mixer_type == "gau"
            )
        )
        if use_triton_fast:
            direct_leaf = (bf16_layer_views is not None) and (w_ve_all_leaf is not None)
            if direct_leaf:
                w_ve_all = w_ve_all_leaf
                w_ve_params = ()
                pkm_val = pkm_values_leaf if pkm_values_leaf is not None else (
                    self.pkm_values.to(dt) if self.pkm_values is not None else None
                )
            else:
                if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                    ws = self._refresh_packed_bf16()
                else:
                    ws = self._packed_ws
                w_ve_all = ws["w_ve_all"]
                w_ve_params = ws["w_ve_params"]
                pkm_val = (
                    self.pkm_values.to(dt)
                    if (torch.is_grad_enabled() and self.pkm_values is not None)
                    else ws["pkm_values"]
                )

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            EKV = self.layers[0].mixer.EKV
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            n_enc = L // 2
            skips = []
            x = raw

            for i, blk in enumerate(self.layers):
                sk = skips.pop() if (blk.use_skip and skips) else None
                h = TK.fused_gg_res_mix_norm(
                    x, x0, sk,
                    blk.resid_scale, blk.x0_scale,
                    blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )
                lv = bf16_layer_views[i] if direct_leaf else ws["layers"][i]

                if blk.mixer_type == "gau":
                    m = blk.mixer
                    sk_mask = sink_global if m.window < 0 else sink_loc
                    W_uvqk_l, W_o_l = lv["w_uvqk"], lv["w_o"]
                    proj, q, k, v = TK._GGPreFn.apply(
                        h,
                        ve_all if blk.gau_idx == 0 else None,
                        ve_all_det, dve_box,
                        W_uvqk_l,
                        None if direct_leaf else m.w_u.weight,
                        None if direct_leaf else m.w_v.weight,
                        None if direct_leaf else m.w_q.weight,
                        None if direct_leaf else m.w_k.weight,
                        m.ve_gate, m.q_norm, m.k_norm,
                        m.ss_gain, m.rec_lin, m.rec_log,
                        m.holo_logit, m.holo_scale_q, m.holo_scale_k, m.atom_q, m.atom_k, m.k_sink,
                        holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                        blk.gau_idx, m.H, m.KV, m.g_u, m.r_dim, m.veg_dim,
                        m.use_holo, m.use_lexmix_v, direct_leaf, m.eps,
                    )
                    av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, m.window)
                    x = TK._GGPostOnlyFn.apply(
                        x, proj, av, v, m.diag_beta,
                        m.w_ctw0, m.b_ctw0, m.w_ctw1, m.b_ctw1, m.s_iso,
                        W_o_l, None if direct_leaf else m.w_o.weight,
                        m.post_layernorm,
                        m.H, m.KV, m.g_u, m.use_ctw, direct_leaf, m.eps,
                    )
                else:
                    m = blk.mixer
                    x = m.forward_from_h(
                        x, h, dk_flat, n_seqs=n_seqs,
                        W_qkvg_leaf=lv["w_qkvg"], W_o_leaf=lv["w_o"],
                    )

                if stop_before_last_mlp and i == L - 1:
                    return x

                if blk.mlp is not None:
                    x = blk.mlp(x, W_gu_leaf=lv["w_gu"], W_down_leaf=lv["w_down"])
                if blk.pkm is not None:
                    x = blk.pkm(x, pkm_val, W_o_leaf=lv["w_pkm_o"])

                if i < n_enc:
                    skips.append(x)

            return TK.fused_rms_norm(x, self.norm, self.c["eps"])

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        pkm_val = self.pkm_values.to(dt) if self.pkm_values is not None else None
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if stop_before_last_mlp and i == L - 1:
                if blk.mixer_type == "gau":
                    m = blk.mixer
                    u, v, q, k = gau_pre(
                        x, x0, sk,
                        blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                        m.w_u.weight, m.w_v.weight, m.w_q.weight, m.w_k.weight, m.w_ve.weight,
                        m.ve_gate, m.q_norm, m.k_norm,
                        m.ss_gain, m.rec_lin, m.rec_log,
                        m.holo_logit, m.holo_scale_q, m.holo_scale_k, m.atom_q, m.atom_k, m.k_sink,
                        cos, sin, dk_flat, lp_flat, sk_mask,
                        m.H, m.KV, m.hd, m.r_dim, m.veg_dim,
                        m.do_shift, m.use_holo, m.use_lexmix_v, m.eps,
                    )
                    av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, m.window)
                    x = gau_post(
                        x, u, av, v, m.diag_beta, m.w_o.weight, m.post_layernorm,
                        m.KV, m.G_q, m.g_u, m.hd, m.eps,
                        m.w_ctw0, m.b_ctw0, m.w_ctw1, m.b_ctw1, m.s_iso,
                    )
                else:
                    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
                    if sk is not None and blk.skip_scale is not None:
                        x_in = x_in + sk * blk.skip_scale.to(dt)
                    h = rms_norm(x_in, blk.input_layernorm, blk.eps)
                    x = blk.mixer.forward_from_h(x, h, dk_flat, n_seqs=n_seqs)
                return x
            x = blk.forward_eager(
                x, x0, sk, pkm_val, cos, sin, dk_flat, lp_flat, sk_mask,
                cu_seqlens, max_seqlen, n_seqs=n_seqs,
            )
            if i < n_enc:
                skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])

    def hidden_pre_last_mlp(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None, n_seqs: int = 1,
    ):
        return self.hidden(
            ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
            log_pos=log_pos, sink_local=sink_local, n_seqs=n_seqs,
            stop_before_last_mlp=True,
        )


MHGAU = DeltaPKMCopyFormer


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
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


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    pb = [b""] * vocab_size
    specials_set = set()
    if isinstance(tok, CopyTikTok):
        pb = list(tok.pb[:vocab_size])
        specials_set = set(tok.special_tokens.values())
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
    else:
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
        for tid in range(vocab_size):
            s = tok.id_to_token(tid)
            if s is not None:
                pb[tid] = s.encode("utf-8", errors="ignore")
    if bos_id is not None and 0 <= int(bos_id) < vocab_size:
        specials_set.add(int(bos_id))
    if eos_id is not None and 0 <= int(eos_id) < vocab_size:
        specials_set.add(int(eos_id))
    if eh_id is not None:
        specials_set.add(int(eh_id))
    if eot_id is not None:
        specials_set.add(int(eot_id))

    for tid in range(vocab_size):
        if tid in specials_set:
            has_lt_gt[tid] = True
            continue
        b = pb[tid]
        if not b:
            continue
        if b"<" in b or b">" in b:
            has_lt_gt[tid] = True
        for ch in b:
            if (65 <= ch <= 90) or (97 <= ch <= 122) or ch == 95:
                is_ident[tid] = True
                break
    return {
        "pb": pb,
        "is_ident": is_ident,
        "has_lt_gt": has_lt_gt,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }


def compute_causal_role_and_reset(
    ids_list,
    role_tbl: dict,
    w_think_ident: float = 0.12,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.50,
):
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0
    sub = 0
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        b0 = pb[prev_id]
        tag_win = 10
        tail = b0[-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            prev_id = tid
            continue

        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            if has_lt_gt[tid]:
                tag_win = 10
            else:
                tag_win = max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"<|start_header_id|>assistant<|end_header_id|>") or tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>user<|end_header_id|>") or tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>system<|end_header_id|>") or tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                chk_len = len(b_tok) + 16
                recent = tail[-chk_len:]
                if b"<|im_start|>system" in recent:
                    role = 3
                    sub = 0
                elif b"<|im_start|>assistant" in recent:
                    role = 1
                    sub = 0
                elif b"<|im_start|>user" in recent:
                    role = 2
                    sub = 0
                elif b"<|im_start|>tool" in recent:
                    role = 4
                    sub = 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0
                    is_ctrl = True

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = 1.0
        elif sub == 1:
            w[i] = w_think_ident if ident else 0.0
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = 0.65 if ident else 0.20
        elif role == 2:
            w[i] = 0.75 if ident else 0.30
        else:
            w[i] = 0.65 if ident else 0.25
        prev_id = tid
    return w, reset_on_tgt


def compute_causal_target_weights(ids_list, role_tbl: dict, w_ctx_ident: float = 0.25) -> np.ndarray:
    w, _ = compute_causal_role_and_reset(ids_list, role_tbl)
    return w


def _damped_hyperball_step(W_cur, W0, pn_ref, g, lr: float, decay: float, gn_floor: float = 0.04):
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1 : b + 1]
        has_rst = bool(r_sl.any())
        if has_rst:
            rst_pos = int(np.flatnonzero(r_sl)[-1]) + 1
        else:
            rst_pos = 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
    return sched


def dyn_logits_from_h_static(
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
) -> torch.Tensor:
    T, D = h_static.shape
    dt = h_static.dtype
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(64, int(dyn_cfg.get("chunk", 128)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    active_frob = (head_mode == "frob") and (lr_head > 0.0)

    if (not active_sph and not active_frob) or T <= chunk:
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i : i + 4096] = (h_static[i : i + 4096] @ W_dt.t()).float()
        return out

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    if active_frob:
        decay = float(dyn_cfg.get("decay", 0.05))
        min_w_denom = float(dyn_cfg.get("min_w_denom", 8.0))
        Wh = Wh0.clone()
        pn_Wh = torch.linalg.matrix_norm(Wh0, keepdim=True).clamp(min=1e-8)
        frob_fsh = (head_fisher * 2.236068).clamp(0.40, 2.00) if head_fisher is not None else None
        for a, b, has_rst, rst_pos, _, do_upd in sched:
            m = b - a
            Wh_dt = Wh.to(dt)
            h_c = h_static[a:b]
            logits_c = (h_c @ Wh_dt.t()).float()
            out[a:b] = logits_c
            if b < T:
                if has_rst:
                    Wh.copy_(Wh0)
                if do_upd:
                    tgt_c = ids_1d[a + 1 : b + 1]
                    wc = w_tgt[a + 1 : b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_sum = wc.sum().clamp(min=min_w_denom)
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl.mul_((wc / w_sum)[:, None])
                    g_Wh = torch.mm(dl.to(dt).t(), h_c).float()
                    if frob_fsh is not None:
                        g_Wh.mul_(frob_fsh[:, None])
                    Wh = _damped_hyperball_step(Wh, Wh0, pn_Wh, g_Wh, lr_head, decay)
        return out

    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = Wh0 / r0_head
    W_cur = Wh0.clone()

    use_u = eta_u > 0.0
    use_f = eta_f > 0.0
    use_s = eta_s > 0.0
    delta_u = torch.zeros_like(Wh0) if use_u else None
    delta_f = torch.zeros_like(Wh0) if use_f else None
    delta_s = torch.zeros_like(Wh0) if use_s else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        h_c = h_static[a:b]
        logits_c = (h_c @ W_cur.to(dt).t()).float()
        out[a:b] = logits_c
        if b >= T:
            break

        if has_rst:
            if delta_u is not None:
                delta_u.zero_()
            if delta_f is not None:
                delta_f.zero_()
            if delta_s is not None:
                delta_s.zero_()
            acc_g2.zero_()
            if not do_upd:
                W_cur.copy_(Wh0)
                continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0

        inv_m = 1.0 / float(max(1, m))
        probs_c = torch.softmax(logits_c, dim=-1)
        if abs(gamma_neg - 1.0) > 1e-6:
            probs_c.mul_(gamma_neg)
        if use_conj:
            ct_c = bij_lut.index_select(0, tgt_c)
            has_c = ct_c >= 0
            tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
            conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
            dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
        else:
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        dl.mul_((wc * inv_m)[:, None])

        g_raw = torch.mm(dl.to(dt).t(), h_c).float()
        h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
        g = g_raw / h_rms

        acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
        row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
        u = (g * row_pre[:, None]) * r0_step

        u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
        u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
        u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

        delta_tot = None
        if delta_u is not None:
            delta_u.mul_(max(0.0, 1.0 - dec_u * eff_gate)).add_(u_perp, alpha=-eta_u)
            delta_tot = delta_u.clone()
        if delta_f is not None:
            delta_f.mul_(max(0.0, 1.0 - dec_f * eff_gate)).add_(u_perp, alpha=-eta_f)
            delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
        if delta_s is not None:
            delta_s.mul_(max(0.0, 1.0 - dec_s * eff_gate)).add_(u_perp, alpha=-eta_s)
            delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

        delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
        d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
        delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
        W_new = Wh0 + delta_tot
        W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return out


@torch.no_grad()
def finish_static_last_mlp(model: DeltaPKMCopyFormer, x_pre_mlp: torch.Tensor) -> torch.Tensor:
    blk_last = model.layers[-1]
    eps = float(model.c["eps"])
    if blk_last.mlp is not None:
        if TK._use_triton(x_pre_mlp) and x_pre_mlp.dtype == torch.bfloat16:
            ws = model._refresh_packed_bf16() if (model._ws_dirty or model._packed_ws is None) else model._packed_ws
            lv = ws["layers"][-1]
            x_after = blk_last.mlp(x_pre_mlp, W_gu_leaf=lv["w_gu"], W_down_leaf=lv["w_down"])
        else:
            x_after = blk_last.mlp(x_pre_mlp)
    else:
        x_after = x_pre_mlp
    if blk_last.pkm is not None and model.pkm_values is not None:
        x_after = blk_last.pkm(x_after, model.pkm_values.to(x_after.dtype))
    return TK.fused_rms_norm(x_after, model.norm, eps)


@torch.no_grad()
def dyn_logits_and_h(
    model: DeltaPKMCopyFormer,
    x_pre_mlp: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    h_static_cached: torch.Tensor = None,
):
    """Zero-Stale-KV `Last-SwiGLU + 3TS` Strictly Causal Dynamic Evaluation (`Krause et al. 2018`).

    Returns `(logits: [T, V] float32, h_final: [T, D] dt)` with exact `<eos>` state reset.
    When `lr_mlp == 0`, reuses `h_static_cached` (or runs 1 fast `finish_static_last_mlp` pass).
    """
    T, D = x_pre_mlp.shape
    dt = x_pre_mlp.dtype
    dev = x_pre_mlp.device
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]
    if T == 0:
        return torch.empty((0, V), dtype=torch.float32, device=dev), x_pre_mlp

    enabled = bool(dyn_cfg.get("enabled", False)) if dyn_cfg else False
    chunk = max(64, int(dyn_cfg.get("chunk", 256))) if dyn_cfg else 256
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0)) if dyn_cfg else 0.0
    eta_f = float(dyn_cfg.get("eta_fast", 0.0)) if dyn_cfg else 0.0
    eta_s = float(dyn_cfg.get("eta_slow", 0.0)) if dyn_cfg else 0.0
    lr_head = float(dyn_cfg.get("lr_head", 0.0)) if dyn_cfg else 0.0
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0)) if dyn_cfg else 0.0
    blk_last = model.layers[-1]
    can_mlp_tta = (lr_mlp > 0.0) and (blk_last.mlp is not None) and (blk_last.pkm is None)

    if (not enabled) or (T <= chunk) or ((eta_u + eta_f + eta_s + lr_head + (lr_mlp if can_mlp_tta else 0.0)) <= 0.0):
        h_fin = h_static_cached if h_static_cached is not None else finish_static_last_mlp(model, x_pre_mlp)
        out = torch.empty((T, V), dtype=torch.float32, device=dev)
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i : i + 4096] = (h_fin[i : i + 4096] @ W_dt.t()).float()
        return out, h_fin

    if not can_mlp_tta:
        h_fin = h_static_cached if h_static_cached is not None else finish_static_last_mlp(model, x_pre_mlp)
        out = dyn_logits_from_h_static(
            Wh0, h_fin, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
        )
        return out, h_fin

    eps = float(model.c["eps"])
    mlp = blk_last.mlp
    mlp_decay = float(dyn_cfg.get("mlp_decay", 0.04))
    min_w_denom = float(dyn_cfg.get("min_w_denom", 8.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
    active_sph = (str(dyn_cfg.get("head_mode", "sph_multits")) == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)

    Wg0 = mlp.w_gate.weight.detach().float()
    Wu0 = mlp.w_up.weight.detach().float()
    Wd0 = mlp.w_down.weight.detach().float()
    pn_Wg = torch.linalg.matrix_norm(Wg0, keepdim=True).clamp(min=1e-8)
    pn_Wu = torch.linalg.matrix_norm(Wu0, keepdim=True).clamp(min=1e-8)
    pn_Wd = torch.linalg.matrix_norm(Wd0, keepdim=True).clamp(min=1e-8)
    Wg = Wg0.clone()
    Wu = Wu0.clone()
    Wd = Wd0.clone()
    pre_ln_f = mlp.pre_layernorm.detach().float()
    post_ln_f = mlp.post_layernorm.detach().float()
    final_ln_f = model.norm.detach().float()

    W_cur = Wh0.clone()
    if active_sph:
        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)
    else:
        r0_head = r0_step = w0_unit = delta_u = delta_f = delta_s = acc_g2 = phi_prior = None

    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_final_out = torch.empty((T, D), dtype=dt, device=dev)
    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        x_c_f = x_pre_mlp[a:b].float()
        rstd_pre = torch.rsqrt(x_c_f.square().mean(dim=-1, keepdim=True) + eps)
        h_in = (x_c_f * rstd_pre * pre_ln_f).to(dt)
        gate_f = F.linear(h_in, Wg.to(dt)).float()
        up_f = F.linear(h_in, Wu.to(dt)).float()
        sig_g = torch.sigmoid(gate_f)
        silu_g = gate_f * sig_g
        act_c = (silu_g * up_f).to(dt)
        Wd_dt = Wd.to(dt)
        m_raw_f = F.linear(act_c, Wd_dt).float()
        rstd_post = torch.rsqrt(m_raw_f.square().mean(dim=-1, keepdim=True) + eps)
        u_post = m_raw_f * rstd_post
        x_after_f = x_c_f + u_post * post_ln_f
        rstd_fin = torch.rsqrt(x_after_f.square().mean(dim=-1, keepdim=True) + eps)
        u_fin = x_after_f * rstd_fin
        h_c = (u_fin * final_ln_f).to(dt)
        h_final_out[a:b] = h_c

        W_cur_dt = W_cur.to(dt)
        logits_c = (h_c @ W_cur_dt.t()).float()
        out[a:b] = logits_c
        if b >= T:
            break

        if has_rst:
            Wg.copy_(Wg0)
            Wu.copy_(Wu0)
            Wd.copy_(Wd0)
            if active_sph:
                if delta_u is not None:
                    delta_u.zero_()
                if delta_f is not None:
                    delta_f.zero_()
                if delta_s is not None:
                    delta_s.zero_()
                acc_g2.zero_()
            if not do_upd:
                W_cur.copy_(Wh0)
                continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0

        probs_c = torch.softmax(logits_c, dim=-1)

        # 1. Exact token-wise SwiGLU + PostLN + FinalLN gradient & hyperball step
        dl_mlp = probs_c.clone()
        dl_mlp.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        w_sum_mlp = wc.sum().clamp(min=min_w_denom)
        dl_mlp.mul_((wc / w_sum_mlp)[:, None])
        dh_c = torch.mm(dl_mlp.to(dt), W_cur_dt).float()
        del dl_mlp
        du_fin = dh_c * final_ln_f
        dx_after = rstd_fin * (du_fin - u_fin * (du_fin * u_fin).mean(dim=-1, keepdim=True))
        du_post = dx_after * post_ln_f
        dm_dt = (rstd_post * (du_post - u_post * (du_post * u_post).mean(dim=-1, keepdim=True))).to(dt)
        g_Wd = torch.mm(dm_dt.t(), act_c).float()
        dact = torch.mm(dm_dt, Wd_dt).float()
        dgate = (dact * up_f * sig_g * (1.0 + gate_f * (1.0 - sig_g))).to(dt)
        dup = (dact * silu_g).to(dt)
        g_Wg = torch.mm(dgate.t(), h_in).float()
        g_Wu = torch.mm(dup.t(), h_in).float()
        eff_mlp_dec = mlp_decay * max(0.25, eff_gate)
        Wg = _damped_hyperball_step(Wg, Wg0, pn_Wg, g_Wg, lr_mlp, eff_mlp_dec)
        Wu = _damped_hyperball_step(Wu, Wu0, pn_Wu, g_Wu, lr_mlp, eff_mlp_dec)
        Wd = _damped_hyperball_step(Wd, Wd0, pn_Wd, g_Wd, lr_mlp, eff_mlp_dec)

        # 2. Multi-Rate 3TS Spherical Conjugate step on `lm_head`
        if active_sph:
            inv_m = 1.0 / float(max(1, m))
            if abs(gamma_neg - 1.0) > 1e-6:
                probs_c.mul_(gamma_neg)
            if use_conj:
                ct_c = bij_lut.index_select(0, tgt_c)
                has_c = ct_c >= 0
                tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
                dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
            else:
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl.mul_((wc * inv_m)[:, None])

            g_raw = torch.mm(dl.to(dt).t(), h_c).float()
            h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
            g = g_raw / h_rms

            acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
            row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
            u = (g * row_pre[:, None]) * r0_step

            u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
            u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
            u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

            delta_tot = None
            if delta_u is not None:
                delta_u.mul_(max(0.0, 1.0 - dec_u * eff_gate)).add_(u_perp, alpha=-eta_u)
                delta_tot = delta_u.clone()
            if delta_f is not None:
                delta_f.mul_(max(0.0, 1.0 - dec_f * eff_gate)).add_(u_perp, alpha=-eta_f)
                delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
            if delta_s is not None:
                delta_s.mul_(max(0.0, 1.0 - dec_s * eff_gate)).add_(u_perp, alpha=-eta_s)
                delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

            delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
            d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
            delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
            W_new = Wh0 + delta_tot
            W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return out, h_final_out


class _M:
    """Single-member wrapper with Zero-Stale-KV `Last-SwiGLU + 3TS` DynEval, `SessionPointer`, and `RenderCopy`."""

    def __init__(
        self,
        model: DeltaPKMCopyFormer,
        tok,
        device,
        context: int,
        dyn_cfg=None,
        head_fisher=None,
        pointer=None,
        bonus=None,
    ):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = int(model.c["bos_id"]) if bool(model.c.get("bos_align", False)) else None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(self.context, r_dim, model.c["rope_theta"], device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0}
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        self.pointer = pointer
        self.bonus = bonus
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        tc_e = tok.token_to_id("<tool_call>")
        tc_l = tok.token_to_id("</tool_call>")
        self.tc_enter_id = -999 if tc_e is None else int(tc_e)
        self.tc_leave_id = -999 if tc_l is None else int(tc_l)
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None

    def _apply_pointer_row(self, seq: torch.Tensor, hr: torch.Tensor, out_row: torch.Tensor):
        if self.pointer is None or self.tc_enter_id < 0 or seq.numel() == 0:
            return
        from pointer import call_positions, apply_pointer_inplace
        pos = call_positions(seq, self.tc_enter_id, self.tc_leave_id, self.eot_id, self.eos_id)
        apply_pointer_inplace(self.pointer, seq, hr, out_row, pos, pos_chunk=256)

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids, as_logprob: bool = False, apply_render_bonus: bool = True):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context

        lr_mlp = float(self.dyn_cfg.get("lr_mlp", 0.0))
        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
            + lr_mlp
        )
        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 256))
        )
        if not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, T),
                log_pos=log_pos, sink_local=sink_local, n_seqs=B,
            )
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
            if self.pointer is not None:
                for r in range(B):
                    self._apply_pointer_row(ids[r], h[r * T : (r + 1) * T], out[r * T : (r + 1) * T])
            if as_logprob or (apply_render_bonus and self.bonus is not None):
                for i in range(0, B * T, 4096):
                    out[i : i + 4096] = F.log_softmax(out[i : i + 4096], dim=-1)
            out_3d = out.view(B, T, -1)
            if apply_render_bonus and self.bonus is not None:
                from rendercopy import apply_bonus
                for r in range(B):
                    apply_bonus(ids_cpu[r].tolist(), self.tok, out_3d[r], self.bonus)
            return out_3d

        V = self.model.lm_head.weight.shape[0]
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        use_mlp_tta = (
            lr_mlp > 0.0
            and self.model.layers[-1].mlp is not None
            and self.model.layers[-1].pkm is None
        )
        outs = []
        for r in range(B):
            ids_r_2d = ids[r : r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r = self._rope[0].index_select(0, pos_r)
            sin_r = self._rope[1].index_select(0, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            ids_list_r = ids_cpu[r].tolist()
            w_np, reset_np = compute_causal_role_and_reset(
                ids_list_r, self._role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            if use_mlp_tta:
                x_pre = self.model.hidden_pre_last_mlp(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, n_seqs=1,
                )
                out_r, h_r = dyn_logits_and_h(
                    self.model, x_pre, ids_r_1d, w_tgt, w_np, reset_np,
                    self.head_fisher, self.dyn_cfg, bij_lut=self._bij_lut,
                )
            else:
                h_r = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, n_seqs=1,
                )
                Wh0 = self.model.lm_head.weight.detach().float()
                out_r = dyn_logits_from_h_static(
                    Wh0, h_r, ids_r_1d, w_tgt, w_np, reset_np,
                    self.head_fisher, self.dyn_cfg, bij_lut=self._bij_lut,
                )
            self._apply_pointer_row(ids_r_1d, h_r, out_r)
            if as_logprob or (apply_render_bonus and self.bonus is not None):
                for i in range(0, T, 4096):
                    out_r[i : i + 4096] = F.log_softmax(out_r[i : i + 4096], dim=-1)
            if apply_render_bonus and self.bonus is not None:
                from rendercopy import apply_bonus
                apply_bonus(ids_list_r, self.tok, out_r, self.bonus)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


class _EnsembleM:
    """Spec §6 heterogeneous multi-member probability-space ensemble + shared `<eos>`-safe `RenderCopy`."""

    def __init__(self, members: list, tok, device, context: int, weights=None, bonus=None):
        assert len(members) >= 1
        self.members = members
        self.tok = tok
        self.device = device
        self.context = int(context)
        self.bos_id = members[0].bos_id
        self.bonus = bonus
        if weights is None or len(weights) != len(members):
            w = [1.0 / len(members)] * len(members)
        else:
            s = sum(max(1e-6, float(x)) for x in weights)
            w = [max(1e-6, float(x)) / s for x in weights]
        self.weights = w

    def tokenize(self, text: str):
        return self.members[0].tokenize(text)

    def token_offsets(self, text: str):
        return self.members[0].token_offsets(text)

    def detokenize(self, ids):
        return self.members[0].detokenize(ids)

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        B, T = ids.shape
        assert T <= self.context
        if len(self.members) == 1:
            return self.members[0].logits(ids, as_logprob=(self.bonus is not None), apply_render_bonus=True)

        out = self.members[0].logits(ids, as_logprob=True, apply_render_bonus=False)
        out_2d = out.view(B * T, -1)
        out_2d.add_(math.log(self.weights[0]))
        for m_idx in range(1, len(self.members)):
            lp_m = self.members[m_idx].logits(ids, as_logprob=True, apply_render_bonus=False)
            lp_2d = lp_m.view(B * T, -1)
            lp_2d.add_(math.log(self.weights[m_idx]))
            for s in range(0, B * T, 4096):
                torch.logaddexp(out_2d[s : s + 4096], lp_2d[s : s + 4096], out=out_2d[s : s + 4096])
            del lp_m, lp_2d

        if self.bonus is not None:
            from rendercopy import apply_bonus
            for r in range(B):
                apply_bonus(ids_cpu[r].tolist(), self.tok, out[r], self.bonus)
        return out


def _load_single_member(m_spec: dict, out_dir: str, tok, dev_t: torch.device, context: int, bonus=None) -> _M:
    m_cfg = m_spec["model"]
    model = DeltaPKMCopyFormer(m_cfg).to(dev_t)
    sd = torch.load(os.path.join(out_dir, m_spec["weights"]), map_location=dev_t)
    model.load_state_dict(sd)
    model.eval()
    dyn_cfg = m_spec.get("dyn_eval", {"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0})
    fsh_rel = m_spec.get("head_fisher", "")
    fsh_path = os.path.join(out_dir, fsh_rel) if fsh_rel else ""
    head_fisher = torch.load(fsh_path, map_location=dev_t) if (fsh_path and os.path.isfile(fsh_path)) else None
    ptr = None
    ptr_rel = m_spec.get("pointer", "")
    ptr_path = os.path.join(out_dir, ptr_rel) if ptr_rel else ""
    if ptr_path and os.path.isfile(ptr_path):
        from pointer import SessionPointer
        ptr_sd = torch.load(ptr_path, map_location=dev_t)
        ptr = SessionPointer(
            int(model.c["hidden"]), ptr_sd["canon"], ptr_sd["emissions"], eos_id=int(model.c.get("eos_id", EOS_ID))
        ).to(dev_t)
        ptr.load_state_dict(ptr_sd)
        ptr.eval()
    return _M(
        model, tok, dev_t, context,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=ptr, bonus=bonus,
    )


def load(out_dir, device):
    dev_t = torch.device(device)
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = json.load(f)

    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    bonus = None
    bonus_path = os.path.join(out_dir, cfg.get("bonus_file", "bonus.pt"))
    if os.path.isfile(bonus_path):
        from rendercopy import Bonus
        bonus = Bonus().to(dev_t)
        bonus.load_state_dict(torch.load(bonus_path, map_location=dev_t))
        bonus.eval()

    if "members" in cfg and isinstance(cfg["members"], list) and len(cfg["members"]) >= 1:
        seq_len = int(cfg.get("seq_len", cfg["members"][0]["model"]["seq_len"]))
        members = [
            _load_single_member(
                m_spec, out_dir, tok, dev_t, seq_len,
                bonus=(bonus if len(cfg["members"]) == 1 else None),
            )
            for m_spec in cfg["members"]
        ]
        if len(members) == 1:
            return members[0]
        return _EnsembleM(
            members, tok, dev_t, seq_len,
            weights=cfg.get("ensemble_weights"),
            bonus=bonus,
        )

    single_spec = {
        "model": cfg["model"],
        "weights": "model.pt",
        "dyn_eval": cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0}),
        "head_fisher": "head_fisher.pt",
        "pointer": "pointer.pt",
    }
    return _load_single_member(single_spec, out_dir, tok, dev_t, int(cfg["model"]["seq_len"]), bonus=bonus)

