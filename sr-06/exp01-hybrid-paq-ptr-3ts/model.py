"""Copy-CED-FBT + MyersEdit-PAQ + 1-to-1 Quote-Isolated SnakeCase Homomorphic BPE (`sr-06/exp01`).

Architecture (`MHGAU` = Two-Stage `Copy-CED-FBT` + Co-Trained `PAQGate`):
  - Stage A (`layers=10` SM90 Inter-Layer Fused `Copy-GAU`, `D=512, H=KV=16, hd=64, g_u=2`, U-Net skips):
    runs ONCE per window to extract `h_enc [N, 512]` and global 32K `(K_mem, V_mem)` (`KV_dec=4, hd=64`,
    2 semantic/copy heads + 2 1-lag-shifted NoPE induction heads) + `x_enc`.
  - Stage B (`dec_layers=4` `CEDSwiGLUBlock`, `H=16, KV_dec=4, hd=64, win=1024, inter=2048`):
    Single-softmax Dual-KV FlashAttention-3 (`_FA3DualKVFn`: local SWA + global 32K `K_mem, V_mem` + learnable sink)
    + Sandwich RMSNorm + Asymmetric Clamped SwiGLU (`gate <= 10`, `up in [-10, 10]`).
  - 2-Pass Horizontal `LatentFeedback` (`fbt`, Wang et al. Oct 2026) over Stage B (`prefix_mixin` in training).
  - Co-trained `PAQGate` fusing NVRTC warp-parallel `MyersEdit-PAQ` sparse logit deltas directly into `FusedDenseBF16CE`
    and `dyn_logits_from_h_static`.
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

import paq_kernels as PK
import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001

# 1-to-1 Line+Indent+Quote+SnakeCase Homomorphic BPE (`QUOTE_ISO_HOMO_COPY_BPE_PAT`):
#   1. `\r?\n *\p{N}{1,6}\t` absorbs `cat -n` gutters (`\n   43\t`) into 1 token WITHOUT consuming indentation.
#   2. `(?:\\\\r)?\\\\n|(?:\\r)?\\n` and `\r?\n` + `[\t ]{2,}` isolate newlines from indentation across raw code,
#      `cat -n`, and JSON strings -> 100% 1-to-1 token alignment across all three views!
#   3. `\p{L}+(?:_[A-Za-z0-9]+)*` merges `snake_case` identifiers (`old_str`, `new_str`, `str_replace_editor`).
#   4. ` ?"[,:\}\]]*` isolates unescaped JSON quotes from identifiers/brackets.
QUOTE_ISO_HOMO_COPY_BPE_PAT = (
    r'\r?\n *\p{N}{1,6}\t|'
    r'(?:\\\\r)?\\\\n|(?:\\r)?\\n|(?:\\\\t)+|(?:\\t)+|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+(?:_[A-Za-z0-9]+)*|\p{N}{1,3}|'
    r' ?"[,:\}\]]*| ?[^\s\\"\p{L}\p{N}]+|\\+|\r?\n|[\t ]{2,}|\t+| +|\s+'
)
ISO_HOMO_COPY_BPE_PAT = QUOTE_ISO_HOMO_COPY_BPE_PAT
HOMO_COPY_BPE_PAT = QUOTE_ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = QUOTE_ISO_HOMO_COPY_BPE_PAT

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
    mlp_dim=2048,
    layers=12,
    dec_layers=0,
    dec_kv_heads=4,
    dec_window=1024,
    dec_inter=2048,
    swiglu_limit=10.0,
    fbt_passes=1,
    use_paq=True,
    paq_max_delta=12.0,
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
    use_ssmax=False,
    use_ptr_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, 8192, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}
_FA3_DUAL_OK = {}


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


def _get_fa3_dual_iface(H: int, KV: int, hd: int):
    key = (H, KV, hd)
    if key in _FA3_DUAL_OK:
        return _FA3_DUAL_OK[key]
    mod, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
    if mod is None or not glob_ok:
        _FA3_DUAL_OK[key] = None
        return None
    try:
        iface = mod.flash_attn_interface
        dev = torch.device("cuda", torch.cuda.current_device())
        qp = torch.randn(64, H, hd, device=dev, dtype=torch.bfloat16)
        kp = torch.randn(64, KV, hd, device=dev, dtype=torch.bfloat16)
        vp = torch.randn(64, KV, hd, device=dev, dtype=torch.bfloat16)
        cu = torch.tensor([0, 32, 64], device=dev, dtype=torch.int32)
        sc = hd ** -0.5
        out_a, lse_a, _, _ = iface._flash_attn_forward(
            qp, kp, vp, None, None, None, None, cu, cu, None, None, None, 32, 32,
            None, None, None, None, None, None, None, None, None, sc,
            causal=True, window_size_left=15, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        dq, dk, dv = torch.empty_like(qp), torch.empty_like(kp), torch.empty_like(vp)
        iface._flash_attn_backward(
            torch.ones_like(out_a), qp, kp, vp, out_a, lse_a.contiguous(), cu, cu, None, None, 32, 32,
            dq, dk, dv, sc, True, 15, 0, 0.0, False, 0,
        )
        _FA3_DUAL_OK[key] = iface
    except Exception:
        _FA3_DUAL_OK[key] = None
    return _FA3_DUAL_OK[key]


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
                o = fa3.flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True, window_size=(window, 0)
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, window)
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens, window)


class _FA3DualKVFn(torch.autograd.Function):
    """Exact Single-Softmax Dual-KV FlashAttention-3 (`local SWA k_win,v_win` + `global 32K k_mem,v_mem` + `sink`)."""

    @staticmethod
    def forward(ctx, q, k_win, v_win, k_mem, v_mem, sink, cu, max_seqlen: int, win: int, scale: float):
        iface = _get_fa3_dual_iface(q.shape[1], k_win.shape[1], q.shape[2])
        out_a, lse_a, _, _ = iface._flash_attn_forward(
            q, k_win, v_win, None, None, None, None, cu, cu, None, None, None, max_seqlen, max_seqlen,
            None, None, None, None, None, None, None, None, None, scale,
            causal=True, window_size_left=win - 1, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        out_b, lse_b, _, _ = iface._flash_attn_forward(
            q, k_mem, v_mem, None, None, None, None, cu, cu, None, None, None, max_seqlen, max_seqlen,
            None, None, None, None, None, None, None, None, None, scale,
            causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        sf = sink.float()
        lse_tot = torch.logaddexp(torch.logaddexp(lse_a, lse_b), sf[:, None]).contiguous()
        w_a = torch.exp(lse_a - lse_tot).transpose(0, 1).unsqueeze(-1)
        w_b = torch.exp(lse_b - lse_tot).transpose(0, 1).unsqueeze(-1)
        out = (out_a.float() * w_a + out_b.float() * w_b).to(q.dtype).contiguous()
        ctx.save_for_backward(q, k_win, v_win, k_mem, v_mem, out, lse_tot, sf, cu)
        ctx.max_seqlen = max_seqlen
        ctx.win = win
        ctx.scale = scale
        ctx.sink_dtype = sink.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k_win, v_win, k_mem, v_mem, out, lse_tot, sf, cu = ctx.saved_tensors
        iface = _get_fa3_dual_iface(q.shape[1], k_win.shape[1], q.shape[2])
        dout = dout.contiguous()
        dq_a = torch.empty_like(q)
        dk_w = torch.empty_like(k_win)
        dv_w = torch.empty_like(v_win)
        iface._flash_attn_backward(
            dout, q, k_win, v_win, out, lse_tot, cu, cu, None, None, ctx.max_seqlen, ctx.max_seqlen,
            dq_a, dk_w, dv_w, ctx.scale, True, ctx.win - 1, 0, 0.0, False, 0,
        )
        dq_b = torch.empty_like(q)
        dk_m = torch.empty_like(k_mem)
        dv_m = torch.empty_like(v_mem)
        iface._flash_attn_backward(
            dout, q, k_mem, v_mem, out, lse_tot, cu, cu, None, None, ctx.max_seqlen, ctx.max_seqlen,
            dq_b, dk_m, dv_m, ctx.scale, True, -1, 0, 0.0, False, 0,
        )
        delta = (dout.float() * out.float()).sum(dim=-1).transpose(0, 1)
        dsink = -(torch.exp(sf[:, None] - lse_tot) * delta).sum(dim=-1).to(ctx.sink_dtype)
        return dq_a + dq_b, dk_w, dv_w, dk_m, dv_m, dsink, None, None, None, None


class _FA2DualKVFallback(torch.autograd.Function):
    """Exact Dual-KV FlashAttention-2 fallback on non-SM90 CUDA GPUs."""

    @staticmethod
    def forward(ctx, q, k_win, v_win, k_mem, v_mem, sink, cu, max_seqlen: int, win: int, scale: float):
        out_a, lse_a, rng_a, _, _ = torch.ops.aten._flash_attention_forward(
            q, k_win, v_win, cu, cu, max_seqlen, max_seqlen, 0.0, True, False,
            window_size_left=int(win - 1), window_size_right=0,
        )
        out_b, lse_b, rng_b, _, _ = torch.ops.aten._flash_attention_forward(
            q, k_mem, v_mem, cu, cu, max_seqlen, max_seqlen, 0.0, True, False,
            window_size_left=None, window_size_right=None,
        )
        sf = sink.float()
        if lse_a.shape[0] == q.shape[1]:
            lse_tot = torch.logaddexp(torch.logaddexp(lse_a, lse_b), sf[:, None]).contiguous()
            w_a = torch.exp(lse_a - lse_tot).transpose(0, 1).unsqueeze(-1)
            w_b = torch.exp(lse_b - lse_tot).transpose(0, 1).unsqueeze(-1)
        else:
            lse_tot = torch.logaddexp(torch.logaddexp(lse_a, lse_b), sf[None, :]).contiguous()
            w_a = torch.exp(lse_a - lse_tot).unsqueeze(-1)
            w_b = torch.exp(lse_b - lse_tot).unsqueeze(-1)
        out = (out_a.float() * w_a + out_b.float() * w_b).to(q.dtype).contiguous()
        ctx.save_for_backward(q, k_win, v_win, k_mem, v_mem, out, lse_tot, sf, cu, rng_a, rng_b)
        ctx.max_seqlen = max_seqlen
        ctx.win = int(win - 1)
        ctx.sink_dtype = sink.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k_win, v_win, k_mem, v_mem, out, lse_tot, sf, cu, rng_a, rng_b = ctx.saved_tensors
        dout = dout.contiguous()
        unused = torch.empty(0, device=q.device)
        dq_a, dk_w, dv_w = torch.ops.aten._flash_attention_backward(
            dout, q, k_win, v_win, out, lse_tot, cu, cu, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_a, unused, window_size_left=ctx.win, window_size_right=0,
        )
        dq_b, dk_m, dv_m = torch.ops.aten._flash_attention_backward(
            dout, q, k_mem, v_mem, out, lse_tot, cu, cu, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_b, unused, window_size_left=None, window_size_right=None,
        )
        if lse_tot.shape[0] == q.shape[1]:
            delta = (dout.float() * out.float()).sum(dim=-1).transpose(0, 1)
            dsink = -(torch.exp(sf[:, None] - lse_tot) * delta).sum(dim=-1).to(ctx.sink_dtype)
        else:
            delta = (dout.float() * out.float()).sum(dim=-1)
            dsink = -(torch.exp(sf[None, :] - lse_tot) * delta).sum(dim=0).to(ctx.sink_dtype)
        return dq_a + dq_b, dk_w, dv_w, dk_m, dv_m, dsink, None, None, None, None


def _ced_attn_cpu_ref(q, k_win, v_win, k_mem, v_mem, sink, cu, win: int, scale: float):
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    G = H // k_win.shape[1]
    kw = k_win.repeat_interleave(G, dim=1) if G > 1 else k_win
    vw = v_win.repeat_interleave(G, dim=1) if G > 1 else v_win
    km = k_mem.repeat_interleave(G, dim=1) if G > 1 else k_mem
    vm = v_mem.repeat_interleave(G, dim=1) if G > 1 else v_mem
    outs = []
    cu_l = cu.tolist()
    sf = sink.float().view(1, H, 1)
    for i in range(len(cu_l) - 1):
        a, b = cu_l[i], cu_l[i + 1]
        L = b - a
        if L == 0:
            continue
        qf = q[a:b].float()
        kwf = kw[a:b].float()
        vwf = vw[a:b].float()
        kmf = km[a:b].float()
        vmf = vm[a:b].float()
        idx = torch.arange(L, device=q.device)
        c_mask = idx[None, :] <= idx[:, None]
        w_mask = c_mask & ((idx[:, None] - idx[None, :]) <= (win - 1))
        lw = (torch.einsum("lhd,khd->lhk", qf, kwf) * scale).masked_fill(~w_mask[:, None, :], float("-inf"))
        lc = (torch.einsum("lhd,khd->lhk", qf, kmf) * scale).masked_fill(~c_mask[:, None, :], float("-inf"))
        probs = F.softmax(torch.cat([lw, lc, sf.expand(L, H, 1)], dim=-1), dim=-1)
        yi = torch.einsum("lhk,khd->lhd", probs[..., :L], vwf) + torch.einsum("lhk,khd->lhd", probs[..., L : 2 * L], vmf)
        outs.append(yi.to(q.dtype))
    return torch.cat(outs, dim=0)


def ced_dual_attn(q, k_win, v_win, k_mem, v_mem, sink, cu, max_seqlen: int, win: int, scale: float):
    if q.is_cuda and q.shape[0] > 0:
        if _get_fa3_dual_iface(q.shape[1], k_win.shape[1], q.shape[2]) is not None:
            return _FA3DualKVFn.apply(q, k_win, v_win, k_mem, v_mem, sink, cu, max_seqlen, win, scale)
        return _FA2DualKVFallback.apply(q, k_win, v_win, k_mem, v_mem, sink, cu, max_seqlen, win, scale)
    return _ced_attn_cpu_ref(q, k_win, v_win, k_mem, v_mem, sink, cu, win, scale)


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
    qf: torch.Tensor, kf: torch.Tensor, ve_f: torch.Tensor, dk_flat: torch.Tensor,
    log_pos: torch.Tensor, ss_gain: torch.Tensor,
    holo_logit: torch.Tensor, holo_scale_q: torch.Tensor, holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor, atom_k: torch.Tensor,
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
        q0_hi = q0_hi * (1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1))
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

    yq_list, yk_list = [], []
    for t in range(N):
        if bool(dk[t].item()):
            sqr, sqi = xqr[t] + (ar * sqr - ai * sqi), xqi[t] + (ai * sqr + ar * sqi)
            skr, ski = xkr[t] + (ar * skr - ai * ski), xki[t] + (ai * skr + ar * ski)
        else:
            sqr, sqi, skr, ski = xqr[t], xqi[t], xkr[t], xki[t]
        rsq = torch.rsqrt(((sqr * sqr).sum(-1, keepdim=True) + (sqi * sqi).sum(-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        rsk = torch.rsqrt(((skr * skr).sum(-1, keepdim=True) + (ski * ski).sum(-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        yq_list.append(torch.cat([sqr * rsq, sqi * rsq], dim=-1))
        yk_list.append(torch.cat([skr * rsk, ski * rsk], dim=-1))

    yq = torch.stack(yq_list, dim=0)
    yk = torch.stack(yk_list, dim=0)
    q_hi_out = yq * holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    if has_ss:
        q_hi_out = q_hi_out * (1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1))
    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * holo_scale_k[q_sz:].float().view(1, H_holo, 1), torch.zeros_like(yk))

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
        qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1) if has_holo else (qf * ss_scale)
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
        kf = torch.cat([kf[:, :, :r_dim], torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))], dim=-1)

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
        o = F.linear(torch.stack([g0, g1], dim=2).reshape(N, -1), wo.to(dt))
        return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


def _shared_kv_extract(h_enc, x0, w_kv_mem, mem_k_norm, w_mem_gate, enc_x0_scale, cos, sin, dk_flat, KV_dec: int, hd: int, r_dim: int, eps: float):
    N = h_enc.shape[0]
    dt = h_enc.dtype
    kv_raw = F.linear(h_enc, w_kv_mem.to(dt))
    ekv = KV_dec * hd
    k_raw = kv_raw[:, :ekv].view(N, KV_dec, hd)
    v_mem = kv_raw[:, ekv:].view(N, KV_dec, hd).contiguous()
    kf = F.rms_norm(k_raw.float(), (hd,), eps=eps) * mem_k_norm.float().view(1, KV_dec, hd)
    kf = apply_partial_rope_f32(kf, cos, sin, r_dim)
    if KV_dec >= 2 and r_dim < hd and N > 1:
        half = KV_dec // 2
        k_hi = kf[:, half:, r_dim:]
        v1 = dk_flat.reshape(N).clone()
        v1[0] = False
        k_prev = torch.cat([torch.zeros_like(k_hi[:1]), k_hi[:-1]], dim=0)
        k_sh = torch.where(v1.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf_ind = torch.cat([kf[:, half:, :r_dim], k_sh], dim=-1)
        kf = torch.cat([kf[:, :half, :], kf_ind], dim=1)
    elif KV_dec >= 2 and r_dim < hd and N == 1:
        half = KV_dec // 2
        kf_ind = torch.cat([kf[:, half:, :r_dim], torch.zeros_like(kf[:, half:, r_dim:])], dim=-1)
        kf = torch.cat([kf[:, :half, :], kf_ind], dim=1)
    k_mem = kf.to(dt).contiguous()
    x_enc = h_enc + enc_x0_scale.to(dt) * F.linear(x0, w_mem_gate.to(dt))
    return k_mem, v_mem, x_enc


def _ced_attn_pre(x, attn_norm, w_q, w_kv, q_norm, k_norm, cos, sin, H: int, KV_dec: int, hd: int, r_dim: int, eps: float):
    N = x.shape[0]
    dt = x.dtype
    xf = x.float()
    h_a = (attn_norm.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))).to(dt)
    q_raw = F.linear(h_a, w_q.to(dt)).view(N, H, hd)
    kv_raw = F.linear(h_a, w_kv.to(dt))
    ekv = KV_dec * hd
    k_raw = kv_raw[:, :ekv].view(N, KV_dec, hd)
    v_win = kv_raw[:, ekv:].view(N, KV_dec, hd).contiguous()
    qf = q_raw.float()
    qf = (qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + eps)) * q_norm.float().view(1, H, hd)
    kf = k_raw.float()
    kf = (kf * torch.rsqrt(kf.square().mean(-1, keepdim=True) + eps)) * k_norm.float().view(1, KV_dec, hd)
    q = apply_partial_rope_f32(qf, cos, sin, r_dim).to(dt).contiguous()
    k_win = apply_partial_rope_f32(kf, cos, sin, r_dim).to(dt).contiguous()
    return q, k_win, v_win


def _ced_post_ffn(x, o_attn, w_o, post_attn_norm, ffn_norm, w_gate_up, w_gate, w_up, w_down, post_ffn_norm, inter: int, limit: float, eps: float):
    N = x.shape[0]
    dt = x.dtype
    oa = F.linear(o_attn.view(N, -1), w_o.to(dt)).float()
    x1 = x + (post_attn_norm.float() * (oa * torch.rsqrt(oa.square().mean(-1, keepdim=True) + eps))).to(dt)
    x1f = x1.float()
    h_f = (ffn_norm.float() * (x1f * torch.rsqrt(x1f.square().mean(-1, keepdim=True) + eps))).to(dt)
    if w_gate_up is not None:
        gu = F.linear(h_f, w_gate_up.to(dt))
        gate, up = gu[:, :inter], gu[:, inter:]
    else:
        gate = F.linear(h_f, w_gate.to(dt))
        up = F.linear(h_f, w_up.to(dt))
    act = (F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)).to(dt)
    dn = F.linear(act, w_down.to(dt)).float()
    return x1 + (post_ffn_norm.float() * (dn * torch.rsqrt(dn.square().mean(-1, keepdim=True) + eps))).to(dt)


_PRE, _POST = gau_pre, gau_post
_CED_PRE, _CED_POST = _ced_attn_pre, _ced_post_ffn
_SKV_EXT = _shared_kv_extract


def compile_blocks(has_ced: bool = False, **kw):
    global _PRE, _POST, _CED_PRE, _CED_POST, _SKV_EXT
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
    if has_ced and torch.cuda.is_available():
        ckw = dict(kw)
        ckw.setdefault("dynamic", True)
        _CED_PRE = torch.compile(_ced_attn_pre, **ckw)
        _CED_POST = torch.compile(_ced_post_ffn, **ckw)
        _SKV_EXT = torch.compile(_shared_kv_extract, **ckw)
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


class MHGAULayer(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        assert H % KV == 0 and g_u >= 1 and r_dim % 2 == 0 and 0 <= r_dim <= hd
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        self.H, self.KV, self.G_q, self.g_u, self.hd = H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, c["eps"]
        self.beta_low = float(c.get("diag_beta_low", 0.05))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        sched = c.get("window_schedule")
        if sched:
            w_raw = int(sched[layer_idx % len(sched)])
            self.window = -1 if (w_raw < 0 or layer_idx == c["layers"] - 1) else w_raw
        else:
            pat = c.get("window_pattern", "SSSL").upper()
            is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == c["layers"] - 1)
            self.window = -1 if is_long else int(c.get("short_window", -1))

        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and ((layer_idx % 5) >= 2 or self.window < 0 or self.window >= 4096)
            and (r_dim == 32) and (H == KV) and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and (self.window < 0)
        self.use_recency = bool(c.get("use_recency", False)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", False))
        self.use_ptr_sink = bool(c.get("use_ptr_sink", False))
        self.use_ctw = bool(c.get("use_ctw_isocopy", False)) and (g_u == 2) and (H == KV)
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
        self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        self.skip_scale = nn.Parameter(torch.full((1,), 1.0)) if self.use_skip else None
        self.ss_gain = nn.Parameter(torch.zeros(H)) if self.use_ssmax else None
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
            for nm in ("holo_logit", "holo_scale_q", "holo_scale_k", "atom_q", "atom_k"):
                self.register_parameter(nm, None)
        self.k_sink = nn.Parameter(torch.zeros(EKV)) if self.use_ptr_sink else None
        if self.use_ctw:
            self.w_ctw0 = nn.Parameter((torch.eye(H) * self.ctw0_diag_init).reshape(-1))
            self.b_ctw0 = nn.Parameter(torch.full((H,), self.ctw0_bias_init))
            self.w_ctw1 = nn.Parameter(torch.zeros(H * H))
            self.b_ctw1 = nn.Parameter(torch.zeros(H))
            self.s_iso = nn.Parameter(torch.full((H,), self.s_iso_init))
        else:
            for nm in ("w_ctw0", "b_ctw0", "w_ctw1", "b_ctw1", "s_iso"):
                self.register_parameter(nm, None)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        self.mlp_dim = int(c.get("mlp_dim", 0))
        if self.mlp_dim > 0:
            self.w_gate = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_up = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_down = nn.Linear(self.mlp_dim, D, bias=False)
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)

    def _make_beta_init(self) -> torch.Tensor:
        if self.g_u == 1:
            return torch.full((self.H,), 0.5 * (self.beta_low + self.beta_high), dtype=torch.float32)
        return torch.linspace(self.beta_low, self.beta_high, steps=self.g_u, dtype=torch.float32).repeat(self.H)

    def _make_holo_logit_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        q_sz = self.H // 4
        for q_idx, g_val in enumerate(self.holo_gammas[:3], start=1):
            p = min(max(g_val / 0.90, 1e-4), 1.0 - 1e-4)
            t[q_idx * q_sz : (q_idx + 1) * q_sz] = math.log(p / (1.0 - p))
        return t

    def _make_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        t[self.H // 4 :] = self.atom_init
        return t

    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        u, v, q, k = _PRE(
            x, x0, skip,
            self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        x_mid = _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.mlp_dim > 0:
            h_mlp = rms_norm(x_mid, self.mlp_layernorm, self.eps)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
        return x_mid


class CEDSwiGLUBlock(nn.Module):
    """Context-Encoder-Decoder block: Single-Softmax Dual-KV (`local SWA` + `global 32K K_mem,V_mem` + `sink`) + Clamped SwiGLU."""

    def __init__(self, c: dict, dec_idx: int):
        super().__init__()
        D = int(c["hidden"])
        H = int(c["heads"])
        KV_dec = int(c.get("dec_kv_heads", 4))
        hd = int(c["head_dim"])
        inter = int(c.get("dec_inter", 4 * D))
        assert H % KV_dec == 0
        self.dec_idx = dec_idx
        self.H, self.KV_dec, self.hd, self.inter = H, KV_dec, hd, inter
        self.r_dim = int(c.get("rope_dim", 32))
        self.win = int(c.get("dec_window", 1024))
        self.swiglu_limit = float(c.get("swiglu_limit", 10.0))
        self.eps = float(c["eps"])
        self.scale = hd ** -0.5

        self.w_q = nn.Linear(D, H * hd, bias=False)
        self.w_kv = nn.Linear(D, 2 * KV_dec * hd, bias=False)
        self.w_o = nn.Linear(H * hd, D, bias=False)
        self.w_gate = nn.Linear(D, inter, bias=False)
        self.w_up = nn.Linear(D, inter, bias=False)
        self.w_down = nn.Linear(inter, D, bias=False)

        self.attn_norm = nn.Parameter(torch.ones(D))
        self.post_attn_norm = nn.Parameter(torch.ones(D))
        self.ffn_norm = nn.Parameter(torch.ones(D))
        self.post_ffn_norm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(H * hd))
        self.k_norm = nn.Parameter(torch.ones(KV_dec * hd))
        self.attn_sink = nn.Parameter(torch.zeros(H))

    def forward(self, x, k_mem, v_mem, cos, sin, cu_seqlens, max_seqlen: int, dec_view=None):
        if dec_view is not None:
            w_q, w_kv, w_o, w_gate_up, w_down = dec_view
            w_gate, w_up = None, None
        else:
            w_q, w_kv, w_o, w_down = self.w_q.weight, self.w_kv.weight, self.w_o.weight, self.w_down.weight
            w_gate_up, w_gate, w_up = None, self.w_gate.weight, self.w_up.weight
        q, k_win, v_win = _CED_PRE(
            x, self.attn_norm, w_q, w_kv, self.q_norm, self.k_norm,
            cos, sin, self.H, self.KV_dec, self.hd, self.r_dim, self.eps,
        )
        o_attn = ced_dual_attn(q, k_win, v_win, k_mem, v_mem, self.attn_sink, cu_seqlens, max_seqlen, self.win, self.scale)
        return _CED_POST(
            x, o_attn, w_o, self.post_attn_norm, self.ffn_norm,
            w_gate_up, w_gate, w_up, w_down, self.post_ffn_norm,
            self.inter, self.swiglu_limit, self.eps,
        )


class LatentFeedback(nn.Module):
    """Horizontal Feedback Transformer fusion (`u = RMSNorm_2(W_H h_prev * sigmoid(W_G RMSNorm_1(x_enc)))`, Wang et al. 2026)."""

    def __init__(self, D: int):
        super().__init__()
        self.W_H = nn.Linear(D, D, bias=False)
        self.W_G = nn.Linear(D, D, bias=False)
        self.prev_norm = nn.Parameter(torch.ones(D))
        self.in_norm_1 = nn.Parameter(torch.ones(D))
        self.in_norm_2 = nn.Parameter(torch.ones(D))

    def forward_fuse(self, x_dec_prev, x_enc, fb_mask, eps: float, w_h=None, w_g=None):
        N = x_enc.shape[0]
        dt = x_enc.dtype
        if N <= 1:
            return torch.zeros_like(x_enc)
        wh = self.W_H.weight if w_h is None else w_h
        wg = self.W_G.weight if w_g is None else w_g
        h_n = rms_norm(x_dec_prev, self.prev_norm, eps)
        h_shift = torch.cat([torch.zeros_like(h_n[:1]), h_n[:-1]], dim=0)
        gate = torch.sigmoid(F.linear(rms_norm(x_enc, self.in_norm_1, eps), wg.to(dt)).float())
        val = F.linear(h_shift, wh.to(dt)).float()
        u = rms_norm((val * gate).to(dt), self.in_norm_2, eps)
        return torch.where(fb_mask.view(N, 1), u, torch.zeros_like(u))


def feedback_mask(cu, dk_flat: torch.Tensor, prefix_mixin: bool):
    N = dk_flat.shape[0]
    if N == 0 or not prefix_mixin:
        return dk_flat
    dev = cu.device
    pos = torch.arange(N, device=dev, dtype=torch.int64)
    doc_id = torch.searchsorted(cu[1:].long(), pos, right=True)
    off = pos - cu[doc_id].long()
    lens = (cu[1:] - cu[:-1]).long()
    plain = 1 + (torch.rand(lens.shape[0], device=dev) * lens.float()).floor().long()
    return dk_flat & (off >= plain[doc_id])


class PAQGate(nn.Module):
    """Strictly token-wise context-conditioned gate mapping `(h[N, D], cand_feats[N, 32], cand_valid[N, 4]) -> paq_delta[N, 4]`."""

    def __init__(self, D: int, max_delta: float = 12.0):
        super().__init__()
        self.max_delta = float(max_delta)
        self.w_ctx = nn.Linear(D, 32, bias=True)
        self.fc1 = nn.Linear(64, 64, bias=True)
        self.fc2 = nn.Linear(64, 4, bias=True)
        self.fc_direct = nn.Linear(32, 4, bias=False)

    @torch.no_grad()
    def reset_parameters(self, g: torch.Generator):
        nn.init.trunc_normal_(self.w_ctx.weight, std=1.0 / math.sqrt(self.w_ctx.weight.shape[1]), a=-2.0, b=2.0, generator=g)
        self.w_ctx.bias.zero_()
        nn.init.trunc_normal_(self.fc1.weight, std=1.0 / 8.0, a=-2.0, b=2.0, generator=g)
        self.fc1.bias.zero_()
        self.fc2.weight.zero_()
        self.fc2.bias.zero_()
        self.fc_direct.weight.zero_()
        for k in range(4):
            self.fc_direct.weight[k, k * 8 + 0] = 0.60  # log1p(lcp)
            self.fc_direct.weight[k, k * 8 + 2] = 0.25  # p_wb
            self.fc_direct.weight[k, k * 8 + 5] = 0.80  # myers_tag

    def forward(self, h: torch.Tensor, cand_feats: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        if h.shape[0] == 0:
            return cand_feats.new_zeros((0, 4))
        hf = h.float()
        cf = cand_feats.float()
        ctx = F.silu(F.linear(hf, self.w_ctx.weight.float(), self.w_ctx.bias.float()))
        hid = F.silu(F.linear(torch.cat([ctx, cf], dim=-1), self.fc1.weight.float(), self.fc1.bias.float()))
        raw = F.linear(hid, self.fc2.weight.float(), self.fc2.bias.float()) + F.linear(cf, self.fc_direct.weight.float())
        bounded = self.max_delta * torch.tanh(raw * (1.0 / self.max_delta))
        return torch.where(cand_valid, bounded, torch.zeros_like(bounded))


class MHGAU(nn.Module):
    """Two-Stage `Copy-CED-FBT` Backbone (`Stage A: Copy-GAU` + `Stage B: 2-Pass CED Dual-KV SwiGLU` + `PAQGate`)."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = int(c["vocab"]), int(c["hidden"])
        L_enc = int(c["layers"])
        L_dec = int(c.get("dec_layers", 4))
        KV_dec = int(c.get("dec_kv_heads", 4))
        hd = int(c["head_dim"])

        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(L_enc)])

        self.has_ced = L_dec > 0
        if self.has_ced:
            self.enc_norm = nn.Parameter(torch.ones(D))
            self.w_kv_mem = nn.Linear(D, 2 * KV_dec * hd, bias=False)
            self.mem_k_norm = nn.Parameter(torch.ones(KV_dec * hd))
            self.w_mem_gate = nn.Linear(D, D, bias=False)
            self.enc_x0_scale = nn.Parameter(torch.full((1,), 0.1))
            self.dec_blocks = nn.ModuleList([CEDSwiGLUBlock(c, j) for j in range(L_dec)])
            self.fbt = LatentFeedback(D)
            self.fbt_scale = nn.Parameter(torch.full((1,), 0.25))
            self.fbt_pass1_skip = nn.Parameter(torch.full((1,), 0.25))
        else:
            self.register_parameter("enc_norm", None)
            self.w_kv_mem = None
            self.register_parameter("mem_k_norm", None)
            self.w_mem_gate = None
            self.register_parameter("enc_x0_scale", None)
            self.dec_blocks = nn.ModuleList()
            self.fbt = None
            self.register_parameter("fbt_scale", None)
            self.register_parameter("fbt_pass1_skip", None)

        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.use_paq = bool(c.get("use_paq", True))
        self.paq_gate = PAQGate(D, max_delta=float(c.get("paq_max_delta", 12.0))) if self.use_paq else None
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)

        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            L = len(self.layers)
            if L == 0:
                return None
            if self._packed_ws is None:
                D = self.c["hidden"]
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [
                        torch.empty((2 * blk.mlp_dim, D), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                    "w_down": [
                        torch.empty((D, blk.mlp_dim), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            EKV = self.layers[0].EKV
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                w_uvqk = ws["w_uvqk"][i]
                EU, EQ = blk.EU, blk.EQ
                w_uvqk[:EU].copy_(blk.w_u.weight)
                w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                ws["w_o"][i].copy_(blk.w_o.weight)
                if blk.mlp_dim > 0:
                    w_gu = ws["w_gu"][i]
                    w_gu[: blk.mlp_dim].copy_(blk.w_gate.weight)
                    w_gu[blk.mlp_dim :].copy_(blk.w_up.weight)
                    ws["w_down"][i].copy_(blk.w_down.weight)
            self._ws_dirty = False
            return ws

    def disable_compile(self):
        self._compile_disabled = True

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = self.c["hidden"]
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(dev)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(dev))
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.resid_scale.fill_(1.1)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            if blk.ss_gain is not None:
                blk.ss_gain.zero_()
            if blk.rec_lin is not None:
                blk.rec_lin.zero_()
                blk.rec_log.zero_()
            if blk.holo_logit is not None:
                blk.holo_logit.copy_(blk._make_holo_logit_init().to(dev))
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                blk.atom_q.copy_(blk._make_atom_init().to(dev))
                blk.atom_k.copy_(blk._make_atom_init().to(dev))
            if blk.use_lexsym_init and blk.use_holo:
                q_sz = blk.H // 4
                wq_v = blk.w_q.weight.view(blk.H, blk.hd, -1)
                wk_v = blk.w_k.weight.view(blk.KV, blk.hd, -1)
                wk_v[q_sz:, blk.r_dim:, :].copy_(wq_v[q_sz:, blk.r_dim:, :])
            if blk.k_sink is not None:
                blk.k_sink.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_((torch.eye(blk.H, device=dev, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1))
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(1.0)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(1.0)

        if self.has_ced:
            self.enc_norm.fill_(1.0)
            self.w_kv_mem.weight.copy_(tn(self.w_kv_mem.weight.shape) / math.sqrt(D))
            self.mem_k_norm.fill_(1.0)
            self.w_mem_gate.weight.copy_(tn(self.w_mem_gate.weight.shape) / math.sqrt(D))
            self.enc_x0_scale.fill_(0.1)
            for dblk in self.dec_blocks:
                for lin in (dblk.w_q, dblk.w_kv, dblk.w_o, dblk.w_gate, dblk.w_up, dblk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                dblk.attn_norm.fill_(1.0)
                dblk.post_attn_norm.fill_(1.0)
                dblk.ffn_norm.fill_(1.0)
                dblk.post_ffn_norm.fill_(1.0)
                dblk.q_norm.fill_(1.0)
                dblk.k_norm.fill_(1.0)
                dblk.attn_sink.zero_()
            self.fbt.W_H.weight.copy_(tn(self.fbt.W_H.weight.shape) / math.sqrt(D))
            self.fbt.W_G.weight.copy_(tn(self.fbt.W_G.weight.shape) / math.sqrt(D))
            self.fbt.prev_norm.fill_(1.0)
            self.fbt.in_norm_1.fill_(1.0)
            self.fbt.in_norm_2.fill_(1.0)
            self.fbt_scale.fill_(0.25)
            self.fbt_pass1_skip.fill_(0.25)

        if self.paq_gate is not None:
            g_paq = torch.Generator(device="cpu").manual_seed(seed + 7919)
            self.paq_gate.cpu().reset_parameters(g_paq)
            self.paq_gate.to(dev)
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

    def _encode_stage_a(
        self, raw, dk_flat, lp_flat, sink_global, sink_loc, cos, sin, cu_seqlens, max_seqlen: int,
        bf16_layer_views=None, w_ve_all_leaf=None,
    ):
        L = len(self.layers)
        final_ln = self.enc_norm if self.has_ced else self.norm
        dt = raw.dtype
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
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
                w_ve_params = ws["w_ve_params"]

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            n_enc = L // 2
            skips = []
            x = raw

            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(x, x0, None, b0.resid_scale, b0.x0_scale, None, b0.input_layernorm, b0.eps)

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[i]
                    W_uvqk_l, W_o_l = lv[0], lv[1]
                    W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]
                proj, q, k, v = TK._GGPreFn.apply(
                    h, ve_all if i == 0 else None, ve_all_det, dve_box, W_uvqk_l,
                    None if direct_leaf else blk.w_u.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, x0, None,
                        self._const_one, self._const_zero, None,
                        blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        if nxt.use_skip:
                            if i < n_enc:
                                skip_next, skip_is_self = None, True
                            elif skips:
                                skip_next, skip_is_self = skips.pop(), False
                            else:
                                skip_next, skip_is_self = None, False
                        else:
                            skip_next, skip_is_self = None, False
                        x, h = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm,
                            x0, skip_next,
                            nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt.input_layernorm,
                            skip_is_self, direct_leaf, blk.eps,
                        )
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
                    else:
                        h_enc = TK._SwiGLUPostFinalNormFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm, final_ln,
                            direct_leaf, blk.eps,
                        )
                        return h_enc, x0
                elif i < L - 1:
                    nxt = self.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next, skip_is_self = None, True
                        elif skips:
                            skip_next, skip_is_self = skips.pop(), False
                        else:
                            skip_next, skip_is_self = None, False
                    else:
                        skip_next, skip_is_self = None, False
                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
                else:
                    h_enc = TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, final_ln,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )
                    return h_enc, x0

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        return rms_norm(x, final_ln, self.c["eps"]), x0

    def _run_ced_pass(self, x_in, k_mem, v_mem, cos, sin, cu_seqlens, max_seqlen: int, dec_views=None):
        x = x_in
        for j, dblk in enumerate(self.dec_blocks):
            dv = dec_views[j] if dec_views is not None else None
            x = dblk(x, k_mem, v_mem, cos, sin, cu_seqlens, max_seqlen, dec_view=dv)
        return x

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None, ced_views=None,
        fbt_passes=None, prefix_mixin=None,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        h_enc, x0 = self._encode_stage_a(
            raw, dk_flat, lp_flat, sink_global, sink_loc, cos, sin, cu_seqlens, max_seqlen,
            bf16_layer_views=bf16_layer_views, w_ve_all_leaf=w_ve_all_leaf,
        )
        if not self.has_ced:
            return h_enc

        if ced_views is not None:
            w_kv_mem = ced_views["w_kv_mem"]
            w_mem_gate = ced_views["w_mem_gate"]
            dec_views = ced_views["dec_blocks"]
            w_fbt_h, w_fbt_g = ced_views["w_fbt_h"], ced_views["w_fbt_g"]
        else:
            w_kv_mem = self.w_kv_mem.weight
            w_mem_gate = self.w_mem_gate.weight
            dec_views = None
            w_fbt_h = w_fbt_g = None

        KV_dec = int(self.c.get("dec_kv_heads", 4))
        hd = int(self.c["head_dim"])
        r_dim = int(self.c.get("rope_dim", 32))
        eps = float(self.c["eps"])

        k_mem, v_mem, x_enc = _SKV_EXT(
            h_enc, x0, w_kv_mem, self.mem_k_norm, w_mem_gate, self.enc_x0_scale,
            cos, sin, dk_flat, KV_dec, hd, r_dim, eps,
        )

        n_passes = int(self.c.get("fbt_passes", 2) if fbt_passes is None else fbt_passes)
        x_dec_1 = self._run_ced_pass(x_enc, k_mem, v_mem, cos, sin, cu_seqlens, max_seqlen, dec_views=dec_views)
        if n_passes <= 1 or ids_flat.shape[0] <= 1:
            return rms_norm(x_dec_1, self.norm, eps)

        pm = self.training if prefix_mixin is None else bool(prefix_mixin)
        fb_m = feedback_mask(cu_seqlens, dk_flat, prefix_mixin=pm)
        u_fbt = self.fbt.forward_fuse(x_dec_1, x_enc, fb_m, eps, w_h=w_fbt_h, w_g=w_fbt_g)
        x_in_2 = x_enc + self.fbt_scale.to(dt) * u_fbt
        x_dec_2 = self._run_ced_pass(x_in_2, k_mem, v_mem, cos, sin, cu_seqlens, max_seqlen, dec_views=dec_views)
        x_tot = x_dec_2 + self.fbt_pass1_skip.to(dt) * x_dec_1
        return rms_norm(x_tot, self.norm, eps)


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
        return np.zeros(1, dtype=np.int32), 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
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
    return cu, max_len, pos_ids, ~s_flat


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
    for x in (bos_id, eos_id, eh_id, eot_id):
        if x is not None and 0 <= int(x) < vocab_size:
            specials_set.add(int(x))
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
        "pb": pb, "is_ident": is_ident, "has_lt_gt": has_lt_gt,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }


def compute_causal_role_and_reset(
    ids_list, role_tbl: dict, w_think_ident: float = 0.12, w_tool_ident: float = 0.90, w_tool_other: float = 0.50,
):
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id, eot_id, bos_id, eos_id = role_tbl["eh_id"], role_tbl["eot_id"], role_tbl["bos_id"], role_tbl["eos_id"]
    V = len(pb)

    role = sub = tag_win = 0
    in_hdr = False
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        tag_win = 10
        tail = pb[prev_id][-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = sub = tag_win = 0
                in_hdr = False
                tail = b""
            prev_id = tid
            continue
        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role, sub = 1, 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role, sub = 2, 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role, sub = 3, 0
                else:
                    role, sub = 4, 0
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
                if b"<|im_start|>system" in recent:
                    role, sub = 3, 0
                elif b"<|im_start|>assistant" in recent:
                    role, sub = 1, 0
                elif b"<|im_start|>user" in recent:
                    role, sub = 2, 0
                elif b"<|im_start|>tool" in recent:
                    role, sub = 4, 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub, is_ctrl = 0, True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub, is_ctrl = 0, True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub, is_ctrl = 0, True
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
    W_new = W_base - (lr * pn_ref) * (g / (gn + gn_floor))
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
        rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        sched.append((a, b, has_rst, rst_pos, w_sum / float(max(1, b - a)), w_sum > 1e-6))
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
    cand_ids: torch.Tensor = None,
    paq_delta: torch.Tensor = None,
) -> torch.Tensor:
    """Strictly causal chunked Multi-Rate 3TS Spherical + PAQ-coupled Dynamic Evaluation (`causal_max_diff == 0.0`)."""
    T, D = h_static.shape
    dt = h_static.dtype
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    has_paq = (cand_ids is not None) and (paq_delta is not None)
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
            j = min(T, i + 4096)
            lc = (h_static[i:j] @ W_dt.t()).float()
            if has_paq:
                lc.scatter_add_(1, cand_ids[i:j], paq_delta[i:j].float())
            out[i:j] = lc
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
            h_c = h_static[a:b]
            logits_c = (h_c @ Wh.to(dt).t()).float()
            if has_paq:
                logits_c.scatter_add_(1, cand_ids[a:b], paq_delta[a:b].float())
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

    delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
    delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
    delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        h_c = h_static[a:b]
        logits_c = (h_c @ W_cur.to(dt).t()).float()
        if has_paq:
            logits_c.scatter_add_(1, cand_ids[a:b], paq_delta[a:b].float())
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
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1))
            dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1))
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


class _M:
    """Spec §6 wrapper supporting CopyTikTok + Hybrid Copy-GAU/SwiGLU + MyersEdit-PAQ + SessionPointer + 3TS DynEval."""

    def __init__(self, model: MHGAU, tok, device, context: int, dyn_cfg=None, head_fisher=None, pointer=None):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], self.device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.head_fisher = head_fisher.to(device=self.device, dtype=torch.float32) if head_fisher is not None else None
        self.pointer = pointer
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(tok, V, model.c.get("bos_id", BOS_ID), self.eos_id)
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        tc_en = tok.token_to_id("<tool_call>")
        tc_ex = tok.token_to_id("</tool_call>")
        self._tc_enter_id = -1 if tc_en is None else int(tc_en)
        self._tc_leave_id = -1 if tc_ex is None else int(tc_ex)
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        self._bij_lut = torch.from_numpy(bij_np).to(device=self.device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
        if model.paq_gate is not None:
            self._paq_tbl = PK.build_paq_vocab_tables(tok, V, device=self.device)
            self._paq_ws = PK.PAQWorkspace(context, self.device)
        else:
            self._paq_tbl = None
            self._paq_ws = None

    def _apply_pointer_1d(self, ids_1d: torch.Tensor, h_1d: torch.Tensor, dk_1d: torch.Tensor, out_1d: torch.Tensor):
        if self.pointer is None or self._tc_enter_id < 0 or ids_1d.numel() == 0:
            return out_1d
        from pointer import call_positions
        all_ix = call_positions(ids_1d, self._tc_enter_id, self._tc_leave_id, self.eot_id, doc_keep=dk_1d)
        if all_ix.numel() == 0:
            return out_1d
        state = self.pointer.prepare(ids_1d, h_1d, doc_keep=dk_1d)
        for ix in all_ix.split(256):
            if ix.numel() > 0:
                out_1d[ix] = self.pointer(ids_1d, h_1d, ix, out_1d[ix], state)
        return out_1d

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
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context

        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        if not use_dyn:
            cu, mx, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, mx),
                log_pos=log_pos, sink_local=sink_local, prefix_mixin=False,
            )
            if self.model.paq_gate is not None:
                c_ids, c_val, c_feats = PK.extract_paq_candidates(ids_flat, cu, self._paq_tbl, ws=self._paq_ws)
                p_delta = self.model.paq_gate(h, c_feats, c_val)
            else:
                c_ids = p_delta = None
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                j = min(B * T, i + 4096)
                lc = (h[i:j] @ W.t()).float()
                if c_ids is not None:
                    lc.scatter_add_(1, c_ids[i:j], p_delta[i:j].float())
                out[i:j] = lc
            if self.pointer is not None and T > 0:
                for r in range(B):
                    s0, s1 = r * T, (r + 1) * T
                    self._apply_pointer_1d(ids[r], h[s0:s1], doc_keep[s0:s1], out[s0:s1])
            return out.view(B, T, -1)

        V = self.model.lm_head.weight.shape[0]
        Wh0 = self.model.lm_head.weight.detach().float()
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        outs = []
        for r in range(B):
            ids_r_2d = ids[r : r + 1]
            cu_r, mx_r, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r = self._rope[0].index_select(0, pos_r)
            sin_r = self._rope[1].index_select(0, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            h_static = self.model.hidden(
                ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, mx_r),
                log_pos=lp_r, sink_local=sl_r, prefix_mixin=False,
            )
            if self.model.paq_gate is not None:
                c_ids, c_val, c_feats = PK.extract_paq_candidates(ids_r_1d, cu_r, self._paq_tbl, ws=self._paq_ws)
                p_delta = self.model.paq_gate(h_static, c_feats, c_val)
            else:
                c_ids = p_delta = None
            w_np, reset_np = compute_causal_role_and_reset(
                ids_cpu[r].tolist(), self._role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out_r = dyn_logits_from_h_static(
                Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg,
                bij_lut=self._bij_lut, cand_ids=c_ids, paq_delta=p_delta,
            )
            if self.pointer is not None and T > 0:
                self._apply_pointer_1d(ids_r_1d, h_static, dk_r, out_r)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    if torch.device(device).type == "cuda" and not model._compile_disabled:
        compile_blocks(has_ced=bool(model.has_ced))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None
    ptr_path = os.path.join(out_dir, "pointer.pt")
    pointer = None
    if os.path.isfile(ptr_path):
        from pointer import SessionPointer
        psd = torch.load(ptr_path, map_location=device)
        pointer = SessionPointer(int(model.c["hidden"]), psd["canon"], psd["emissions"]).to(device)
        pointer.load_state_dict(psd)
        pointer.eval()
    return _M(model, tok, device, cfg["model"]["seq_len"], dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer)


