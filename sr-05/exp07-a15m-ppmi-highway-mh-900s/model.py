"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW UGAU (`MHGAU`)
+ `IsoHomoCopyTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Bidirectional/Gutter-Transducer Conjugate Tables + Unified Bijective-Conjugate / Cache-Tilted Multi-Rate 3TS DynEval.

Lane: Infra / throughput (MFU) (`nanotb-16/exp10`).
Builds-on:
  - `nanotb-16/exp09-gen9-sm90-isoctw-ordfhrr-396ce-zero1-2ts` (Gen-9 inter-layer fused trunk, 396-CTA BF16 CE, ZeRO-1 MuonH)
  - `nanotb-13/exp09-holoppmstar-atombridge-lexmix-isoctw-ugau` (Holo-PPM* + AtomBridge + LexMix-V GAU architecture)
  - `nanotb-30/exp04-isohomocopy-transducerce-syncfreetfmtp-conj3tsdyneval` (IsoHomoCopyTikTok, HomoConj-CE, TF-MTP-{2,3}, Conj-3TS DynEval)

Every layer in `MHGAU.layers` is strictly a single GAU-class block (`Spec §4`, `O = W_o(U * (A V))`),
with zero standalone FFN/MLP sublayers and zero external match/copy/cache predictors.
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

import inkling_attn_fused as IAF
import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok:
#   1. `[\r\n]+ *\p{N}{1,6}\t` collapses interior `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens,
#      preventing `\t` from absorbing Python/C/JS indentation spaces while aligning line-to-line RoPE distances.
#   2. Homomorphic RFC-8259 single/double JSON escape & newline+indent isolation (`-4.4%` tool_args tokens vs 32/exp02,
#      `-1.3%` total context tokens vs 30/exp03, `110+` bijective escape-conjugate pairs + `670+` gutter tokens).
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
    "<root>/marin_store_big/synth_analysis/<private>/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    mlp_dim=2048,
    layers=12,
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
    num_passes=1,
    eval_num_passes=0,
    loop_start=3,
    loop_end=9,
    msg_block_size=2,
    msg_gate_rank=64,
    loop_ckpt_min_toks=65536,
    use_rel_lag=True,
    d_rel=16,
    rel_extent=1024,
    rel_proj_init_std=0.0,
    rel_lag_global=False,
    use_virt_sink=False,
    virt_sink_bias_init=-4.0,
    mlp_first=False,
    emb_eps=-1.0,
    x_init_norm=0,
    post_ln_scale=0.0,
    ppmi_rank_div=4,
    ppmi_col_offset_div=4,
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
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:      # "\\" -> "\\\\"
            out.extend(b"\\\\")
        elif ch == 34:    # '"' -> '\\"'
            out.extend(b'\\"')
        elif ch == 10:    # "\n" -> "\\n"
            out.extend(b"\\n")
        elif ch == 13:    # "\r" -> "\\r"
            out.extend(b"\\r")
        elif ch == 9:     # "\t" -> "\\t"
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs FST-inspired conjugate & canonicalization tables over `CopyTikTok` (`Mohri 2002` / `Knight & Graehl 1998`
    [unverified — offline recall]):
      - `phi_train[V]` (`int64`): SMEM HomoConj-CE auxiliary target (`-1` if none):
          * primary bidirectional RFC-8259 escape pairs (`raw <-> single-escaped`),
          * secondary double-escaped -> single-escaped (`\\\\n -> \\n`, `\\" -> \"`),
          * asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup (excluding many-to-one
        `cat -n` gutters so `w_{\\n}` never receives multi-row drift) for causal Dynamic Evaluation.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`)
        for `ToolArgsTokenTagger` prequential `args_copy` & IDF-gated hindsight `copy_src`.
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    # Pass 1: find all single-token RFC-8259 escape edges `u -> esc(u)`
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

    # Separate primary (`raw -> single-escaped`) from secondary (`single-escaped -> double-escaped`)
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

    # Pass 2: asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`, canonical `-> \n`)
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
    """Zero-overhead guard ensuring dout reaching FlashAttention-3 C++ backward always has stride(-1) == 1."""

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


def rms_norm_unweighted(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def _msg_mix_and_gate_fn(
    h: torch.Tensor,
    prev_states: torch.Tensor,
    q_vec: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Inkling-2-Mini cross-pass MessageAttentionResidual + rank-r MessageGate (`sr-05 #8af7ac7`).
    Computes `m = sum_k softmax_k(<q_vec, prev_states[k]>) prev_states[k]` lazily per sublayer (`sr-55 #0c3e47b`)
    and gates pre-normed `h` with `nm * ln_w` in the layer's exact post-RMSNorm coordinate basis.
    """
    dt = h.dtype
    D = h.shape[-1]
    logits = torch.einsum("d,knd->kn", q_vec.float() * (D ** -0.5), prev_states.float())
    probs = F.softmax(logits, dim=0).to(dt)
    m = torch.einsum("kn,knd->nd", probs, prev_states)
    nh = F.rms_norm(h.float(), (D,), eps=eps).to(dt)
    nm = F.rms_norm(m.float(), (D,), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return ((1.0 - fg) * h.float() + mg * (nm.float() * ln_w.float())).to(dt).contiguous()


class MessageGate(nn.Module):
    """Low-rank cross-pass forget/inject gate (`inkling_2_mini` `MessageGate`) with checkpointed intermediates."""

    def __init__(self, hidden_size: int, gate_rank: int):
        super().__init__()
        self.down_proj = nn.Linear(2 * hidden_size, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden_size, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden_size, bias=False)

    def forward(
        self, h: torch.Tensor, prev_states: torch.Tensor, q_vec: torch.Tensor, ln_w: torch.Tensor, eps: float
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and (
            h.requires_grad or prev_states.requires_grad or q_vec.requires_grad or self.down_proj.weight.requires_grad
        ):
            return torch.utils.checkpoint.checkpoint(
                _msg_mix_and_gate_fn,
                h, prev_states, q_vec,
                self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight,
                ln_w, eps,
                use_reentrant=False,
            )
        return _msg_mix_and_gate_fn(
            h, prev_states, q_vec,
            self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight,
            ln_w, eps,
        )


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
    """Exact eager/CPU reference for Spectral Negacyclic Holo-PPM* + AtomBridge."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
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

    # Exact O(log N) Hillis-Steele associative complex scan: s[t] = x[t] + (dk[t] ? a * s[t-1] : 0)
    dk_v = dk.clone()
    dk_v[0] = False
    dk_f = dk_v.to(torch.float32).view(N, 1, 1)
    ar_t = ar.unsqueeze(0) * dk_f
    ai_t = ai.unsqueeze(0) * dk_f
    sr = torch.cat([xqr, xkr], dim=1)  # [N, 2 * H_holo, 16]
    si = torch.cat([xqi, xki], dim=1)
    ar_s = ar_t.repeat(1, 2, 1)
    ai_s = ai_t.repeat(1, 2, 1)
    d = 1
    while d < N:
        pr, pi = sr[:-d], si[:-d]
        mr, mi = ar_s[d:], ai_s[d:]
        sr = torch.cat([sr[:d], sr[d:] + (mr * pr - mi * pi)], dim=0)
        si = torch.cat([si[:d], si[d:] + (mr * pi + mi * pr)], dim=0)
        if (d << 1) < N:
            pr_a, pi_a = ar_s[:-d], ai_s[:-d]
            ar_s = torch.cat([ar_s[:d], mr * pr_a - mi * pi_a], dim=0)
            ai_s = torch.cat([ai_s[:d], mr * pi_a + mi * pr_a], dim=0)
        d <<= 1
    sqr, skr = sr[:, :H_holo], sr[:, H_holo:]
    sqi, ski = si[:, :H_holo], si[:, H_holo:]
    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)  # [N, H_holo, 32]
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)  # [N, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K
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
    gau_msg_gate=None, prev_states=None, q_gau=None,
):
    """Exact eager/CPU fallback pre-attention GAU projection (HoloPPM*-AtomBridge-LexMix-IsoCTW)."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)
    if gau_msg_gate is not None and prev_states is not None and q_gau is not None:
        h = gau_msg_gate(h, prev_states, q_gau, ln, eps)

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
    return u, v, q_out, k_out, h


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    """Inkling-2-Mini smooth L2 norm clip (`2 * sqrt(d_rel)`) preventing relative-lag logit explosions."""
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def gau_post(
    x, u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU fallback post-attention GAU readout with Additive Isotropic CTW Bypass (`IsoCTW`)."""
    N = x.shape[0]
    dt = x.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)  # [N, H]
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


_PRE, _POST = gau_pre, gau_post


def compile_blocks(**kw):
    """No-op (`KNOWN_FAILURES.md`: never `torch.compile` variable-length `N` trunk ops; SM90 uses Triton+FA3)."""
    return


class MHGAULayer(nn.Module):
    """Single GAU-class block jointly performing attention, copy/induction, and 4x gated FFN: O = W_o(U * (A V))."""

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
        self.beta_low = float(c.get("diag_beta_low", 0.20))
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
            and ((layer_idx % 6) >= 2 or self.window < 0 or self.window >= 4096)
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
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
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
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
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        self.mlp_dim = int(c.get("mlp_dim", 0))
        self.mlp_first = bool(c.get("mlp_first", False)) and (self.mlp_dim > 0)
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

        num_passes = int(c.get("num_passes", 1))
        loop_start = int(c.get("loop_start", c["layers"] // 4))
        loop_end = int(c.get("loop_end", c["layers"] - c["layers"] // 4))
        self.in_loop_core = (num_passes > 1) and (loop_start <= layer_idx < loop_end)
        if self.in_loop_core:
            gate_rank = max(8, int(c.get("msg_gate_rank", max(8, D // 16))))
            self.gau_msg_gate = MessageGate(D, gate_rank)
            self.mlp_msg_gate = MessageGate(D, gate_rank) if self.mlp_dim > 0 else None
        else:
            self.gau_msg_gate = None
            self.mlp_msg_gate = None

        rel_on = bool(c.get("use_rel_lag", False))
        sink_on = bool(c.get("use_virt_sink", False))
        allow_layer = (self.window > 0) or bool(c.get("rel_lag_global", False))
        self.has_inkling_attn = (rel_on or sink_on) and allow_layer
        self.use_rel_lag = rel_on and allow_layer
        self.use_virt_sink = sink_on and allow_layer
        self.d_rel = int(c.get("d_rel", 16))
        self.rel_ext = int(c.get("rel_extent", 1024))
        self.rel_clip = 2.0 * math.sqrt(float(self.d_rel))
        self.rel_proj_init_std = float(c.get("rel_proj_init_std", 0.0))
        self.virt_sink_bias_init = float(c.get("virt_sink_bias_init", -4.0))
        if self.use_rel_lag:
            self.rel_linear = nn.Linear(D, H * self.d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * self.d_rel))
            self.rel_proj = nn.Linear(self.d_rel, self.rel_ext, bias=False)
        else:
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None
        if self.use_virt_sink:
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.sink_bias = nn.Parameter(torch.full((H,), self.virt_sink_bias_init))
        else:
            self.sink_proj = None
            self.register_parameter("sink_bias", None)

    def _inkling_attn(self, h_in, q, k, v, cu_seqlens, doc_start=None, doc_end=None, bounds_cache=None):
        N = q.shape[0]
        dt = h_in.dtype
        if self.use_rel_lag:
            rel_raw = F.linear(h_in, self.rel_linear.weight.to(dt)).view(N, self.H, self.d_rel)
            rel_states = scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip)
            rel_proj_w = self.rel_proj.weight
        else:
            rel_states = q.new_zeros((N, self.H, self.d_rel))
            rel_proj_w = q.new_zeros((self.rel_ext, self.d_rel), dtype=torch.float32)

        if self.use_virt_sink:
            sinks = F.linear(h_in, self.sink_proj.weight.to(dt)).float() + self.sink_bias.float()
        else:
            sinks = q.new_full((N, self.H), -1e30, dtype=torch.float32)

        is_sliding = self.window > 0
        # Inclusive window parity: `gau_varlen_attn` uses `0 <= m - n <= window`, whereas `InklingAttnFused` uses `dist < WINDOW`.
        eff_win = (self.window + 1) if is_sliding else 0

        use_triton_ink = IAF._HAS_TRITON and (q.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1")
        if use_triton_ink:
            if doc_start is None or doc_end is None:
                doc_start, doc_end = IAF.build_doc_spans(cu_seqlens, N)
            if bounds_cache is not None:
                key = (is_sliding, eff_win)
                cb = bounds_cache.get(key)
                if cb is None:
                    BM, BN, _, _ = IAF.InklingAttnFused.FWD_TILE
                    DQ_BM, DQ_BN, _, _ = IAF.InklingAttnFused.BWD_DQ_TILE
                    DKV_BM, DKV_BN, _, _ = IAF.InklingAttnFused.BWD_DKV_TILE
                    kv_lo_fwd, _ = IAF.block_bounds(doc_start, doc_end, N, is_sliding, eff_win, BM, BN)
                    kv_lo_bwd, _ = IAF.block_bounds(doc_start, doc_end, N, is_sliding, eff_win, DQ_BM, DQ_BN)
                    _, q_hi_bwd = IAF.block_bounds(doc_start, doc_end, N, is_sliding, eff_win, DKV_BM, DKV_BN)
                    cb = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd)
                    bounds_cache[key] = cb
            else:
                cb = None
            return IAF.InklingAttnFused.apply(
                q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, eff_win, self.rel_ext, cb
            )
        return IAF.inkling_attn_eager_varlen(
            q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, eff_win, self.rel_ext
        )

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

    def forward(
        self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int,
        prev_states=None, q_pair=None, doc_start=None, doc_end=None, bounds_cache=None,
    ):
        q_gau = q_pair[0] if q_pair is not None else None
        q_mlp = q_pair[1] if q_pair is not None else None
        if self.mlp_first:
            h_mlp = rms_norm(x, self.mlp_layernorm, self.eps)
            if self.mlp_msg_gate is not None and prev_states is not None and q_mlp is not None:
                h_mlp = self.mlp_msg_gate(h_mlp, prev_states, q_mlp, self.mlp_layernorm, self.eps)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            x_pre = x + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
            u, v, q, k, h_in = _PRE(
                x_pre, x0, skip,
                self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
                self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
                self.ve_gate, self.q_norm, self.k_norm,
                self.ss_gain, self.rec_lin, self.rec_log,
                self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
                cos, sin, doc_keep, log_pos, sink_mask,
                self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
                self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
                self.gau_msg_gate, prev_states, q_gau,
            )
            if self.has_inkling_attn:
                av = self._inkling_attn(h_in, q, k, v, cu_seqlens, doc_start=doc_start, doc_end=doc_end, bounds_cache=bounds_cache)
            else:
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
            return _POST(
                x_pre, u, av, v, self.diag_beta, self.w_o.weight,
                self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
                self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
            )
        u, v, q, k, h_in = _PRE(
            x, x0, skip,
            self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
            self.gau_msg_gate, prev_states, q_gau,
        )
        if self.has_inkling_attn:
            av = self._inkling_attn(h_in, q, k, v, cu_seqlens, doc_start=doc_start, doc_end=doc_end, bounds_cache=bounds_cache)
        else:
            av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        x_mid = _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.mlp_dim > 0:
            h_mlp = rms_norm(x_mid, self.mlp_layernorm, self.eps)
            if self.mlp_msg_gate is not None and prev_states is not None and q_mlp is not None:
                h_mlp = self.mlp_msg_gate(h_mlp, prev_states, q_mlp, self.mlp_layernorm, self.eps)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
        return x_mid


class MHGAU(nn.Module):
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW Hybrid Copy-GAU+SwiGLU
    with Inkling-2-Mini `Prelude–Core(xP)–Coda` weight-shared restart loop + `MessageGate` (`sr-05 #8af7ac7`).
    """

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        L = int(c["layers"])
        self.num_passes = max(1, int(c.get("num_passes", 1)))
        self.loop_start = int(c.get("loop_start", L // 4))
        self.loop_end = int(c.get("loop_end", L - L // 4))
        self.msg_block_size = max(1, int(c.get("msg_block_size", 2)))
        if self.num_passes > 1 and bool(c.get("unet_skips", True)):
            assert 0 < self.loop_start <= (L // 2) <= self.loop_end < L and (
                self.loop_start + self.loop_end == 2 * (L // 2)
            ), f"Symmetric U-Net skip conservation requires loop_start + loop_end == 2*(L//2), got ({self.loop_start}, {self.loop_end}) for L={L}"

        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(L)])
        if self.num_passes > 1 and 0 < self.loop_start < self.loop_end < L:
            self.message_queries = nn.Parameter(torch.zeros(self.loop_end - self.loop_start, 2, D))
        else:
            self.register_parameter("message_queries", None)
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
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
            if self._packed_ws is None:
                D = self.c["hidden"]
                L = len(self.layers)
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                D_ff = self.layers[0].mlp_dim
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [
                        torch.empty((2 * D_ff, D), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                    "w_down": [
                        torch.empty((D, D_ff), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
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
                    w_gu[:blk.mlp_dim].copy_(blk.w_gate.weight)
                    w_gu[blk.mlp_dim:].copy_(blk.w_up.weight)
                    ws["w_down"][i].copy_(blk.w_down.weight)
            self._ws_dirty = False
            return ws

    def disable_compile(self):
        self._compile_disabled = True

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

        post_ln_scale = float(self.c.get("post_ln_scale", 0.0))
        if post_ln_scale > 0.0 and len(self.layers) > 0:
            P_init = max(1, int(self.c.get("num_passes", 1)))
            ls_init, le_init = self.loop_start, self.loop_end
            use_loop_init = (
                (P_init > 1)
                and (0 < ls_init < le_init < len(self.layers))
                and (self.message_queries is not None)
            )
            n_sub = 0
            for idx_b, b_sub in enumerate(self.layers):
                mult = P_init if (use_loop_init and ls_init <= idx_b < le_init) else 1
                n_sub += mult * (1 + (1 if b_sub.mlp_dim > 0 else 0))
            post_ln_init = post_ln_scale / math.sqrt(max(1, n_sub))
        else:
            post_ln_init = 1.0

        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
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
            if blk.k_sink is not None:
                blk.k_sink.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_(
                    (torch.eye(blk.H, device=blk.w_ctw0.device, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1)
                )
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(post_ln_init)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(post_ln_init)
        for blk in self.layers:
            if blk.use_rel_lag:
                blk.rel_linear.weight.copy_(tn(blk.rel_linear.weight.shape) / math.sqrt(blk.rel_linear.weight.shape[1]))
                blk.rel_scale.fill_(1.0)
                if blk.rel_proj_init_std > 0.0:
                    blk.rel_proj.weight.copy_(tn(blk.rel_proj.weight.shape) * blk.rel_proj_init_std)
                else:
                    blk.rel_proj.weight.zero_()
            if blk.use_virt_sink:
                blk.sink_proj.weight.zero_()
                blk.sink_bias.fill_(blk.virt_sink_bias_init)
        if self.message_queries is not None:
            self.message_queries.zero_()
        for blk in self.layers:
            for mg in (blk.gau_msg_gate, blk.mlp_msg_gate):
                if mg is not None:
                    for lin in (mg.down_proj, mg.forget_gate_proj, mg.message_gate_proj):
                        lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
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

    def _build_x_init(self, raw: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        mode = int(self.c.get("x_init_norm", 0))
        if mode == 1:
            return x0
        if mode == 2:
            D = raw.shape[-1]
            c0 = max(0, min(D, D // max(1, int(self.c.get("ppmi_col_offset_div", 4)))))
            c1 = max(c0, min(D, c0 + max(1, D // max(1, int(self.c.get("ppmi_rank_div", 4))))))
            if c0 < c1:
                parts = []
                if c0 > 0:
                    parts.append(raw[:, :c0])
                parts.append(x0[:, c0:c1])
                if c1 < D:
                    parts.append(raw[:, c1:])
                return torch.cat(parts, dim=-1) if len(parts) > 1 else x0
        return raw

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
        return_mid: bool = False,
        num_passes: int = None,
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
        mid_idx = max(0, L // 2 - 1)
        h_mid = None
        if num_passes is None:
            eval_p = int(self.c.get("eval_num_passes", 0))
            P = eval_p if (not self.training and eval_p > 0) else self.num_passes
        else:
            P = max(1, int(num_passes))
        loop_start, loop_end = self.loop_start, self.loop_end
        use_loop = (P > 1) and (0 < loop_start < loop_end < L) and (self.message_queries is not None)
        any_inkling_triton = (
            any(blk.has_inkling_attn for blk in self.layers)
            and IAF._HAS_TRITON
            and (raw.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1")
        )
        if any_inkling_triton:
            ink_doc_start, ink_doc_end = IAF.build_doc_spans(cu_seqlens, raw.shape[0])
            ink_bounds_cache = {}
        else:
            ink_doc_start, ink_doc_end, ink_bounds_cache = None, None, None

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
            emb_eps = float(self.c.get("emb_eps", -1.0))
            if emb_eps <= 0.0:
                emb_eps = float(self.c["eps"])
            x0 = TK.fused_rms_norm(raw, self.emb_norm, emb_eps)
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            n_enc = L // 2

            def _visit_triton_layer(i, nxt_idx, x_in, h_in, skips_cur, ve_track, dve_box_cur, prev_states=None, q_gau=None, q_mlp=None):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[i]
                    W_uvqk_l, W_o_l = lv[0], lv[1]
                    W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

                if blk.mlp_first:
                    h_mlp = h_in
                    if prev_states is not None and blk.mlp_msg_gate is not None and q_mlp is not None:
                        h_mlp = blk.mlp_msg_gate(h_mlp, prev_states, q_mlp, blk.mlp_layernorm, blk.eps)
                    skip_cur = skips_cur.pop() if (blk.use_skip and skips_cur) else None
                    x_pre, h_gau = TK._SwiGLUPostPreFusedFn.apply(
                        x_in, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm,
                        x0, skip_cur,
                        blk.resid_scale, blk.x0_scale, blk.skip_scale if skip_cur is not None else None,
                        blk.input_layernorm,
                        False, direct_leaf, blk.eps,
                    )
                    if prev_states is not None and blk.gau_msg_gate is not None and q_gau is not None:
                        h_gau = blk.gau_msg_gate(h_gau, prev_states, q_gau, blk.input_layernorm, blk.eps)
                    proj, q, k, v = TK._GGPreFn.apply(
                        h_gau,
                        ve_track,
                        ve_all_det, dve_box_cur,
                        W_uvqk_l,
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
                    if blk.has_inkling_attn:
                        av = blk._inkling_attn(
                            h_gau, q, k, v, cu_seqlens,
                            doc_start=ink_doc_start, doc_end=ink_doc_end, bounds_cache=ink_bounds_cache,
                        )
                    else:
                        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                    if nxt_idx < L:
                        nxt = self.layers[nxt_idx]
                        nxt_ln = nxt.mlp_layernorm if nxt.mlp_first else nxt.input_layernorm
                        if nxt.mlp_first:
                            rs_nxt, xs_nxt, ss_nxt = self._const_one, self._const_zero, None
                            skip_next, skip_is_self = None, False
                        else:
                            if nxt.use_skip:
                                if i < n_enc:
                                    skip_next, skip_is_self = None, True
                                elif skips_cur:
                                    skip_next, skip_is_self = skips_cur.pop(), False
                                else:
                                    skip_next, skip_is_self = None, False
                            else:
                                skip_next, skip_is_self = None, False
                            rs_nxt = nxt.resid_scale
                            xs_nxt = nxt.x0_scale
                            ss_nxt = nxt.skip_scale if (skip_is_self or skip_next is not None) else None
                        x_out, h_out = TK._GGPostPreFusedFn.apply(
                            x_pre, proj, av, v, blk.diag_beta,
                            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                            W_o_l, None if direct_leaf else blk.w_o.weight,
                            blk.post_gau_layernorm,
                            x0, skip_next,
                            rs_nxt, xs_nxt, ss_nxt,
                            nxt_ln,
                            blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                        )
                        if i < n_enc and (nxt.mlp_first or not skip_is_self):
                            skips_cur.append(x_out)
                        return x_out, h_out
                    h_final_out = TK._GGPostFinalNormFn.apply(
                        x_pre, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )
                    return h_final_out, None

                if prev_states is not None and blk.gau_msg_gate is not None and q_gau is not None:
                    h_in = blk.gau_msg_gate(h_in, prev_states, q_gau, blk.input_layernorm, blk.eps)

                proj, q, k, v = TK._GGPreFn.apply(
                    h_in,
                    ve_track,
                    ve_all_det, dve_box_cur,
                    W_uvqk_l,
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
                if blk.has_inkling_attn:
                    av = blk._inkling_attn(
                        h_in, q, k, v, cu_seqlens,
                        doc_start=ink_doc_start, doc_end=ink_doc_end, bounds_cache=ink_bounds_cache,
                    )
                else:
                    av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)

                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x_in, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if prev_states is not None and blk.mlp_msg_gate is not None and q_mlp is not None:
                        h_mlp = blk.mlp_msg_gate(h_mlp, prev_states, q_mlp, blk.mlp_layernorm, blk.eps)
                    if nxt_idx < L:
                        nxt = self.layers[nxt_idx]
                        if nxt.use_skip:
                            if i < n_enc:
                                skip_next = None
                                skip_is_self = True
                            elif skips_cur:
                                skip_next = skips_cur.pop()
                                skip_is_self = False
                            else:
                                skip_next = None
                                skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False

                        x_out, h_out = TK._SwiGLUPostPreFusedFn.apply(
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
                            skips_cur.append(x_out)
                        return x_out, h_out
                    h_final_out = TK._SwiGLUPostFinalNormFn.apply(
                        x_mid, h_mlp,
                        W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_down_l,
                        None if direct_leaf else blk.w_down.weight,
                        blk.post_mlp_layernorm, self.norm,
                        direct_leaf, blk.eps,
                    )
                    return h_final_out, None
                if nxt_idx < L:
                    nxt = self.layers[nxt_idx]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips_cur:
                            skip_next = skips_cur.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False

                    x_out, h_out = TK._GGPostPreFusedFn.apply(
                        x_in, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if i < n_enc and not skip_is_self:
                        skips_cur.append(x_out)
                    return x_out, h_out
                h_final_out = TK._GGPostFinalNormFn.apply(
                    x_in, proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, None if direct_leaf else blk.w_o.weight,
                    blk.post_gau_layernorm, self.norm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                )
                return h_final_out, None

            b0 = self.layers[0]
            x_init = self._build_x_init(raw, x0)
            if b0.mlp_first:
                h = TK.fused_rms_norm(x_init, b0.mlp_layernorm, b0.eps)
            else:
                h = TK.fused_gg_res_mix_norm(
                    x_init, x0, None,
                    b0.resid_scale, b0.x0_scale, None,
                    b0.input_layernorm, b0.eps,
                )

            if not use_loop:
                dve_box = [None]
                skips = []
                x = x_init
                for i in range(L):
                    x_next, h = _visit_triton_layer(i, i + 1, x, h, skips, ve_all if i == 0 else None, dve_box)
                    if i < L - 1:
                        x = x_next
                        if return_mid and i == mid_idx:
                            h_mid = x
                    else:
                        if return_mid:
                            return x_next, (h_mid if h_mid is not None else x_next)
                        return x_next

            # Prelude (0 .. loop_start - 1) -> Core (loop_start .. loop_end - 1) x P -> Coda (loop_end .. L - 1)
            eps = self.c["eps"]
            msg_bs = self.msg_block_size
            loop_len = loop_end - loop_start
            dve_box_outer = [None]
            skips_pre = []
            x = x_init
            for i in range(loop_start):
                x, h = _visit_triton_layer(i, i + 1, x, h, skips_pre, ve_all if i == 0 else None, dve_box_outer)
                if return_mid and i == mid_idx:
                    h_mid = x

            x_prelude = x
            h_prelude = h
            skips_prelude = tuple(skips_pre)
            ckpt_min_toks = int(self.c.get("loop_ckpt_min_toks", 65536))
            ckpt_inter_passes = torch.is_grad_enabled() and (raw.shape[0] >= ckpt_min_toks)

            def _run_inter_core_pass(x_p, h_p, ve_p, prev_st, *sk_tuple):
                dve_box_p = [None]
                sk_loc = list(sk_tuple)
                cur_states = []
                xc, hc = x_p, h_p
                for li in range(loop_len):
                    i_phys = loop_start + li
                    nxt_i = loop_start if (li == loop_len - 1) else (i_phys + 1)
                    qg = self.message_queries[li, 0] if prev_st is not None else None
                    qm = self.message_queries[li, 1] if prev_st is not None else None
                    xc, hc = _visit_triton_layer(
                        i_phys, nxt_i, xc, hc, sk_loc,
                        ve_p if li == 0 else None, dve_box_p,
                        prev_states=prev_st, q_gau=qg, q_mlp=qm,
                    )
                    if ((li + 1) % msg_bs == 0) or (li == loop_len - 1):
                        cur_states.append(rms_norm_unweighted(xc, eps))
                return torch.stack(cur_states, dim=0)

            prev_states = None
            for _ in range(P - 1):
                if ckpt_inter_passes:
                    prev_states = torch.utils.checkpoint.checkpoint(
                        _run_inter_core_pass,
                        x_prelude, h_prelude, ve_all, prev_states, *skips_prelude,
                        use_reentrant=False,
                    )
                else:
                    prev_states = _run_inter_core_pass(
                        x_prelude, h_prelude, ve_all, prev_states, *skips_prelude
                    )

            # Final core pass `p = P - 1`: exits into `loop_end` (Coda)
            dve_box_last = [None]
            skips = list(skips_prelude)
            x, h = x_prelude, h_prelude
            for li in range(loop_len):
                i_phys = loop_start + li
                nxt_i = loop_end if (li == loop_len - 1) else (i_phys + 1)
                qg = self.message_queries[li, 0] if prev_states is not None else None
                qm = self.message_queries[li, 1] if prev_states is not None else None
                x, h = _visit_triton_layer(
                    i_phys, nxt_i, x, h, skips,
                    ve_all if li == 0 else None, dve_box_last,
                    prev_states=prev_states, q_gau=qg, q_mlp=qm,
                )
                if return_mid and i_phys == mid_idx:
                    h_mid = x

            for i in range(loop_end, L):
                x_next, h = _visit_triton_layer(i, i + 1, x, h, skips, None, dve_box_outer)
                if i < L - 1:
                    x = x_next
                    if return_mid and i == mid_idx:
                        h_mid = x
                else:
                    if return_mid:
                        return x_next, (h_mid if h_mid is not None else x_next)
                    return x_next

        emb_eps = float(self.c.get("emb_eps", -1.0))
        if emb_eps <= 0.0:
            emb_eps = float(self.c["eps"])
        x0 = rms_norm(raw, self.emb_norm, emb_eps)
        x_init = self._build_x_init(raw, x0)
        n_enc = L // 2
        if not use_loop:
            skips = []
            x = x_init
            for i, blk in enumerate(self.layers):
                sk = skips.pop() if (blk.use_skip and skips) else None
                sk_mask = sink_global if blk.window < 0 else sink_loc
                x = blk(
                    x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    doc_start=ink_doc_start, doc_end=ink_doc_end, bounds_cache=ink_bounds_cache,
                )
                if i < n_enc:
                    skips.append(x)
                if return_mid and i == mid_idx:
                    h_mid = x
            h_final = rms_norm(x, self.norm, self.c["eps"])
            if return_mid:
                return h_final, (h_mid if h_mid is not None else h_final)
            return h_final

        eps = self.c["eps"]
        msg_bs = self.msg_block_size
        loop_len = loop_end - loop_start
        skips_pre = []
        x = x_init
        for i in range(loop_start):
            blk = self.layers[i]
            sk = skips_pre.pop() if (blk.use_skip and skips_pre) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips_pre.append(x)
            if return_mid and i == mid_idx:
                h_mid = x

        x_prelude = x
        skips_prelude = tuple(skips_pre)
        ckpt_min_toks = int(self.c.get("loop_ckpt_min_toks", 65536))
        ckpt_inter_passes = torch.is_grad_enabled() and (raw.shape[0] >= ckpt_min_toks)

        def _run_eager_inter_pass(x_p, prev_st, *sk_tuple):
            xc = x_p
            sk_loc = list(sk_tuple)
            cur_states = []
            for li in range(loop_len):
                i_phys = loop_start + li
                blk = self.layers[i_phys]
                sk = sk_loc.pop() if (blk.use_skip and sk_loc) else None
                sk_mask = sink_global if blk.window < 0 else sink_loc
                qp = self.message_queries[li] if prev_st is not None else None
                xc = blk(
                    xc, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    prev_states=prev_st, q_pair=qp,
                )
                if i_phys < n_enc:
                    sk_loc.append(xc)
                if ((li + 1) % msg_bs == 0) or (li == loop_len - 1):
                    cur_states.append(rms_norm_unweighted(xc, eps))
            return torch.stack(cur_states, dim=0)

        prev_states = None
        for _ in range(P - 1):
            if ckpt_inter_passes:
                prev_states = torch.utils.checkpoint.checkpoint(
                    _run_eager_inter_pass, x_prelude, prev_states, *skips_prelude, use_reentrant=False
                )
            else:
                prev_states = _run_eager_inter_pass(x_prelude, prev_states, *skips_prelude)

        x = x_prelude
        skips = list(skips_prelude)
        for li in range(loop_len):
            i_phys = loop_start + li
            blk = self.layers[i_phys]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            qp = self.message_queries[li] if prev_states is not None else None
            x = blk(
                x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                prev_states=prev_states, q_pair=qp,
            )
            if i_phys < n_enc:
                skips.append(x)
            if return_mid and i_phys == mid_idx:
                h_mid = x

        for i in range(loop_end, L):
            blk = self.layers[i]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
            if return_mid and i == mid_idx:
                h_mid = x
        h_final = rms_norm(x, self.norm, self.c["eps"])
        if return_mid:
            return h_final, (h_mid if h_mid is not None else h_final)
        return h_final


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


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    """Precomputes token-byte metadata for the strictly causal left-to-right prefix turn scanner."""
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
    """Pure left-to-right causal finite-state scanner (`0` lookahead).
    Returns `(w, reset_on_tgt)`:
      - `w[i]` (`float32`): adaptation weight when `ids_list[i]` is predicted as target; depends ONLY on `ids_list[:i+1]`.
      - `reset_on_tgt[i]` (`bool`): True when `ids_list[i]` is `<eos>` / `<bos>`, resetting fast-weight traces across
        packed document boundaries (`causal_max_diff == 0.0` across multi-doc inputs).
    Separates `system` (`0.0`, freezing boilerplate drift) from `tool` / `<tool_response>` (`0.90`/`0.50`, capturing
    verbatim `str_replace` `old_str` copy sources) and freezes `<think>` (`0.12`/`0.0`), while remaining template-agnostic
    if `--mode final` uses ChatML or raw XML tags without `<|start_header_id|>`.
    """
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
    """Contractive Hyperball geodesic step anchored to prior `W0` with soft-damped gradient norm."""
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Pure-CPU O(T/chunk) precomputation of per-chunk `<eos>` reset offsets and `<think>`/`system` activity gates.
    Eliminates ALL GPU->CPU `.item()` syncs inside the dynamic-eval chunk loop while preserving exact causality:
    chunk `[a, b)` (`b < T`) inspects ONLY `w_np[a+1 : b+1]` and `reset_np[a+1 : b+1]` (`max_idx == b`).
    """
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1:b + 1]
        has_rst = bool(r_sl.any())
        if has_rst:
            rst_pos = int(np.flatnonzero(r_sl)[-1]) + 1
        else:
            rst_pos = 0
        w_sl = w_np[a + 1 + rst_pos:b + 1]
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
    """Zero-autograd, zero-GPU-sync chunked causal dynamic evaluation on cached `h_static` (`[T, D]` BF16),
    unifying Bijective Escape-Conjugate Margin Coupling (`gamma_conj`, `bij_lut`) and Cache-Tilted Spherical
    Retraction (`gamma_neg`, `r0_pow`) over Multi-Rate 3TS Krause-RMS traces.

    Guaranteed `causal_max_diff == 0.0`: chunk `[a, b)` emits `out[a:b]` strictly before updating local cloned state
    from `ids_1d[a+1 : b+1]` (`max_idx == b`). `model` parameters are never mutated.
    """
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
            out[i:i + 4096] = (h_static[i:i + 4096] @ W_dt.t()).float()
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
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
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

        tgt_c = ids_1d[a + 1:b + 1]
        wc = w_tgt[a + 1:b + 1]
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


class _M:
    """Spec §6 model wrapper supporting IsoHomoCopyTikTok / HuggingFace Tokenizer + Multi-Rate 3TS Causal Dynamic Eval."""

    def __init__(self, model: MHGAU, tok, device, context: int, dyn_cfg=None, head_fisher=None):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None
        self.pointer = None
        self._tc_enter_id = tok.token_to_id("<tool_call>") if hasattr(tok, "token_to_id") else None
        self._tc_leave_id = tok.token_to_id("</tool_call>") if hasattr(tok, "token_to_id") else None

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

    def _apply_pointer_row(self, seq_1d: torch.Tensor, hf_r: torch.Tensor, hm_r: torch.Tensor, logits_r: torch.Tensor):
        if self.pointer is None or seq_1d.numel() == 0:
            return
        from pointer import call_positions
        all_ix = call_positions(seq_1d, self._tc_enter_id, self._tc_leave_id, self.eot_id)
        if all_ix.numel() == 0:
            return
        state = self.pointer.prepare(seq_1d, hf_r, hm_r, eos_id=self.eos_id)
        for ix in all_ix.split(128):
            n = ix.numel()
            if n > 0:
                ix_pad = F.pad(ix, (0, 128 - n)) if n < 128 else ix
                lm_c = logits_r.index_select(0, ix_pad)
                mixed = self.pointer(seq_1d, ix_pad, lm_c, state)
                logits_r[ix] = mixed[:n]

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
        need_mid = self.pointer is not None
        if not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            if need_mid:
                h, h_mid = self.model.hidden(
                    ids_flat, cos, sin, doc_keep, cu, max(1, T),
                    log_pos=log_pos, sink_local=sink_local, return_mid=True,
                )
            else:
                h = self.model.hidden(
                    ids_flat, cos, sin, doc_keep, cu, max(1, T),
                    log_pos=log_pos, sink_local=sink_local,
                )
                h_mid = None
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            if need_mid and T > 0:
                for r in range(B):
                    s0, s1 = r * T, (r + 1) * T
                    self._apply_pointer_row(ids[r], h[s0:s1], h_mid[s0:s1], out[s0:s1])
            return out.view(B, T, -1)

        V = self.model.lm_head.weight.shape[0]
        Wh0 = self.model.lm_head.weight.detach().float()
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        outs = []
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r = self._rope[0].index_select(0, pos_r)
            sin_r = self._rope[1].index_select(0, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            if need_mid:
                h_static, hm_static = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
            else:
                h_static = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r,
                )
                hm_static = None
            w_np, reset_np = compute_causal_role_and_reset(
                ids_cpu[r].tolist(), self._role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out_r = dyn_logits_from_h_static(
                Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg,
                bij_lut=self._bij_lut,
            )
            if need_mid and T > 0:
                self._apply_pointer_row(ids_r_1d, h_static, hm_static, out_r)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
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
    runner = _M(model, tok, device, cfg["model"]["seq_len"], dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if os.path.isfile(ptr_path):
        from pointer import MultiScaleSessionPointer
        ptr_sd = torch.load(ptr_path, map_location=device)
        d_ptr = int(ptr_sd["query.weight"].shape[0])
        runner.pointer = MultiScaleSessionPointer(
            int(model.c["hidden"]), ptr_sd["canon"], ptr_sd["emissions"], d_ptr=d_ptr
        ).to(device)
        runner.pointer.load_state_dict(ptr_sd)
        runner.pointer.eval()
    return runner
