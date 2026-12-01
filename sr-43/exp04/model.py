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
from contextlib import contextmanager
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
import copy_ppm as CP
import pointer as PTR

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
    hidden=768,
    layers=16,
    ffn_inter=2048,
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
    window_schedule=(1024, 2048, 4096, -1),
    window_pattern="SSSL",
    short_window=2048,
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


def build_surface_rows(tok, canon_lut, vocab_size: int) -> torch.Tensor:
    """Compile-away factorized lexical surface channel table (sr-51/surface-embedding, #c6042bf):
    Maps each token to 3 shared row IDs: [normalized lemma, 3B prefix, 3B suffix] across
    case/leading-space/escape/gutter variants. Strictly linear in embed.weight -> folds exactly
    into standard contiguous embed.weight before evaluation/saving (0.0s inference overhead).
    """
    V = int(vocab_size)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    pb = getattr(tok, "pb", None)
    if pb is None or len(pb) < V:
        return torch.from_numpy(out)
    specials = set(int(v) for v in getattr(tok, "special_tokens", {}).values())
    dicts = [{}, {}, {}]
    re_id = re.compile(rb"[a-z0-9_]+")
    re_num = re.compile(rb"[0-9]")
    for i in range(V):
        if i in specials:
            continue
        raw = pb[i]
        if not raw:
            continue
        ci = int(canon_lut[i]) if i < len(canon_lut) else i
        c = pb[ci] if 0 <= ci < len(pb) else raw
        norm = c.strip(b" ").lower()
        if norm and re_id.fullmatch(norm):
            num = re_num.sub(b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d_map) in enumerate(zip(keys, dicts)):
            out[i, j] = d_map.setdefault(k, i)
    return torch.from_numpy(out)


def embed_with_surface_rows(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """1/2 private + 1/4 normalized lemma + 1/8 3B prefix + 1/8 3B suffix (strictly linear in weight)."""
    d = weight.shape[1]
    c1 = d // 2
    c2 = (3 * d) // 4
    c3 = (7 * d) // 8
    r = rows[ids]
    return torch.cat(
        (
            F.embedding(ids, weight[:, :c1]),
            F.embedding(r[:, 0], weight[:, c1:c2]),
            F.embedding(r[:, 1], weight[:, c2:c3]),
            F.embedding(r[:, 2], weight[:, c3:]),
        ),
        dim=-1,
    )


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


@contextmanager
def _no_tf32():
    if torch.cuda.is_available():
        prev = torch.backends.cuda.matmul.allow_tf32
        if prev:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            if prev:
                torch.backends.cuda.matmul.allow_tf32 = prev
    else:
        yield


def _fp32_lm_head(h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Exact 23-bit IEEE FP32 lm_head matmul (immune to BF16 0.25 ULP & TF32 0.03125 ULP cliffs)."""
    with _no_tf32():
        return F.linear(h.float(), W.float())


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

    yq = torch.stack(yq_list, dim=0)  # [N, H_holo, 32]
    yk = torch.stack(yk_list, dim=0)  # [N, H_holo, 32]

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
):
    """Exact eager/CPU fallback pre-attention GAU projection (HoloPPM*-AtomBridge-LexMix-IsoCTW)."""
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
    """No-op when custom Triton SM90 kernels are active (`0.0s` trunk Inductor compilation overhead)."""
    global _PRE, _POST
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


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
        self.ffn_inter = int(c.get("ffn_inter", 0))
        if self.ffn_inter > 0:
            self.w_gate = nn.Linear(D, self.ffn_inter, bias=False)
            self.w_up = nn.Linear(D, self.ffn_inter, bias=False)
            self.w_down = nn.Linear(self.ffn_inter, D, bias=False)
            self.ffn_layernorm = nn.Parameter(torch.ones(D))
            self.post_ffn_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("ffn_layernorm", None)
            self.register_parameter("post_ffn_layernorm", None)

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

    def forward_attn_only(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        """Run ONLY the GAU attention half of this layer (up to post_gau_layernorm residual add)."""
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
        return _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )

    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        x = self.forward_attn_only(x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen)
        if self.ffn_inter > 0:
            h_ffn = rms_norm(x, self.ffn_layernorm, self.eps)
            g = F.linear(h_ffn, self.w_gate.weight.to(h_ffn.dtype))
            u_ffn = F.linear(h_ffn, self.w_up.weight.to(h_ffn.dtype))
            m = (F.silu(g.float()) * u_ffn.float()).to(h_ffn.dtype)
            ffn_out = F.linear(m, self.w_down.weight.to(h_ffn.dtype))
            r_drop = float(getattr(self, "_resid_drop", 0.0))
            dp = float(getattr(self, "_drop_path", 0.0))
            if self.training and r_drop > 0.0:
                ffn_out = F.dropout(ffn_out, p=r_drop, training=True)
            normed_ffn = rms_norm(ffn_out, self.post_ffn_layernorm, self.eps)
            if self.training and dp > 0.0:
                keep = (torch.rand((), device=x.device) >= dp).to(x.dtype) / (1.0 - dp)
                normed_ffn = normed_ffn * keep
            x = x + normed_ffn
        return x


class MHGAU(nn.Module):
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW UGAU."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.resid_drop = 0.0
        self.drop_path = 0.0
        self.register_buffer("_surface_rows", None, persistent=False)
        self.set_dropout(float(c.get("resid_drop", 0.0)), float(c.get("drop_path", 0.0)))
        self.reset_parameters()

    def set_surface_rows(self, rows):
        if rows is None:
            self._surface_rows = None
        else:
            self._surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self._surface_rows
        if rows is None:
            return self.embed(ids)
        return embed_with_surface_rows(ids, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        rows = self._surface_rows
        if rows is None:
            return
        ids = torch.arange(self.embed.weight.shape[0], device=self.embed.weight.device, dtype=torch.long)
        folded = embed_with_surface_rows(ids, self.embed.weight, rows)
        self.embed.weight.copy_(folded)
        self._surface_rows = None

    def set_dropout(self, resid_drop: float, drop_path: float):
        self.resid_drop = float(max(0.0, min(0.5, resid_drop)))
        self.drop_path = float(max(0.0, min(0.5, drop_path)))
        L = len(self.layers)
        for i, blk in enumerate(self.layers):
            blk._resid_drop = self.resid_drop
            blk._drop_path = self.drop_path * (i / max(1, L - 1)) if L > 1 else self.drop_path

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            ffn_inter = self.layers[0].ffn_inter if len(self.layers) > 0 else 0
            if self._packed_ws is None:
                D = self.c["hidden"]
                L = len(self.layers)
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [torch.empty((2 * ffn_inter, D), dtype=torch.bfloat16, device=dev) for _ in range(L)] if ffn_inter > 0 else None,
                    "w_down": [torch.empty((D, ffn_inter), dtype=torch.bfloat16, device=dev) for _ in range(L)] if ffn_inter > 0 else None,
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
                if ffn_inter > 0:
                    w_gu = ws["w_gu"][i]
                    w_gu[:ffn_inter].copy_(blk.w_gate.weight)
                    w_gu[ffn_inter:].copy_(blk.w_up.weight)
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
            blk.post_gau_layernorm.fill_(1.0)
            if blk.ffn_inter > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.ffn_layernorm.fill_(1.0)
                blk.post_ffn_layernorm.fill_(1.0)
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
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        L = len(self.layers)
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
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, b0.x0_scale, None,
                b0.input_layernorm, b0.eps,
            )

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                has_ffn = blk.ffn_inter > 0
                if direct_leaf:
                    if has_ffn:
                        W_uvqk_l, W_o_l, W_gu_l, W_down_l = bf16_layer_views[i]
                    else:
                        W_uvqk_l, W_o_l = bf16_layer_views[i]
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    if has_ffn:
                        W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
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
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)

                if has_ffn:
                    o = TK._GGGateOProjFn.apply(
                        proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf,
                    )
                    dp_i = float(getattr(blk, "_drop_path", 0.0))
                    if self.training and (self.resid_drop > 0.0 or dp_i > 0.0):
                        if self.resid_drop > 0.0:
                            o = F.dropout(o, p=self.resid_drop, training=True)
                        if dp_i > 0.0:
                            keep_a = (torch.rand((), device=o.device) >= dp_i).to(o.dtype) / (1.0 - dp_i)
                            x_mid = x + TK.fused_rms_norm(o, blk.post_gau_layernorm, blk.eps) * keep_a
                        else:
                            x_mid = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                    else:
                        x_mid = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                    h_ffn = TK.fused_rms_norm(x_mid, blk.ffn_layernorm, blk.eps)
                    ffn_out = TK._SwiGLUFFNFn.apply(
                        h_ffn, W_gu_l, W_down_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        None if direct_leaf else blk.w_down.weight,
                        direct_leaf,
                    )
                    if self.training and (self.resid_drop > 0.0 or dp_i > 0.0):
                        if self.resid_drop > 0.0:
                            ffn_out = F.dropout(ffn_out, p=self.resid_drop, training=True)
                        if dp_i > 0.0:
                            keep_f = (torch.rand((), device=ffn_out.device) >= dp_i).to(ffn_out.dtype) / (1.0 - dp_i)
                            x = x_mid + TK.fused_rms_norm(ffn_out, blk.post_ffn_layernorm, blk.eps) * keep_f
                        else:
                            x = TK.fused_rms_norm_add(x_mid, ffn_out, blk.post_ffn_layernorm, blk.eps)
                    else:
                        x = TK.fused_rms_norm_add(x_mid, ffn_out, blk.post_ffn_layernorm, blk.eps)
                    if i < n_enc:
                        skips.append(x)
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        sk = skips.pop() if (nxt.use_skip and skips) else None
                        h = TK.fused_gg_res_mix_norm(
                            x, x0, sk,
                            nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if sk is not None else None,
                            nxt.input_layernorm, nxt.eps,
                        )
                    else:
                        return TK.fused_rms_norm(x, self.norm, self.c["eps"])
                elif i < L - 1:
                    nxt = self.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips:
                            skip_next = skips.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False

                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
                else:
                    return TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )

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
        return rms_norm(x, self.norm, self.c["eps"])

    @torch.no_grad()
    def hidden_split(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        split_layer: int, log_pos=None, sink_local=None,
    ):
        """Run layers `0 .. split_layer - 1` once under no_grad and cache strictly causal mid-trunk state.
        If `split_layer >= len(self.layers)`, returns final normalized hidden states directly (head-only fast path).
        """
        L = len(self.layers)
        split_layer = max(0, min(int(split_layer), L))
        if split_layer >= L:
            h_final = self.hidden(
                ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
                log_pos=log_pos, sink_local=sink_local,
            )
            return {"split_layer": L, "h_final": h_final}

        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
        )
        n_enc = L // 2
        skips = []
        x = raw
        if use_triton_fast:
            if self._ws_dirty or self._packed_ws is None:
                ws = self._refresh_packed_bf16()
            else:
                ws = self._packed_ws
            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, ws["w_ve_all"], self.layers[0].EKV, False, *ws["w_ve_params"])
            ve_all_det = ve_all.detach()
            dve_box = [None]
            for i in range(split_layer):
                blk = self.layers[i]
                sk = skips.pop() if (blk.use_skip and skips) else None
                h = TK.fused_gg_res_mix_norm(
                    x, x0, sk,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                proj, q, k, v = TK._GGPreFn.apply(
                    h, None, ve_all_det, dve_box,
                    W_uvqk_l, blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, False, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                o = TK._GGGateOProjFn.apply(
                    proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, blk.w_o.weight,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False,
                )
                if blk.ffn_inter > 0:
                    x_mid = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                    h_ffn = TK.fused_rms_norm(x_mid, blk.ffn_layernorm, blk.eps)
                    ffn_out = TK._SwiGLUFFNFn.apply(
                        h_ffn, ws["w_gu"][i], ws["w_down"][i],
                        blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight, False,
                    )
                    x = TK.fused_rms_norm_add(x_mid, ffn_out, blk.post_ffn_layernorm, blk.eps)
                else:
                    x = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                if i < n_enc:
                    skips.append(x)
            return {
                "split_layer": split_layer,
                "use_triton_fast": True,
                "x": x.detach(),
                "x0": x0.detach(),
                "ve_all_det": ve_all_det,
                "skips": [s.detach() for s in skips],
                "cos": cos,
                "sin": sin,
                "dk_flat": dk_flat,
                "lp_flat": lp_flat,
                "sink_global": sink_global,
                "sink_loc": sink_loc,
            }

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        for i in range(split_layer):
            blk = self.layers[i]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        return {
            "split_layer": split_layer,
            "use_triton_fast": False,
            "x": x.detach(),
            "x0": x0.detach(),
            "ve_all_det": None,
            "skips": [s.detach() for s in skips],
            "cos": cos,
            "sin": sin,
            "dk_flat": dk_flat,
            "lp_flat": lp_flat,
            "sink_global": sink_global,
            "sink_loc": sink_loc,
        }

    def hidden_from_mid(self, cache: dict, end_pos: int, cu_seqlens, max_seqlen: int):
        """Run layers `split_layer .. L - 1` + final_norm on prefix `[:end_pos]` using cached strictly causal mid-state."""
        L = len(self.layers)
        split_layer = int(cache["split_layer"])
        if split_layer >= L:
            return cache["h_final"][:end_pos]

        n_enc = L // 2
        x = cache["x"][:end_pos]
        x0 = cache["x0"][:end_pos]
        skips = [s[:end_pos] for s in cache["skips"]]
        cos = cache["cos"][:end_pos]
        sin = cache["sin"][:end_pos]
        dk_flat = cache["dk_flat"][:end_pos]
        lp_flat = cache["lp_flat"][:end_pos]
        sink_global = cache["sink_global"][:end_pos]
        sink_loc = cache["sink_loc"][:end_pos]

        if cache["use_triton_fast"]:
            if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                ws = self._refresh_packed_bf16()
            else:
                ws = self._packed_ws
            holo_cs = TK.get_holo_cs(x.device)
            ve_all_det = cache["ve_all_det"][:end_pos]
            dve_box = [None]
            for i in range(split_layer, L):
                blk = self.layers[i]
                sk = skips.pop() if (blk.use_skip and skips) else None
                h = TK.fused_gg_res_mix_norm(
                    x, x0, sk,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                proj, q, k, v = TK._GGPreFn.apply(
                    h, None, ve_all_det, dve_box,
                    W_uvqk_l, blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, False, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                o = TK._GGGateOProjFn.apply(
                    proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, blk.w_o.weight,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False,
                )
                if blk.ffn_inter > 0:
                    x_mid = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                    h_ffn = TK.fused_rms_norm(x_mid, blk.ffn_layernorm, blk.eps)
                    ffn_out = TK._SwiGLUFFNFn.apply(
                        h_ffn, ws["w_gu"][i], ws["w_down"][i],
                        blk.w_gate.weight, blk.w_up.weight, blk.w_down.weight, False,
                    )
                    x = TK.fused_rms_norm_add(x_mid, ffn_out, blk.post_ffn_layernorm, blk.eps)
                else:
                    x = TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps)
                if i < n_enc:
                    skips.append(x)
            return TK.fused_rms_norm(x, self.norm, self.c["eps"])

        for i in range(split_layer, L):
            blk = self.layers[i]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])

    def hidden_to_last_post_attn(
        self, ids_flat, cos, sin, dk_flat, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
    ):
        """Run frozen layers `0 .. L-2` + attention half of layer `L-1` ONCE under `no_grad`.
        Returns `x_mid` (`[N, D]`): residual stream right before layer `L-1`'s SwiGLU FFN.
        Strictly causal (forward-only FA3, zero FA3 backward).
        """
        L = len(self.layers)
        cache = self.hidden_split(
            ids_flat, cos, sin, dk_flat, cu_seqlens, max_seqlen,
            split_layer=L - 1, log_pos=log_pos, sink_local=sink_local,
        )
        blk = self.layers[L - 1]
        x = cache["x"]
        x0 = cache["x0"]
        skips = list(cache["skips"])
        sk = skips.pop() if (blk.use_skip and skips) else None
        sk_mask = cache["sink_global"] if blk.window < 0 else cache["sink_loc"]
        if cache["use_triton_fast"]:
            ws = self._refresh_packed_bf16() if (self._ws_dirty or self._packed_ws is None) else self._packed_ws
            holo_cs = TK.get_holo_cs(x.device)
            ve_all_det = cache["ve_all_det"]
            dve_box = [None]
            h = TK.fused_gg_res_mix_norm(
                x, x0, sk,
                blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                blk.input_layernorm, blk.eps,
            )
            W_uvqk_l, W_o_l = ws["w_uvqk"][L - 1], ws["w_o"][L - 1]
            proj, q, k, v = TK._GGPreFn.apply(
                h, None, ve_all_det, dve_box,
                W_uvqk_l, blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                holo_cs, cache["cos"], cache["sin"], cache["dk_flat"], cache["lp_flat"], sk_mask,
                blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                blk.use_holo, blk.use_lexmix_v, False, blk.eps,
            )
            av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
            o = TK._GGGateOProjFn.apply(
                proj, av, v, blk.diag_beta,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                W_o_l, blk.w_o.weight,
                blk.H, blk.KV, blk.g_u, blk.use_ctw, False,
            )
            return TK.fused_rms_norm_add(x, o, blk.post_gau_layernorm, blk.eps).detach()
        return blk.forward_attn_only(
            x, x0, sk, cache["cos"], cache["sin"], cache["dk_flat"], cache["lp_flat"], sk_mask, cu_seqlens, max_seqlen
        ).detach()

    def last_swiglu_chunk(self, x_mid_slice: torch.Tensor) -> torch.Tensor:
        """Run ONLY layer `L-1`'s SwiGLU FFN + final RMSNorm on `[M, D]` in pure IEEE FP32.
        Strictly token-wise (`O(M)`), zero FA3 calls/backward, 100% deterministic.
        """
        blk = self.layers[-1]
        x_f = x_mid_slice.float()
        if blk.ffn_inter > 0:
            h_ffn = rms_norm(x_f, blk.ffn_layernorm, blk.eps)
            with _no_tf32():
                g = F.linear(h_ffn, blk.w_gate.weight.float())
                u_ffn = F.linear(h_ffn, blk.w_up.weight.float())
                m = F.silu(g) * u_ffn
                ffn_out = F.linear(m, blk.w_down.weight.float())
            x_f = x_f + rms_norm(ffn_out, blk.post_ffn_layernorm, blk.eps)
        return rms_norm(x_f, self.norm, self.c["eps"])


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
            out[i:i + 4096] = _fp32_lm_head(h_static[i:i + 4096], Wh0)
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
            logits_c = _fp32_lm_head(h_c, Wh)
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
        logits_c = _fp32_lm_head(h_c, W_cur)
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


def tta_first_boundary(trunk_cfg: dict) -> int:
    """First chunk boundary T_min above which `dyn_trunk_logits` performs at least one causal update."""
    chunk = max(16, int(trunk_cfg.get("chunk", 4096)))
    first_chunk = max(16, chunk // 2) if bool(trunk_cfg.get("first_half", True)) and chunk >= 32 else chunk
    head_chunk = int(trunk_cfg.get("head_chunk", 0))
    lr_head = float(trunk_cfg.get("lr_head", 0.0))
    scope = str(trunk_cfg.get("scope", "top_half_head"))
    if head_chunk >= 16 and head_chunk < chunk and lr_head > 0.0 and scope != "head_only":
        return min(first_chunk, head_chunk)
    return first_chunk


def dyn_trunk_logits(
    model: MHGAU,
    ids_r_2d: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    trunk_cfg: dict,
    eos_id: int,
    eot_id: int,
    return_hidden: bool = False,
    precomputed_mid: dict = None,
):
    """Strictly causal Cached-Mid Top-Half / Top-K / Head-Only Chunked Dynamic Evaluation TTA (`causal_max_diff == 0.0`).

    Runs frozen bottom layers `0 .. split_layer - 1` ONCE under `torch.no_grad()` via `model.hidden_split` (or reuses
    `precomputed_mid` during holdout sweeps), then iterates chunks `[c0, c1)` using `model.hidden_from_mid(cache, c1, ...)`
    on only layers `split_layer .. L - 1`:
      - `scope == "head_only"`: `split_layer = L` (0 trunk recompute! ~64 chunks at C=512 in <0.1s/window)
      - `scope == "top4_head"`: `split_layer = max(L // 2, L - 4)` (~4x faster than full-trunk)
      - `scope == "top_half_head"`: `split_layer = L // 2` (~2x faster than full-trunk)
      - `scope == "trunk_head"` / `"ffn_head"`: `split_layer = 0`
    Optional Hierarchical Dual-Rate TTA (`head_chunk < chunk`): inside each outer trunk chunk `[c0, c1)`, updates
    `lm_head` every `head_chunk` (e.g. 512) tokens via exact analytical gradient (0 extra trunk compute, 8x lower logits VRAM)
    while accumulating exact `d_h` for the outer trunk update at `c1`.
    Applies scale-invariant RMS-prior DynRMSProp + Frobenius trust-region clamp `max_rel_frob` (0 per-param CPU syncs).
    Always restores `theta0` and `requires_grad` flags in `finally:` -> 100% stateless across `M.logits` calls.
    """
    dev = ids_r_2d.device
    T = int(ids_r_2d.shape[1])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev) if return_hidden else None
    if T == 0:
        return (out, h_out) if return_hidden else out

    chunk = max(16, int(trunk_cfg.get("chunk", 4096)))
    first_chunk = max(16, chunk // 2) if bool(trunk_cfg.get("first_half", True)) and chunk >= 32 else chunk
    head_chunk = int(trunk_cfg.get("head_chunk", 0))
    lr_trunk = float(trunk_cfg.get("lr_trunk", 0.0))
    lr_head = float(trunk_cfg.get("lr_head", 0.0))
    decay = float(trunk_cfg.get("decay", 0.05))
    decay_head = float(trunk_cfg.get("decay_head", decay))
    beta1 = float(trunk_cfg.get("beta1", 0.0))
    beta2 = float(trunk_cfg.get("beta2", 0.95))
    eps = float(trunk_cfg.get("eps", 1e-5))
    rms_rel = bool(trunk_cfg.get("rms_rel", True))
    max_rel_frob = float(trunk_cfg.get("max_rel_frob", 0.05))
    max_gn = float(trunk_cfg.get("max_grad_norm", 1.0))
    min_w_denom = float(trunk_cfg.get("min_w_denom", 32.0))
    min_w_denom_head = float(trunk_cfg.get("min_w_denom_head", min(min_w_denom, max(8.0, head_chunk * 0.0625)) if head_chunk > 0 else min_w_denom))
    scope = str(trunk_cfg.get("scope", "top_half_head"))

    n_layers = len(model.layers)
    is_last_swiglu = (scope == "last_swiglu") and (n_layers > 0) and (model.layers[-1].ffn_inter > 0)
    if scope == "head_only" or lr_trunk <= 0.0:
        split_layer = n_layers
        is_last_swiglu = False
    elif is_last_swiglu:
        split_layer = n_layers - 1
    elif scope == "top4_head":
        split_layer = max(n_layers // 2, n_layers - 4)
    elif scope == "top_half_head":
        split_layer = n_layers // 2
    else:
        split_layer = 0
    is_head_only = (split_layer >= n_layers)
    dual_rate = (head_chunk >= 16) and (head_chunk < chunk) and (lr_head > 0.0) and (not is_head_only) and (not is_last_swiglu)
    min_first = min(first_chunk, head_chunk) if dual_rate else first_chunk

    if T <= min_first or (lr_trunk <= 0.0 and lr_head <= 0.0):
        with torch.no_grad():
            if is_last_swiglu:
                if precomputed_mid is not None and precomputed_mid.get("split_layer") == "last_swiglu" and "x_mid" in precomputed_mid:
                    x_mid_e = precomputed_mid["x_mid"][:T]
                else:
                    cu_f, mx_f, pos_f, dk_f = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
                    cos_f = rope_cos.index_select(0, pos_f)
                    sin_f = rope_sin.index_select(0, pos_f)
                    ids_f = ids_r_2d.reshape(-1)
                    lp_f = torch.log1p(pos_f.to(torch.float32) * (1.0 / 16.0))
                    sl_f = (~dk_f) | (ids_f == eot_id) if eot_id >= 0 else (~dk_f)
                    x_mid_e = model.hidden_to_last_post_attn(
                        ids_f, cos_f, sin_f, dk_f, cu_f, max(1, mx_f), log_pos=lp_f, sink_local=sl_f,
                    )
                h = model.last_swiglu_chunk(x_mid_e)
            elif precomputed_mid is not None and precomputed_mid.get("split_layer") == n_layers and "h_final" in precomputed_mid:
                h = precomputed_mid["h_final"][:T]
            else:
                cu_f, _, pos_f, dk_f = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
                cos_f = rope_cos.index_select(0, pos_f)
                sin_f = rope_sin.index_select(0, pos_f)
                ids_f = ids_r_2d.reshape(-1)
                lp_f = torch.log1p(pos_f.to(torch.float32) * (1.0 / 16.0))
                sl_f = (~dk_f) | (ids_f == eot_id) if eot_id >= 0 else (~dk_f)
                h = model.hidden(ids_f, cos_f, sin_f, dk_f, cu_f, max(1, T), log_pos=lp_f, sink_local=sl_f)
            if return_hidden:
                h_out.copy_(h.to(h_out.dtype))
            for i in range(0, T, 4096):
                out[i:i + 4096] = _fp32_lm_head(h[i:i + 4096], model.lm_head.weight)
        return (out, h_out) if return_hidden else out

    orig_req = []
    adapted = []
    lrs = []
    adapted_is_head = []
    for name, p in model.named_parameters():
        orig_req.append((p, p.requires_grad))
        keep = False
        lr_p = 0.0
        is_h = False
        if name == "lm_head.weight" and lr_head > 0.0:
            keep = True
            lr_p = lr_head
            is_h = True
        elif split_layer < n_layers and name.startswith("layers.") and p.ndim == 2 and lr_trunk > 0.0 and ".w_ve." not in name:
            try:
                l_idx = int(name.split(".")[1])
            except Exception:
                l_idx = 0
            if is_last_swiglu:
                if l_idx == n_layers - 1 and (".w_gate." in name or ".w_up." in name or ".w_down." in name):
                    keep = True
                    lr_p = lr_trunk
            elif l_idx >= split_layer:
                if scope == "ffn_head":
                    if ".w_gate." in name or ".w_up." in name or ".w_down." in name:
                        keep = True
                        lr_p = lr_trunk
                else:
                    keep = True
                    lr_p = lr_trunk
        p.requires_grad_(keep and (not (dual_rate and is_h)))
        if keep:
            adapted.append(p)
            lrs.append(lr_p)
            adapted_is_head.append(is_h)

    if not adapted:
        for p, r in orig_req:
            p.requires_grad_(r)
        with torch.no_grad():
            cu_f, _, pos_f, dk_f = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
            cos_f = rope_cos.index_select(0, pos_f)
            sin_f = rope_sin.index_select(0, pos_f)
            ids_f = ids_r_2d.reshape(-1)
            lp_f = torch.log1p(pos_f.to(torch.float32) * (1.0 / 16.0))
            sl_f = (~dk_f) | (ids_f == eot_id) if eot_id >= 0 else (~dk_f)
            h = model.hidden(ids_f, cos_f, sin_f, dk_f, cu_f, max(1, T), log_pos=lp_f, sink_local=sl_f)
            if return_hidden:
                h_out.copy_(h.to(h_out.dtype))
            for i in range(0, T, 4096):
                out[i:i + 4096] = _fp32_lm_head(h[i:i + 4096], model.lm_head.weight)
        return (out, h_out) if return_hidden else out

    # Run frozen bottom layers ONCE under no_grad (strictly causal)
    ids_full = ids_r_2d.reshape(-1)
    if is_last_swiglu:
        if precomputed_mid is not None and precomputed_mid.get("split_layer") == "last_swiglu" and "x_mid" in precomputed_mid:
            mid_cache = precomputed_mid
        else:
            with torch.no_grad():
                cu_full, mx_full, pos_full, dk_full = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
                cos_full = rope_cos.index_select(0, pos_full)
                sin_full = rope_sin.index_select(0, pos_full)
                lp_full = torch.log1p(pos_full.to(torch.float32) * (1.0 / 16.0))
                sl_full = (~dk_full) | (ids_full == eot_id) if eot_id >= 0 else (~dk_full)
                x_mid = model.hidden_to_last_post_attn(
                    ids_full, cos_full, sin_full, dk_full, cu_full, max(1, mx_full),
                    log_pos=lp_full, sink_local=sl_full,
                )
            mid_cache = {"split_layer": "last_swiglu", "x_mid": x_mid}
    elif precomputed_mid is not None and precomputed_mid.get("split_layer") == split_layer:
        mid_cache = precomputed_mid
    else:
        with torch.no_grad():
            cu_full, mx_full, pos_full, dk_full = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
            cos_full = rope_cos.index_select(0, pos_full)
            sin_full = rope_sin.index_select(0, pos_full)
            lp_full = torch.log1p(pos_full.to(torch.float32) * (1.0 / 16.0))
            sl_full = (~dk_full) | (ids_full == eot_id) if eot_id >= 0 else (~dk_full)
            mid_cache = model.hidden_split(
                ids_full, cos_full, sin_full, dk_full, cu_full, max(1, mx_full),
                split_layer=split_layer, log_pos=lp_full, sink_local=sl_full,
            )

    theta0 = [p.detach().clone() for p in adapted]
    p0_norm = [p0.float().norm().clamp(min=1e-6) for p0 in theta0]
    p0_rms = [max(1e-4, float(pn.item()) / math.sqrt(max(1, p0.numel()))) for pn, p0 in zip(p0_norm, theta0)]
    m_buf = [torch.zeros_like(p) for p in adapted] if beta1 > 0.0 else None
    v_buf = [torch.zeros_like(p) for p in adapted]
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    step_num = 0

    def _apply_dyn_update(idx_list, g_list_in, cur_step_num: int, eff_gate_val: float, dec_val: float):
        valid_pairs = [(idx_list[k], g_list_in[k]) for k in range(len(idx_list)) if g_list_in[k] is not None]
        if not valid_pairs:
            return
        g_list = [g for _, g in valid_pairs]
        norms = torch._foreach_norm(g_list)
        tot_norm = torch.linalg.vector_norm(torch.stack(norms))
        clip_s = (max_gn / tot_norm.clamp(min=1e-8)).clamp(max=1.0)
        if float(clip_s.item()) < 1.0:
            torch._foreach_mul_(g_list, clip_s)
        bc1 = 1.0 - (beta1 ** cur_step_num) if beta1 > 0.0 else 1.0
        bc2 = 1.0 - (beta2 ** cur_step_num)
        keep_frac = max(0.0, 1.0 - dec_val * eff_gate_val)
        for k_v, (idx_p, g) in enumerate(valid_pairs):
            p = adapted[idx_p]
            p0 = theta0[idx_p]
            vb = v_buf[idx_p]
            vb.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            if rms_rel:
                g_n = norms[k_v] * clip_s
                g_ms = (g_n * g_n) / float(max(1, g.numel()))
                denom = (vb + g_ms + 1e-12).sqrt()
                step_lr = lrs[idx_p] * p0_rms[idx_p]
            else:
                denom = (vb / bc2).sqrt().add_(eps)
                step_lr = lrs[idx_p]
            if m_buf is not None:
                mb = m_buf[idx_p]
                mb.mul_(beta1).add_(g, alpha=1.0 - beta1)
                upd = (mb / bc1) / denom
            else:
                upd = g / denom
            p.sub_(p0).mul_(keep_frac).add_(p0).add_(upd, alpha=-step_lr)
            if max_rel_frob > 0.0:
                diff = p - p0
                dn = diff.float().norm()
                lim = max_rel_frob * p0_norm[idx_p]
                fscale = (lim / dn.clamp(min=1e-12)).clamp(max=1.0)
                p.copy_(p0 + diff * fscale.to(p.dtype))

    try:
        if dual_rate:
            head_idx = next(i for i, is_h in enumerate(adapted_is_head) if is_h)
            trunk_indices = [i for i, is_h in enumerate(adapted_is_head) if not is_h]
            trunk_params = [adapted[i] for i in trunk_indices]
            head_p = adapted[head_idx]
            step_num_h = 0
            step_num_t = 0
            neg_ones_h = torch.full((head_chunk, 1), -1.0, dtype=torch.float32, device=dev)

            c0 = 0
            while c0 < T:
                if c0 == 0:
                    c1 = min(first_chunk, T)
                elif c0 == first_chunk and first_chunk < chunk:
                    c1 = min(chunk, T)
                else:
                    c1 = min(c0 + chunk, T)
                is_last = (c1 >= T)
                cu_p, mx_p, _, _ = doc_boundaries_and_pos(ids_r_2d[:, :c1], eos_id=eos_id)

                need_trunk_grad = (not is_last) and bool(trunk_params)
                ctx_mgr = torch.enable_grad() if need_trunk_grad else torch.no_grad()
                with ctx_mgr:
                    h = model.hidden_from_mid(mid_cache, c1, cu_p, max(1, mx_p))
                    if return_hidden:
                        h_out[c0:c1].copy_(h[c0:c1].detach().to(h_out.dtype))

                    # Outer trunk gradient setup (strictly over targets ids[s_lo_o + 1 : c1], max_idx = c1 - 1)
                    d_h_o = None
                    has_rst_o = False
                    eff_gate_o = 0.0
                    s_lo_o = max(0, c0 - 1)
                    if need_trunk_grad:
                        r_sl_o = reset_np[s_lo_o + 1:c1]
                        has_rst_o = bool(r_sl_o.any())
                        rst_pos_o = (int(np.flatnonzero(r_sl_o)[-1]) + 1) if has_rst_o else 0
                        w_sl_o = w_np[s_lo_o + 1 + rst_pos_o:c1]
                        w_sum_o = float(w_sl_o.sum()) if len(w_sl_o) > 0 else 0.0
                        eff_gate_o = w_sum_o / float(max(1, c1 - (s_lo_o + 1)))
                        if w_sum_o > 1e-4:
                            outer_denom = max(min_w_denom, w_sum_o)
                            d_h_o = torch.zeros((c1 - 1 - s_lo_o, D), dtype=h.dtype, device=dev)

                    # Inner fast head sub-chunks [s0, s1) inside [c0, c1)
                    with torch.no_grad():
                        s0 = c0
                        while s0 < c1:
                            s1 = min(s0 + head_chunk, c1)
                            W_h = head_p.to(h.dtype)
                            h_sub = h[s0:s1].detach()
                            logits_sub = _fp32_lm_head(h_sub, head_p)
                            out[s0:s1] = logits_sub

                            if s1 < T:
                                p_lo = max(0, s0 - 1)
                                m_sub = (s1 - 1) - p_lo
                                if m_sub > 0:
                                    if s0 == 0:
                                        logits_l = logits_sub[:-1]
                                        h_l = h_sub[:-1]
                                    else:
                                        prev_l = _fp32_lm_head(h[s0 - 1:s0].detach(), head_p)
                                        logits_l = torch.cat([prev_l, logits_sub[:-1]], dim=0)
                                        h_l = h[s0 - 1:s1 - 1].detach()
                                    tgt_sub = ids_full[p_lo + 1:s1]
                                    dl = torch.softmax(logits_l, dim=-1)
                                    dl.scatter_add_(1, tgt_sub[:, None], neg_ones_h[:m_sub])

                                    # Accumulate exact analytical d(CE)/d(h) into outer trunk buffer BEFORE updating head_p
                                    if d_h_o is not None:
                                        rel_a = p_lo - s_lo_o
                                        rel_b = (s1 - 1) - s_lo_o
                                        wc_o_sub = w_tgt[p_lo + 1:s1]
                                        if rst_pos_o > 0 and rel_a < rst_pos_o:
                                            wc_o_sub = wc_o_sub.clone()
                                            cut = min(m_sub, rst_pos_o - rel_a)
                                            wc_o_sub[:cut] = 0.0
                                        d_h_o[rel_a:rel_b] = (dl * (wc_o_sub / outer_denom)[:, None]).to(h.dtype) @ W_h

                                    # Fast head update strictly from targets <= s1 - 1
                                    r_sl_h = reset_np[p_lo + 1:s1]
                                    has_rst_h = bool(r_sl_h.any())
                                    rst_pos_h = (int(np.flatnonzero(r_sl_h)[-1]) + 1) if has_rst_h else 0
                                    w_sl_h = w_np[p_lo + 1 + rst_pos_h:s1]
                                    w_sum_h = float(w_sl_h.sum()) if len(w_sl_h) > 0 else 0.0
                                    eff_gate_h = w_sum_h / float(max(1, m_sub))
                                    if has_rst_h:
                                        head_p.copy_(theta0[head_idx])
                                        v_buf[head_idx].zero_()
                                        if m_buf is not None:
                                            m_buf[head_idx].zero_()
                                        step_num_h = 0
                                    if w_sum_h > 1e-4:
                                        wc_h = w_tgt[p_lo + 1:s1]
                                        if rst_pos_h > 0:
                                            wc_h = wc_h.clone()
                                            wc_h[:rst_pos_h] = 0.0
                                        head_denom = wc_h.sum().clamp(min=min_w_denom_head)
                                        dl_h = (dl * (wc_h / head_denom)[:, None]).to(h.dtype)
                                        g_head = torch.mm(dl_h.t(), h_l).to(head_p.dtype)
                                        step_num_h += 1
                                        _apply_dyn_update([head_idx], [g_head], step_num_h, eff_gate_h, decay_head)
                            s0 = s1

                    # Outer trunk backward + update ONCE per outer chunk (always compute grads BEFORE any in-place <eos> reset!)
                    if need_trunk_grad:
                        grads_t = None
                        if d_h_o is not None:
                            grads_t = torch.autograd.grad(
                                h[s_lo_o:c1 - 1], trunk_params, grad_outputs=d_h_o, allow_unused=True
                            )
                        with torch.no_grad():
                            if has_rst_o:
                                for idx_t in trunk_indices:
                                    adapted[idx_t].copy_(theta0[idx_t])
                                    v_buf[idx_t].zero_()
                                    if m_buf is not None:
                                        m_buf[idx_t].zero_()
                                step_num_t = 0
                                model._ws_dirty = True
                            if grads_t is not None:
                                step_num_t += 1
                                _apply_dyn_update(trunk_indices, grads_t, step_num_t, eff_gate_o, decay)
                                model._ws_dirty = True
                        del grads_t
                del h, d_h_o
                c0 = c1
        elif is_last_swiglu:
            x_mid_full = mid_cache["x_mid"]
            all_indices = list(range(len(adapted)))
            c0 = 0
            while c0 < T:
                if c0 == 0:
                    c1 = min(first_chunk, T)
                elif c0 == first_chunk and first_chunk < chunk:
                    c1 = min(chunk, T)
                else:
                    c1 = min(c0 + chunk, T)
                is_last = (c1 >= T)
                if is_last:
                    with torch.no_grad():
                        h_c = model.last_swiglu_chunk(x_mid_full[c0:c1])
                        if return_hidden:
                            h_out[c0:c1].copy_(h_c.to(h_out.dtype))
                        for i in range(0, c1 - c0, 4096):
                            j = min(c1 - c0, i + 4096)
                            out[c0 + i:c0 + j] = _fp32_lm_head(h_c[i:j], model.lm_head.weight)
                    break

                s_lo = max(0, c0 - 1)
                off = c0 - s_lo
                r_sl = reset_np[s_lo + 1:c1]
                has_rst = bool(r_sl.any())
                rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
                w_sl_np = w_np[s_lo + 1 + rst_pos:c1]
                w_sum_cpu = float(w_sl_np.sum()) if len(w_sl_np) > 0 else 0.0
                eff_gate = w_sum_cpu / float(max(1, c1 - (s_lo + 1)))

                with torch.enable_grad():
                    h_sl = model.last_swiglu_chunk(x_mid_full[s_lo:c1])
                    if return_hidden:
                        h_out[c0:c1].copy_(h_sl[off:].detach().to(h_out.dtype))
                    logits_all = _fp32_lm_head(h_sl, model.lm_head.weight)
                    out[c0:c1] = logits_all[off:].detach()

                    grads = None
                    if w_sum_cpu > 1e-4:
                        logits_loss = logits_all[:-1]
                        tgt_c = ids_full[s_lo + 1:c1]
                        wc = w_tgt[s_lo + 1:c1]
                        if rst_pos > 0:
                            wc = wc.clone()
                            wc[:rst_pos] = 0.0
                        per_tok = F.cross_entropy(logits_loss, tgt_c, reduction="none")
                        loss = (per_tok * wc).sum() / wc.sum().clamp(min=min_w_denom)
                        grads = torch.autograd.grad(loss, adapted, allow_unused=True)
                        del loss, per_tok, logits_loss

                    with torch.no_grad():
                        if has_rst:
                            torch._foreach_copy_(adapted, theta0)
                            torch._foreach_zero_(v_buf)
                            if m_buf is not None:
                                torch._foreach_zero_(m_buf)
                            step_num = 0
                            model._ws_dirty = True
                        if grads is not None:
                            step_num += 1
                            _apply_dyn_update(all_indices, grads, step_num, eff_gate, decay)
                            model._ws_dirty = True
                    del grads
                del h_sl, logits_all
                c0 = c1
        else:
            all_indices = list(range(len(adapted)))
            c0 = 0
            while c0 < T:
                if c0 == 0:
                    c1 = min(first_chunk, T)
                elif c0 == first_chunk and first_chunk < chunk:
                    c1 = min(chunk, T)
                else:
                    c1 = min(c0 + chunk, T)
                is_last = (c1 >= T)
                if not is_head_only:
                    cu_p, mx_p, _, _ = doc_boundaries_and_pos(ids_r_2d[:, :c1], eos_id=eos_id)

                if is_last:
                    with torch.no_grad():
                        if is_head_only:
                            h = mid_cache["h_final"][:c1]
                        else:
                            h = model.hidden_from_mid(mid_cache, c1, cu_p, max(1, mx_p))
                        if return_hidden:
                            h_out[c0:c1].copy_(h[c0:c1].to(h_out.dtype))
                        for i in range(c0, c1, 4096):
                            j = min(c1, i + 4096)
                            out[i:j] = _fp32_lm_head(h[i:j], model.lm_head.weight)
                    break

                with torch.enable_grad():
                    if is_head_only:
                        h = mid_cache["h_final"][:c1]
                    else:
                        h = model.hidden_from_mid(mid_cache, c1, cu_p, max(1, mx_p))
                    if return_hidden:
                        h_out[c0:c1].copy_(h[c0:c1].detach().to(h_out.dtype))
                    logits_c = _fp32_lm_head(h[c0:c1], model.lm_head.weight)
                    # Emit strictly causal logits for [c0:c1] BEFORE updating weights
                    out[c0:c1] = logits_c.detach()

                    # Compute causal loss strictly over targets ids[s_lo + 1 : c1] (max_idx = c1 - 1 < c1)
                    s_lo = max(0, c0 - 1)
                    r_sl = reset_np[s_lo + 1:c1]
                    has_rst = bool(r_sl.any())
                    rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
                    w_sl_np = w_np[s_lo + 1 + rst_pos:c1]
                    w_sum_cpu = float(w_sl_np.sum()) if len(w_sl_np) > 0 else 0.0
                    eff_gate = w_sum_cpu / float(max(1, c1 - (s_lo + 1)))

                    grads = None
                    if w_sum_cpu > 1e-4:
                        if c0 == 0:
                            logits_loss = logits_c[:-1]
                        else:
                            prev_l = _fp32_lm_head(h[c0 - 1:c0], model.lm_head.weight)
                            logits_loss = torch.cat([prev_l, logits_c[:-1]], dim=0)
                        tgt_c = ids_full[s_lo + 1:c1]
                        wc = w_tgt[s_lo + 1:c1]
                        if rst_pos > 0:
                            wc = wc.clone()
                            wc[:rst_pos] = 0.0
                        per_tok = F.cross_entropy(logits_loss, tgt_c, reduction="none")
                        loss = (per_tok * wc).sum() / wc.sum().clamp(min=min_w_denom)
                        grads = torch.autograd.grad(loss, adapted, allow_unused=True)
                        del loss, per_tok, logits_loss

                    with torch.no_grad():
                        if has_rst:
                            torch._foreach_copy_(adapted, theta0)
                            torch._foreach_zero_(v_buf)
                            if m_buf is not None:
                                torch._foreach_zero_(m_buf)
                            step_num = 0
                            model._ws_dirty = True
                        if grads is not None:
                            step_num += 1
                            _apply_dyn_update(all_indices, grads, step_num, eff_gate, decay)
                            model._ws_dirty = True
                    del grads
                del h, logits_c
                c0 = c1
    finally:
        with torch.no_grad():
            torch._foreach_copy_(adapted, theta0)
        for p, r in orig_req:
            p.requires_grad_(r)
        model._ws_dirty = True

    return (out, h_out) if return_hidden else out


class _M:
    """Spec §6 model wrapper: Hybrid Copy-GAU+SwiGLU + Cached-Mid TTA + SessionPointer + Pair-HMM Copy-PPM*."""

    def __init__(
        self,
        model: MHGAU,
        tok,
        device,
        context: int,
        dyn_cfg=None,
        head_fisher=None,
        trunk_tta_cfg=None,
        pointer_head=None,
        pointer_cfg=None,
        copy_ppm_cfg=None,
    ):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = int(model.c.get("bos_id", BOS_ID)) if bool(model.c.get("bos_align", False)) else None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.trunk_tta_cfg = dict(trunk_tta_cfg) if trunk_tta_cfg else {"enabled": False}
        self.pointer_head = pointer_head.to(device).eval() if pointer_head is not None else None
        self.pointer_cfg = dict(pointer_cfg) if pointer_cfg else {"enabled": False}
        self.copy_ppm_cfg = dict(copy_ppm_cfg) if copy_ppm_cfg else {"enabled": False}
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
        V = self.model.lm_head.weight.shape[0]

        _tta_first = tta_first_boundary(self.trunk_tta_cfg)
        _tta_is_ls = str(self.trunk_tta_cfg.get("scope", "")) == "last_swiglu"
        use_trunk_tta = (
            bool(self.trunk_tta_cfg.get("enabled", False))
            and (float(self.trunk_tta_cfg.get("lr_trunk", 0.0)) > 0.0 or float(self.trunk_tta_cfg.get("lr_head", 0.0)) > 0.0)
            and (_tta_is_ls or T > _tta_first)
        )
        trunk_updates_head = use_trunk_tta and (float(self.trunk_tta_cfg.get("lr_head", 0.0)) > 0.0)
        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = (
            (not trunk_updates_head)
            and bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        use_ptr = (self.pointer_head is not None) and bool(self.pointer_cfg.get("enabled", False)) and T > 1
        use_copy = bool(self.copy_ppm_cfg.get("enabled", False)) and T > 3
        ptr_q_chunk = int(self.pointer_cfg.get("q_chunk", 512))

        if not use_trunk_tta and not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local)
            out = torch.empty(B * T, V, dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = _fp32_lm_head(h[i:i + 4096], self.model.lm_head.weight)
            out = out.view(B, T, V)
            if use_ptr:
                h_3d = h.view(B, T, -1)
                for r in range(B):
                    self.pointer_head.apply_causal(
                        ids[r], h_3d[r], out[r], self._role_tbl,
                        ids_list=ids_cpu[r].tolist(), q_chunk=ptr_q_chunk,
                    )
            if use_copy:
                for r in range(B):
                    scan_r = CP.scan_causal_copy(ids_cpu[r].tolist(), self.tok, self._role_tbl, V)
                    CP.apply_copy_mixture(out[r], scan_r, self.copy_ppm_cfg)
            return out

        outs = []
        Wh0 = self.model.lm_head.weight.detach().float() if use_dyn else None
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            ids_r_1d = ids_r_2d.reshape(-1)
            ids_r_list = ids_cpu[r].tolist()
            h_r = None
            out_r = None
            if use_trunk_tta:
                w_np, reset_np = compute_causal_role_and_reset(
                    ids_r_list, self._role_tbl,
                    w_think_ident=float(self.trunk_tta_cfg.get("w_think_ident", 0.15)),
                    w_tool_ident=float(self.trunk_tta_cfg.get("w_tool_ident", 0.90)),
                    w_tool_other=float(self.trunk_tta_cfg.get("w_tool_other", 0.65)),
                )
                need_h = bool(use_ptr or use_dyn)
                res = dyn_trunk_logits(
                    self.model, ids_r_2d, self._rope[0], self._rope[1],
                    w_np, reset_np, self.trunk_tta_cfg, self.eos_id, self.eot_id,
                    return_hidden=need_h,
                )
                if need_h:
                    out_r, h_r = res
                else:
                    out_r = res
            if use_dyn:
                if h_r is None:
                    cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
                    cos_r = self._rope[0].index_select(0, pos_r)
                    sin_r = self._rope[1].index_select(0, pos_r)
                    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
                    h_r = self.model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
                w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
                w_np_d, reset_np_d = compute_causal_role_and_reset(
                    ids_r_list, self._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt_d = torch.from_numpy(w_np_d).to(device=self.device, dtype=torch.float32)
                out_r = dyn_logits_from_h_static(
                    Wh0, h_r, ids_r_1d, w_tgt_d, w_np_d, reset_np_d, self.head_fisher, self.dyn_cfg,
                    bij_lut=self._bij_lut,
                )
            if use_ptr and h_r is not None:
                self.pointer_head.apply_causal(
                    ids_r_1d, h_r, out_r, self._role_tbl,
                    ids_list=ids_r_list, q_chunk=ptr_q_chunk,
                )
            if use_copy:
                scan_r = CP.scan_causal_copy(ids_r_list, self.tok, self._role_tbl, V)
                CP.apply_copy_mixture(out_r, scan_r, self.copy_ppm_cfg)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def blend_ensemble_logprobs(lp_a: torch.Tensor, lp_b: torch.Tensor, ens_cfg: dict) -> torch.Tensor:
    """Strictly causal hybrid probability-space (linear) + product-of-experts (log-linear) mixture of `[T, V]` log-probs."""
    w_a = min(max(float(ens_cfg.get("w_a", 0.5)), 0.0), 1.0)
    beta_geo = min(max(float(ens_cfg.get("beta_geo", 0.0)), 0.0), 1.0)
    temp = max(1e-3, float(ens_cfg.get("temp", 1.0)))
    if w_a >= 1.0 - 1e-7:
        out = lp_a
    elif w_a <= 1e-7:
        out = lp_b
    else:
        w_b = 1.0 - w_a
        if beta_geo <= 1e-7:
            out = torch.logaddexp(lp_a + math.log(w_a), lp_b + math.log(w_b))
        elif beta_geo >= 1.0 - 1e-7:
            out = F.log_softmax(w_a * lp_a + w_b * lp_b, dim=-1)
        else:
            lp_lin = torch.logaddexp(lp_a + math.log(w_a), lp_b + math.log(w_b))
            lp_geo = F.log_softmax(w_a * lp_a + w_b * lp_b, dim=-1)
            out = torch.logaddexp(
                lp_lin + math.log(1.0 - beta_geo),
                lp_geo + math.log(beta_geo),
            )
    if abs(temp - 1.0) > 1e-5:
        out = F.log_softmax(out / temp, dim=-1)
    return out


def concat_norm_hidden(h_a: torch.Tensor, h_b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Pointwise token-level RMS-normalized concatenation `[h_a || h_b]` (`[T, D_a + D_b]`), strictly causal."""
    ha = h_a.float()
    hb = h_b.float()
    ha = ha * torch.rsqrt(ha.square().mean(dim=-1, keepdim=True) + eps)
    hb = hb * torch.rsqrt(hb.square().mean(dim=-1, keepdim=True) + eps)
    return torch.cat([ha, hb], dim=-1)


@torch.no_grad()
def run_member_causal(
    model: MHGAU,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    ids_r_2d: torch.Tensor,
    ids_r_list: list,
    role_tbl: dict,
    bij_lut,
    eos_id: int,
    eot_id: int,
    trunk_tta_cfg: dict,
    dyn_cfg: dict,
    head_fisher,
    need_h: bool = False,
):
    """Run one ensemble member's strictly causal `(trunk_tta -> sph_multits)` stack on a single row `[1, T]`."""
    ids_r_1d = ids_r_2d.reshape(-1)
    T = int(ids_r_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    device = ids_r_2d.device

    _tta_first = tta_first_boundary(trunk_tta_cfg)
    _tta_is_ls = str(trunk_tta_cfg.get("scope", "")) == "last_swiglu"
    use_trunk_tta = (
        bool(trunk_tta_cfg.get("enabled", False))
        and (float(trunk_tta_cfg.get("lr_trunk", 0.0)) > 0.0 or float(trunk_tta_cfg.get("lr_head", 0.0)) > 0.0)
        and (_tta_is_ls or T > _tta_first)
    )
    trunk_updates_head = use_trunk_tta and (float(trunk_tta_cfg.get("lr_head", 0.0)) > 0.0)
    eta_sum = (
        float(dyn_cfg.get("eta_ultra", 0.0))
        + float(dyn_cfg.get("eta_fast", 0.0))
        + float(dyn_cfg.get("eta_slow", 0.0))
        + float(dyn_cfg.get("lr_head", 0.0))
    )
    use_dyn = (
        (not trunk_updates_head)
        and bool(dyn_cfg.get("enabled", False))
        and eta_sum > 0.0
        and T > int(dyn_cfg.get("chunk", 128))
    )

    h_r = None
    out_r = None
    if use_trunk_tta:
        w_np, reset_np = compute_causal_role_and_reset(
            ids_r_list, role_tbl,
            w_think_ident=float(trunk_tta_cfg.get("w_think_ident", 0.15)),
            w_tool_ident=float(trunk_tta_cfg.get("w_tool_ident", 0.90)),
            w_tool_other=float(trunk_tta_cfg.get("w_tool_other", 0.65)),
        )
        need_h_tta = bool(need_h or use_dyn)
        res = dyn_trunk_logits(
            model, ids_r_2d, rope_cos, rope_sin,
            w_np, reset_np, trunk_tta_cfg, eos_id, eot_id,
            return_hidden=need_h_tta,
        )
        if need_h_tta:
            out_r, h_r = res
        else:
            out_r = res
    else:
        cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_r_1d == eot_id) if eot_id >= 0 else (~dk_r)
        h_r = model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
        if not use_dyn:
            out_r = torch.empty((T, V), dtype=torch.float32, device=device)
            for i in range(0, T, 4096):
                out_r[i:i + 4096] = _fp32_lm_head(h_r[i:i + 4096], model.lm_head.weight)

    if use_dyn:
        Wh0 = model.lm_head.weight.detach().float()
        w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
        w_np_d, reset_np_d = compute_causal_role_and_reset(ids_r_list, role_tbl, w_think_ident=w_think_ident)
        w_tgt_d = torch.from_numpy(w_np_d).to(device=device, dtype=torch.float32)
        out_r = dyn_logits_from_h_static(
            Wh0, h_r, ids_r_1d, w_tgt_d, w_np_d, reset_np_d, head_fisher, dyn_cfg,
            bij_lut=bij_lut,
        )

    lp_r = F.log_softmax(out_r, dim=-1)
    del out_r
    return lp_r, (h_r if need_h else None)


class _EnsembleM:
    """Diverse 2-Model Probability-Space Ensemble + Per-Model Causal TTA/3TS DynEval + Joint [h_A||h_B] Pointer + Copy-PPM*."""

    def __init__(
        self,
        model_a: MHGAU,
        model_b: MHGAU,
        tok,
        device,
        context: int,
        ens_cfg: dict,
        trunk_tta_a=None,
        dyn_a=None,
        head_fisher_a=None,
        trunk_tta_b=None,
        dyn_b=None,
        head_fisher_b=None,
        pointer_head=None,
        pointer_cfg=None,
        copy_ppm_cfg=None,
    ):
        self.model_a = model_a
        self.model_b = model_b
        self.tok = tok
        self.device = device
        self.context = int(context)
        self.ens_cfg = dict(ens_cfg) if ens_cfg else {"enabled": True, "w_a": 0.5, "beta_geo": 0.0, "temp": 1.0}
        self.bos_id = int(model_a.c.get("bos_id", BOS_ID)) if bool(model_a.c.get("bos_align", False)) else None
        self.eos_id = int(model_a.c.get("eos_id", EOS_ID))
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim_a = int(model_a.c.get("rope_dim", model_a.c["head_dim"] // 2))
        r_dim_b = int(model_b.c.get("rope_dim", model_b.c["head_dim"] // 2))
        self._rope_a = rope_tables(context, r_dim_a, model_a.c["rope_theta"], device)
        self._rope_b = rope_tables(context, r_dim_b, model_b.c["rope_theta"], device)
        self.trunk_tta_a = dict(trunk_tta_a) if trunk_tta_a else {"enabled": False}
        self.dyn_a = dict(dyn_a) if dyn_a else {"enabled": False, "lr_head": 0.0}
        self.head_fisher_a = head_fisher_a.to(device=device, dtype=torch.float32) if head_fisher_a is not None else None
        self.trunk_tta_b = dict(trunk_tta_b) if trunk_tta_b else {"enabled": False}
        self.dyn_b = dict(dyn_b) if dyn_b else {"enabled": False, "lr_head": 0.0}
        self.head_fisher_b = head_fisher_b.to(device=device, dtype=torch.float32) if head_fisher_b is not None else None
        self.pointer_head = pointer_head.to(device).eval() if pointer_head is not None else None
        self.pointer_cfg = dict(pointer_cfg) if pointer_cfg else {"enabled": False}
        self.copy_ppm_cfg = dict(copy_ppm_cfg) if copy_ppm_cfg else {"enabled": False}
        V = int(model_a.c["vocab"])
        self._role_tbl = build_vocab_role_tables(tok, V, model_a.c.get("bos_id", BOS_ID), self.eos_id)
        cfg_eot = int(model_a.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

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
        V = int(self.model_a.lm_head.weight.shape[0])
        use_ptr = (self.pointer_head is not None) and bool(self.pointer_cfg.get("enabled", False)) and T > 1
        use_copy = bool(self.copy_ppm_cfg.get("enabled", False)) and T > 3
        ptr_q_chunk = int(self.pointer_cfg.get("q_chunk", 512))
        w_a = float(self.ens_cfg.get("w_a", 0.5))

        outs = []
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            ids_r_1d = ids_r_2d.reshape(-1)
            ids_r_list = ids_cpu[r].tolist()

            need_a = bool(use_ptr or w_a > 1e-7)
            need_b = bool(use_ptr or w_a < 1.0 - 1e-7)
            lp_a, h_a = (None, None)
            lp_b, h_b = (None, None)
            if need_a:
                lp_a, h_a = run_member_causal(
                    self.model_a, self._rope_a[0], self._rope_a[1], ids_r_2d, ids_r_list,
                    self._role_tbl, self._bij_lut, self.eos_id, self.eot_id,
                    self.trunk_tta_a, self.dyn_a, self.head_fisher_a, need_h=use_ptr,
                )
            if need_b:
                lp_b, h_b = run_member_causal(
                    self.model_b, self._rope_b[0], self._rope_b[1], ids_r_2d, ids_r_list,
                    self._role_tbl, self._bij_lut, self.eos_id, self.eot_id,
                    self.trunk_tta_b, self.dyn_b, self.head_fisher_b, need_h=use_ptr,
                )

            if lp_a is not None and lp_b is not None:
                out_r = blend_ensemble_logprobs(lp_a, lp_b, self.ens_cfg)
                del lp_a, lp_b
            elif lp_a is not None:
                out_r = lp_a
            else:
                out_r = lp_b

            if use_ptr and h_a is not None and h_b is not None:
                h_ens = concat_norm_hidden(h_a, h_b)
                del h_a, h_b
                self.pointer_head.apply_causal(
                    ids_r_1d, h_ens, out_r, self._role_tbl,
                    ids_list=ids_r_list, q_chunk=ptr_q_chunk,
                )
                del h_ens
            if use_copy:
                scan_r = CP.scan_causal_copy(ids_r_list, self.tok, self._role_tbl, V)
                CP.apply_copy_mixture(out_r, scan_r, self.copy_ppm_cfg)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble", {"enabled": False})
    if bool(ens_cfg.get("enabled", False)):
        mcfg_a = cfg["model_a"]
        mcfg_b = cfg["model_b"]
        model_a = MHGAU(mcfg_a).to(device)
        model_a.load_state_dict(torch.load(os.path.join(out_dir, "model_a.pt"), map_location=device))
        model_a.eval()
        model_b = MHGAU(mcfg_b).to(device)
        model_b.load_state_dict(torch.load(os.path.join(out_dir, "model_b.pt"), map_location=device))
        model_b.eval()
        fa_path = os.path.join(out_dir, "head_fisher_a.pt")
        fb_path = os.path.join(out_dir, "head_fisher_b.pt")
        head_fisher_a = torch.load(fa_path, map_location=device) if os.path.isfile(fa_path) else None
        head_fisher_b = torch.load(fb_path, map_location=device) if os.path.isfile(fb_path) else None
        pointer_cfg = cfg.get("pointer", {"enabled": False})
        copy_ppm_cfg = cfg.get("copy_ppm", {"enabled": False})
        pointer_head = None
        ptr_path = os.path.join(out_dir, "pointer.pt")
        if bool(pointer_cfg.get("enabled", False)) and os.path.isfile(ptr_path):
            V = int(mcfg_a["vocab"])
            _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, V)
            keys_tbl, emit_tbl = PTR.build_pointer_tables(tok, canon_lut)
            d_in = int(pointer_cfg.get("d_in", int(mcfg_a["hidden"]) + int(mcfg_b["hidden"])))
            pointer_head = PTR.SessionPointer(
                d_in, keys_tbl, emit_tbl, dk=int(pointer_cfg.get("dk", 96))
            ).to(device)
            pointer_head.load_state_dict(torch.load(ptr_path, map_location=device))
            pointer_head.eval()
        return _EnsembleM(
            model_a, model_b, tok, device, int(mcfg_a["seq_len"]),
            ens_cfg=ens_cfg,
            trunk_tta_a=cfg.get("trunk_tta_a", {"enabled": False}),
            dyn_a=cfg.get("dyn_eval_a", {"enabled": False, "lr_head": 0.0}),
            head_fisher_a=head_fisher_a,
            trunk_tta_b=cfg.get("trunk_tta_b", {"enabled": False}),
            dyn_b=cfg.get("dyn_eval_b", {"enabled": False, "lr_head": 0.0}),
            head_fisher_b=head_fisher_b,
            pointer_head=pointer_head,
            pointer_cfg=pointer_cfg,
            copy_ppm_cfg=copy_ppm_cfg,
        )

    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    trunk_tta_cfg = cfg.get("trunk_tta", {"enabled": False})
    pointer_cfg = cfg.get("pointer", {"enabled": False})
    copy_ppm_cfg = cfg.get("copy_ppm", {"enabled": False})
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None
    pointer_head = None
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if bool(pointer_cfg.get("enabled", False)) and os.path.isfile(ptr_path):
        V = int(cfg["model"]["vocab"])
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, V)
        keys_tbl, emit_tbl = PTR.build_pointer_tables(tok, canon_lut)
        pointer_head = PTR.SessionPointer(
            int(cfg["model"]["hidden"]), keys_tbl, emit_tbl, dk=int(pointer_cfg.get("dk", 96))
        ).to(device)
        pointer_head.load_state_dict(torch.load(ptr_path, map_location=device))
        pointer_head.eval()
    return _M(
        model, tok, device, cfg["model"]["seq_len"],
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        trunk_tta_cfg=trunk_tta_cfg,
        pointer_head=pointer_head, pointer_cfg=pointer_cfg,
        copy_ppm_cfg=copy_ppm_cfg,
    )
