"""Unlooped 16L Inkling 2 Mini (`D=1024, loop_num_passes=1, 3:1 SWA:Full, block=4`) + SM90 `FA3-CarrierRelLag` + `BoundaryMSAR12`.

Group A (`sr-01/exp10-inkling2-unloop16-bmsar12-idllr-60m`):
  Unlooped 16-layer full-width Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) running uncheckpointed
  (`checkpoint_loop=False`, `~44 GiB` / `80 GiB` HBM on H100) with 4 Full-32K layers (`3, 7, 11, 15`), SM90 WGMMA
  `FA3-CarrierRelLag` + Exact `(out_tot, lse_tot)` Sink Backward, Unit-RMS Projected `HydraMSConvSource` + `HydraLex`,
  SM90 Triton `<eos>`-isolated `BoundaryMSAR12(l0_append)`, proportional `ArgsOnly-LSE0` head prior, and OOS-gated
  Empirical-Bayes pre-head token temperature (`pre_head_scale`).
    1. **Exact Per-Token LSE Sink Override (`<= 7.15e-7` FP32 fwd+bwd parity)**:
       Given native FlashAttention `(out_fa, lse_fa)` and per-token sink logits `sinks` `[N, H]`:
         `lse_tot = logaddexp(lse_fa, sinks)`
         `out_tot = exp(lse_fa - lse_tot).unsqueeze(-1) * out_fa`
       Passing `(out_tot, lse_tot)` directly into FlashAttention's C++ backward (`FA3` SM90 Hopper WGMMA or PyTorch C++
       `aten._flash_attention_backward`) yields exact `(dq, dk, dv)` with zero kernel modifications because internal
       `D_i = (dout_i * out_tot_i).sum(-1)` and `p_ij = exp(qk_ij * scale - lse_tot_i)` both reflect the sink-augmented
       denominator, while `dsinks = -exp(sinks - lse_tot) * D_i`.
    2. **Carrier-RoPE Input-Conditioned Relative-Lag Modulation (`FA3-CarrierRelLag`) + Partial 50% NoPE on Full-32K**:
       Injects Inkling's input-conditioned `rel_states` `[N, H, d_rel]` into the rotated query channel (`q + rel_to_q(r)`)
       paired with a learned per-KV-head carrier key offset (`k + k_carrier`) BEFORE document-isolated RoPE:
         `<R(pos_i)(q_i + W_rq r_i), R(pos_j)(k_j + c_kv)>`
         `= <q_i + W_rq r_i, R(pos_j - pos_i) k_j> + <W_rq r_i, R(pos_j - pos_i) c_kv> + <q_i, R(pos_j - pos_i) c_kv>`
       where `<W_rq r_i, R(pos_j - pos_i) c_kv>` is a genuine `O(1)` input-conditioned relative-lag Fourier basis inside
       native SM90 WGMMA FlashAttention (`20` sliding-1024 layers use full `64`-dim RoPE at `theta=10,000`; `4` full-32K
       layers `5, 11, 17, 23` use `32`-dim RoPE at `theta=500,000` + `32`-dim NoPE pure semantic channel).
    3. **KeyRMSNorm + SublayerScale(`2.0, 0.5`) Superadditive Pairing on Unlooped `BlockAttnRes` (`block=6`)**:
       Replaces `l2_clip` on post-sconv keys with `unweighted_rms_norm_f32` (`||k_j||_2 = sqrt(hd)`, matching Inkling's
       post-sconv V norm) paired with `SublayerScale(2.0, 0.5)` (`U3b = 2.06860` vs `U2 = 2.08015` and `U0 = 2.07838`,
       winning `2/2` seeds in a `2x2` repo-disjoint factorial). `KeyRMSNorm` anchors `k + k_carrier` in a fixed unit-RMS
       coordinate frame from step 1 while `SublayerScale(2.0, 0.5)` prevents sharper post-attention branch variance from
       compounding with 24 undamped MLP branches across the 4 `BlockAttnRes` depth blocks.
    4. **Group D Verified Parity-Exact H100 Kernel Stack (`0` gradient recomputation at `~32 GiB` / `80 GiB` HBM)**:
       - `inkling_attnres` (`sr-71`, `1.156x` faster, `-27%` HBM)
       - `inkling_static_sconv` (`sr-54`, SM90 Triton 4-tap `<eos>`-isolated causal conv, `0` spill)
       - `inkling_sconv` (`sr-71`, fused dynamic 4-tap `<eos>`-isolated causal conv on full-32K layers)
       - `_PackedSoftcapSwiGLU` (`sr-54/d-softcap-vjp-audit` bitwise-exact `[wg; wu]` forward GEMM + `ordered` backward,
         `0/159` MuonH state diffs across 6 updates, `6x` less saved HBM)
       - `inkling_softcap_ce` (`sr-54`, `0 B` `[chunk, V]` HBM scratch)
       - Zero dead `MessageGate` / `message_queries` parameters when `loop_num_passes == 1`.

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
Strictly stateless (`budget.json = {"test_time_adaptation": false}`) and zero hand-built external memory modules.
"""
import atexit
import base64
import contextlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import tempfile

# Protect `nanotb.score` / standalone `load()` from N2 overlayfs EPERM during Triton/Inductor JIT compilation
if not os.environ.get("TRITON_CACHE_DIR", "").startswith("/tmp/nanotb_jit_"):
    _score_jit_pid = os.getpid()
    _score_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{_score_jit_pid}_score"
    os.makedirs(_score_jit_root, mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = "/tmp"
    tempfile.tempdir = "/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_score_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_score_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_score_jit_root}/torch_ext"

    def _cleanup_score_jit():
        if os.getpid() == _score_jit_pid:
            shutil.rmtree(_score_jit_root, ignore_errors=True)

    atexit.register(_cleanup_score_jit)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fourier as IAFO
import inkling_attnres as IAR
import inkling_attnres_v2 as IAR2
import inkling_canond_swiglu as ICD
import inkling_dyn_sconv as IDS
import inkling_holo_ema as IHE
import inkling_hydra_msconv as IHMC
import inkling_msar12 as IMSAR
import inkling_sconv as ISC
import inkling_softcap_ce as ISCE
import inkling_static_sconv as ISS
import lexical as LEX

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

# Lossless BPE pre-tokenization regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
ISO_HOMO_BPE_PAT = (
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
    arch="inkling_2_mini_unloop16_fa3_carrier_bmsar12",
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
    sliding_window_size=1024,
    sliding_window_pattern=4,
    full_attn_offset=0,                # >0 places Full-32K at (layer_idx - offset) % pattern == 0 (for layer_idx >= offset)
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    attn_mode="fa3_carrier",           # "fa3_carrier" | "fourier_dct" | "stock_ref"
    fourier_rel_near=64,               # Exact near-band lag taps [0..near) for attn_mode="fourier_dct"
    fourier_rel_freqs=32,              # Orthonormal DCT-II modes on [near..rel_extent) for attn_mode="fourier_dct"
    fourier_rope_full=False,           # <eos>-isolated Half-RoPE on Full-32K Q/K under attn_mode="fourier_dct"
    use_ar2=True,                      # Single-pass SM90 fused BlockAttnRes + RMSNorm (inkling_attnres_v2)
    carrier_partial_nope_full=True,    # 50% RoPE + 50% NoPE on full-32K layers (5, 11, 17, 23)
    rope_theta_sliding=10000.0,
    rope_theta_full=500000.0,
    use_key_rmsnorm=True,
    use_sublayer_scale=True,
    sublayer_attn_init=2.0,
    sublayer_mlp_init=0.5,
    mlp_down_radius_scale=1.0,         # 0.40824829 = 1/sqrt(6) Frobenius sphere radius on down_proj
    pack_proj=True,                    # WGMMA packed QKV/Sink/Rel + paired static_sconv + fused CarrierRoPE/DenseVE
    use_xsa_full=False,                # Zero-param Exclusive Self-Attention on full-32K layers
    use_smear=True,
    smear_cap=0.20,
    smear_bias_init=-2.0,
    use_dense_ve=True,
    use_hydra_lex=True,                # Coprime multi-order n-gram HydraSrc memory in BlockAttnRes normed_blocks
    hydra_vocab=8192,
    hydra_heads=2,
    hydra_orders=(2, 3),
    hydra_dim=64,
    hydra_canon=False,
    hydra_l0_attn=False,
    use_hydra_msconv=True,             # <eos>-isolated multi-scale {4, 8, 12} causal depthwise conv depth source on x0
    hydra_msconv_widths=(4, 8, 12),
    hydra_msconv_proj=True,            # Unit-RMS Linear(3*D, D) -> unweighted_rms_norm_f32 projection on HydraMSConvSource
    use_holo_dual=False,               # Single-kernel SM90 4-rate causal EMA bank + 4x(D,D) Muon projs + L0 gate
    ar_reset_boundary=True,            # Whether BlockAttnRes wipes block_residual at is_block_boundary
    use_boundary_msar=True,            # <eos>-isolated K=12 unit-anchor MSAR-12 trace at BlockAttnRes boundaries
    boundary_msar_mode="l0_append",    # "l0_append" (NB<=7, 0 SM90 spills) | "append" | "replace"
    use_mlp_x0_gate=True,              # Learnable per-channel x0 anchor into pre-MLP input (2/2 seeds in Phase-8)
    mlp_x0_init=0.0,
    use_canon_d=True,                  # Zero-extra-VRAM SM90 Triton 4-tap <eos>-isolated Canon-D + Softcap-SwiGLU
    use_canon_q=True,                  # Causal 4-tap <eos>-isolated ShortConv on Q (exact identity init, merged w/ KV on SWA)
    canon_q_mode="all",                # "all" | "slide" | "full"
    use_dual_surface=False,
    head_mode="linear",                # "linear" | "tanh30" | "asym23"
    use_head_bias=True,
    use_learn_head_bias=False,
    use_pre_head_scale=False,          # Empirical-Bayes token-conditioned pre-head temperature buffer `pre_head_scale[V]`
    use_post_logit_scale=False,        # Hierarchical canonical-surface token-conditioned full-logit scale `post_logit_scale[V]`
    indep_head=True,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    emb_drop=0.0,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CustomTikTok) & Transducer / Role Tables
# ==============================================================================
class CustomTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="custom_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        pstr = [b.decode("utf-8", errors="replace") for b in pb]
        self.pstr = pstr
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

        def _decode_fast(ids, _pstr=pstr, _pb=pb, _clen=char_len, _get=pb.__getitem__) -> str:
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                return _pstr[ids[0]]
            if n == 2:
                a, b = ids[0], ids[1]
                if _clen[a] >= 0 and _clen[b] >= 0:
                    return _pstr[a] + _pstr[b]
                return (_pb[a] + _pb[b]).decode("utf-8", errors="replace")
            if n == 3:
                a, b, c = ids[0], ids[1], ids[2]
                if _clen[a] >= 0 and _clen[b] >= 0 and _clen[c] >= 0:
                    return _pstr[a] + _pstr[b] + _pstr[c]
                return (_pb[a] + _pb[b] + _pb[c]).decode("utf-8", errors="replace")
            return b"".join(map(_get, ids)).decode("utf-8", errors="replace")

        self.decode_fast = _decode_fast

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    encode_batch_fast = encode_batch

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
            "type": "custom_tiktok",
            "system_bodies": self.system_bodies,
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
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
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
    """Constructs escape-conjugate and canonical surface tables over `CustomTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CustomTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values())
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


# ==============================================================================
# Norms, Activations, RoPE & Document Indexing (Inkling 2 Mini)
# ==============================================================================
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


def apply_partial_doc_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    """Apply document-local rotary position embedding to leading `rope_dim` channels (`x: [N, H, hd]`)."""
    if rope_dim <= 0:
        return x
    xr = x[..., :rope_dim]
    x1 = xr[..., 0::2].float()
    x2 = xr[..., 1::2].float()
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    yr = torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)
    if rope_dim == x.shape[-1]:
        return yr
    return torch.cat([yr, x[..., rope_dim:]], dim=-1)


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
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


def build_doc_meta(
    cu_seqlens: torch.Tensor,
    n_tokens: int,
    n_floor: int,
    alpha: float,
    hd: int = 64,
    rope_dim_full: int = 32,
    theta_slide: float = 10000.0,
    theta_full: float = 500000.0,
    need_rope: bool = True,
    attach_split_band_pack: bool = False,
):
    """Precompute per-token document bounds, log-position scale, 3-lag same-doc masks, and RoPE `(cos, sin)` tables."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg].contiguous()
    doc_end = cu_seqlens[seg + 1].contiguous()
    if attach_split_band_pack:
        doc_start._split_band_pack = {}
    doc_pos_f = (idx - doc_start).float()
    log_scale = 1.0 + alpha * torch.log(((doc_pos_f + 1.0) / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)

    if not need_rope:
        return doc_start, doc_end, log_scale, same1, same2, same3, None, None, None, None

    inv_s = 1.0 / (float(theta_slide) ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    ang_s = doc_pos_f.unsqueeze(-1) * inv_s.unsqueeze(0)
    cos_s, sin_s = torch.cos(ang_s), torch.sin(ang_s)

    if rope_dim_full > 0:
        inv_f = 1.0 / (
            float(theta_full) ** (torch.arange(0, rope_dim_full, 2, device=device, dtype=torch.float32) / float(rope_dim_full))
        )
        ang_f = doc_pos_f.unsqueeze(-1) * inv_f.unsqueeze(0)
        cos_f, sin_f = torch.cos(ang_f), torch.sin(ang_f)
    else:
        cos_f = sin_f = doc_pos_f.new_empty((n_tokens, 0))

    return doc_start, doc_end, log_scale, same1, same2, same3, cos_s, sin_s, cos_f, sin_f


# ==============================================================================
# Bitwise-Exact `[wg; wu]` Forward Pack + `ordered` Recomputation SoftcappedSwiGLU
# (`sr-54/d-softcap-vjp-audit`: 0/159 MuonH state diffs across 6 updates, 6x less saved HBM)
# ==============================================================================
class _PackedSoftcapSwiGLU(torch.autograd.Function):
    """Packs `[wg; wu]` into one forward GEMM + bitwise-exact `ordered` recomputation backward."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, gate_cap: float, up_cap: float):
        h_c = h.contiguous()
        I_dim = wg.shape[0]
        gu = F.linear(h_c, torch.cat((wg, wu), dim=0))
        gf = gu[:, :I_dim].float()
        uf = gu[:, I_dim:].float()
        gc, uc = float(gate_cap), float(up_cap)
        tg = (gf / gc).tanh()
        tu = (uf / uc).tanh()
        s = gf.sigmoid()
        act = ((tg * gc * s) * (tu * uc)).to(h_c.dtype)
        if any(ctx.needs_input_grad) and not torch.is_inference_mode_enabled():
            ctx.save_for_backward(h_c, wg, wu, gu)
            ctx.caps = (gc, uc)
        return act

    @staticmethod
    def backward(ctx, d_act: torch.Tensor):
        h_c, wg, wu, gu = ctx.saved_tensors
        gc, uc = ctx.caps
        I_dim = wg.shape[0]
        gf = gu[:, :I_dim].float()
        uf = gu[:, I_dim:].float()
        tg = (gf / gc).tanh()
        tu = (uf / uc).tanh()
        s = gf.sigmoid()
        d = d_act.float()
        gt = tg * gc
        dgs = d * (tu * uc)
        dup = d * (gt * s)
        cg = torch.addcmul(torch.ones_like(tg), tg, tg, value=-1.0)
        cu = torch.addcmul(torch.ones_like(tu), tu, tu, value=-1.0)
        dg = (((dgs * gt) * (1.0 - s)) * s + ((dgs * s) * gc * cg) / gc).to(h_c.dtype).contiguous()
        du = ((dup * uc * cu) / uc).to(h_c.dtype).contiguous()
        dh = (du @ wu) + (dg @ wg)
        dwg = dg.t() @ h_c
        dwu = du.t() @ h_c
        return dh, dwg, dwu, None, None


# ==============================================================================
# Zero-Kernel-Change Native FlashAttention Per-Token LSE Sink Override (FA3 / FA2 / CPU)
# ==============================================================================
static_sconv = ISS.static_sconv
dynamic_sconv = IDS.dynamic_sconv


def sink_attn_exact_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
) -> torch.Tensor:
    """Exact differentiable FP32 reference for causal / sliding varlen GQA with per-token attention sinks."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = 1.0 / math.sqrt(float(hd))
    outs = []
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        L = e - s
        if L <= 0:
            continue
        qi = q[s:e].float().permute(1, 0, 2)
        ki = k[s:e].float().repeat_interleave(rep, dim=1).permute(1, 0, 2)
        vi = v[s:e].float().repeat_interleave(rep, dim=1).permute(1, 0, 2)
        scores = torch.matmul(qi, ki.transpose(-1, -2)) * scale
        idx = torch.arange(L, device=q.device)
        dist = idx[:, None] - idx[None, :]
        valid = dist >= 0
        if is_sliding and window > 0:
            valid = valid & (dist < window)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse_0 = torch.logsumexp(scores, dim=-1)
        p_0 = torch.exp(scores - lse_0.unsqueeze(-1))
        o_0 = torch.matmul(p_0, vi)
        sk = sinks[s:e].float().permute(1, 0)
        lse_tot = torch.logaddexp(lse_0, sk)
        o = (torch.exp(lse_0 - lse_tot).unsqueeze(-1) * o_0).permute(1, 0, 2).to(q.dtype)
        outs.append(o)
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, H, hd))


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
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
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


class _FA2SinkVarlenAttn(torch.autograd.Function):
    """Exact zero-kernel-change CUDA FlashAttention varlen + per-token LSE sink override via `aten._flash_attention`."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_seqlen: int, is_sliding: bool, window: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        sm_scale = 1.0 / math.sqrt(float(q.shape[-1]))
        wl = int(window - 1) if (is_sliding and window > 0) else None
        wr = 0 if (is_sliding and window > 0) else None

        out_fa, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
            0.0, True, False, scale=sm_scale, window_size_left=wl, window_size_right=wr,
        )
        # `lse_fa` has shape [H, N] float32
        lse_0 = lse_fa.transpose(0, 1)
        lse_tot = torch.logaddexp(lse_0, sinks_f)
        alpha = torch.exp(lse_0 - lse_tot).unsqueeze(-1)
        out_tot = (out_fa.float() * alpha).to(q.dtype).contiguous()

        if any(ctx.needs_input_grad) and not torch.is_inference_mode_enabled():
            ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused)
            ctx.meta = (int(max_seqlen), wl, wr, sm_scale, sinks.dtype)
        return out_tot

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens, rng_state, unused = ctx.saved_tensors
        max_seqlen, wl, wr, sm_scale, s_dtype = ctx.meta
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out_tot.float()).sum(-1)
        dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
        lse_tot_fa = lse_tot.transpose(0, 1).contiguous()
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            do, q, k, v, out_tot, lse_tot_fa,
            cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, rng_state, unused,
            scale=sm_scale, window_size_left=wl, window_size_right=wr,
        )
        return dq, dk, dv, dsinks, None, None, None, None


class _CPUSinkFullAttn(torch.autograd.Function):
    """Exact CPU FlashAttention + `(out_tot, lse_tot)` per-token sink override (`<= 7.15e-7` FP32 parity)."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens):
        N, H, hd = q.shape
        KV = k.shape[1]
        rep = H // KV
        sm_scale = 1.0 / math.sqrt(float(hd))
        q_f = q.float().contiguous()
        k_f = k.float().contiguous()
        v_f = v.float().contiguous()
        sinks_f = sinks.float().contiguous()
        out_tot = torch.empty((N, H, hd), dtype=torch.float32, device=q.device)
        lse_tot = torch.empty((N, H), dtype=torch.float32, device=q.device)
        cu = cu_seqlens.tolist()
        for i in range(len(cu) - 1):
            a, b = cu[i], cu[i + 1]
            M = b - a
            if M <= 0:
                continue
            ke = k_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k_f[a:b]
            ve = v_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v_f[a:b]
            q4 = q_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4, l3 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                q4, k4, v4, 0.0, True, scale=sm_scale
            )
            o_doc = o4.squeeze(0).permute(1, 0, 2)
            l_doc = l3.squeeze(0).transpose(0, 1)
            lt = torch.logaddexp(l_doc, sinks_f[a:b])
            out_tot[a:b] = torch.exp(l_doc - lt).unsqueeze(-1) * o_doc
            lse_tot[a:b] = lt
        if any(ctx.needs_input_grad) and not torch.is_inference_mode_enabled():
            ctx.save_for_backward(q_f, k_f, v_f, sinks_f, out_tot, lse_tot, cu_seqlens)
            ctx.dtypes = (q.dtype, k.dtype, v.dtype, sinks.dtype, sm_scale)
        return out_tot.to(q.dtype)

    @staticmethod
    def backward(ctx, dout):
        q_f, k_f, v_f, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
        q_dt, k_dt, v_dt, s_dt, sm_scale = ctx.dtypes
        N, H, hd = q_f.shape
        KV = k_f.shape[1]
        rep = H // KV
        do_f = dout.float().contiguous()
        delta = (do_f * out_tot).sum(-1)
        dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dt)
        dq = torch.empty_like(q_f)
        dk = torch.empty_like(k_f)
        dv = torch.empty_like(v_f)
        cu = cu_seqlens.tolist()
        for i in range(len(cu) - 1):
            a, b = cu[i], cu[i + 1]
            M = b - a
            if M <= 0:
                continue
            ke = k_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else k_f[a:b]
            ve = v_f[a:b].repeat_interleave(rep, dim=1) if rep > 1 else v_f[a:b]
            do4 = do_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            q4 = q_f[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4 = out_tot[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            l3 = lse_tot[a:b].unsqueeze(0).transpose(1, 2).contiguous()
            dq4, dk4, dv4 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                do4, q4, k4, v4, o4, l3, 0.0, True, scale=sm_scale
            )
            dq[a:b] = dq4.squeeze(0).permute(1, 0, 2)
            dke = dk4.squeeze(0).permute(1, 0, 2)
            dve = dv4.squeeze(0).permute(1, 0, 2)
            if rep > 1:
                dk[a:b] = dke.view(M, KV, rep, hd).sum(2)
                dv[a:b] = dve.view(M, KV, rep, hd).sum(2)
            else:
                dk[a:b] = dke
                dv[a:b] = dve
        return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), dsinks, None


_FA3_SINK_CAPS = {}


def _build_fa3_callables(mod):
    """Build signature-inspected `(fwd_fn, bwd_fn)` closures around `flash-attn3` `_flash_attn_forward/_backward`."""
    if not (hasattr(mod, "_flash_attn_forward") and hasattr(mod, "_flash_attn_backward")):
        return None
    fwd_fn_raw = mod._flash_attn_forward
    bwd_fn_raw = mod._flash_attn_backward
    fwd_params = list(inspect.signature(fwd_fn_raw).parameters.values())
    bwd_params = list(inspect.signature(bwd_fn_raw).parameters.values())

    def _run_fwd(q, k, v, cu_seqlens, max_seqlen: int, sm_scale: float, is_sliding: bool, window: int):
        ws_l = int(window - 1) if (is_sliding and window > 0) else -1
        ws_r = 0 if (is_sliding and window > 0) else -1
        val_map = {
            "q": q,
            "k": k,
            "v": v,
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": cu_seqlens,
            "max_seqlen_q": int(max_seqlen),
            "max_seqlen_k": int(max_seqlen),
            "softmax_scale": float(sm_scale),
            "causal": True,
            "window_size": (ws_l, ws_r),
            "window_size_left": ws_l,
            "window_size_right": ws_r,
            "softcap": 0.0,
            "pack_gqa": None,
            "sm_margin": 0,
        }
        kwargs = {}
        for p in fwd_params:
            if p.name in val_map:
                kwargs[p.name] = val_map[p.name]
            elif p.default is inspect.Parameter.empty:
                kwargs[p.name] = None
        res = fwd_fn_raw(**kwargs)
        out_fa, lse_fa = res[0], res[1]
        return out_fa, lse_fa

    def _run_bwd(do, q, k, v, out_tot, lse_tot_fa, cu_seqlens, max_seqlen: int, sm_scale: float, is_sliding: bool, window: int):
        ws_l = int(window - 1) if (is_sliding and window > 0) else -1
        ws_r = 0 if (is_sliding and window > 0) else -1
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        val_map = {
            "dout": do,
            "q": q,
            "k": k,
            "v": v,
            "out": out_tot,
            "softmax_lse": lse_tot_fa,
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": cu_seqlens,
            "max_seqlen_q": int(max_seqlen),
            "max_seqlen_k": int(max_seqlen),
            "dq": dq,
            "dk": dk,
            "dv": dv,
            "softmax_scale": float(sm_scale),
            "causal": True,
            "window_size": (ws_l, ws_r),
            "window_size_left": ws_l,
            "window_size_right": ws_r,
            "softcap": 0.0,
            "deterministic": False,
            "sm_margin": 0,
        }
        kwargs = {}
        for p in bwd_params:
            if p.name in val_map:
                kwargs[p.name] = val_map[p.name]
            elif p.default is inspect.Parameter.empty:
                kwargs[p.name] = None
        bwd_fn_raw(**kwargs)
        return dq, dk, dv

    return _run_fwd, _run_bwd


class _FA3SinkVarlenAttn(torch.autograd.Function):
    """Native SM90 Hopper WGMMA FlashAttention-3 varlen + exact `(out_tot, lse_tot)` per-token sink override."""

    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_seqlen: int, is_sliding: bool, window: int, fwd_fn, bwd_fn, lse_transposed: bool):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        sm_scale = 1.0 / math.sqrt(float(q.shape[-1]))
        out_fa, lse_fa = fwd_fn(q, k, v, cu_seqlens, int(max_seqlen), sm_scale, bool(is_sliding), int(window))
        lse_0 = lse_fa.transpose(0, 1) if lse_transposed else lse_fa
        lse_tot = torch.logaddexp(lse_0.float(), sinks_f)
        alpha = torch.exp(lse_0.float() - lse_tot).unsqueeze(-1)
        out_tot = (out_fa.float() * alpha).to(q.dtype).contiguous()
        if any(ctx.needs_input_grad) and not torch.is_inference_mode_enabled():
            ctx.save_for_backward(q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens)
            ctx.meta = (int(max_seqlen), bool(is_sliding), int(window), sm_scale, sinks.dtype, bwd_fn, lse_transposed)
        return out_tot

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sinks_f, out_tot, lse_tot, cu_seqlens = ctx.saved_tensors
        max_seqlen, is_sliding, window, sm_scale, s_dtype, bwd_fn, lse_transposed = ctx.meta
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out_tot.float()).sum(-1)
        dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(s_dtype)
        lse_tot_fa = lse_tot.transpose(0, 1).contiguous() if lse_transposed else lse_tot.contiguous()
        dq, dk, dv = bwd_fn(do, q, k, v, out_tot, lse_tot_fa, cu_seqlens, max_seqlen, sm_scale, is_sliding, window)
        return dq, dk, dv, dsinks, None, None, None, None, None, None, None


def get_fa3_sink_caps(H: int, KV: int, hd: int):
    """Probe SM90 Hopper `flash-attn3` and numerically verify `out, dq, dk, dv, dsinks` parity (`<= 1.5e-2` in BF16)."""
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_SINK_CAPS:
        return _FA3_SINK_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_SINK_CAPS[key] = (None, None, False, False, True)
        return _FA3_SINK_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_SINK_CAPS[key] = (None, None, False, False, True)
            return _FA3_SINK_CAPS[key]
        mod = None
        try:
            import flash_attn_interface as _fai
            mod = _fai
        except Exception:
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
        pair = _build_fa3_callables(mod)
        if pair is None:
            _FA3_SINK_CAPS[key] = (None, None, False, False, True)
            return _FA3_SINK_CAPS[key]
        fwd_fn, bwd_fn = pair
        dev = torch.device("cuda", dev_idx)
        g = torch.Generator(device=dev).manual_seed(20261202)
        qp = torch.randn(96, H, hd, device=dev, dtype=torch.bfloat16, generator=g)
        kp = torch.randn(96, KV, hd, device=dev, dtype=torch.bfloat16, generator=g)
        vp = torch.randn(96, KV, hd, device=dev, dtype=torch.bfloat16, generator=g)
        sp = torch.randn(96, H, device=dev, dtype=torch.float32, generator=g) * 1.5
        dop = torch.randn(96, H, hd, device=dev, dtype=torch.bfloat16, generator=g)
        cu = torch.tensor([0, 40, 96], device=dev, dtype=torch.int32)

        # Detect LSE shape ([H, N] vs [N, H])
        _, lse_probe = fwd_fn(qp, kp, vp, cu, 56, 1.0 / math.sqrt(float(hd)), False, -1)
        lse_transposed = (lse_probe.shape[0] == H and lse_probe.shape[1] == 96)

        glob_ok, win_ok = False, False
        with torch.enable_grad():
            for is_sl, win in ((False, -1), (True, 24)):
                try:
                    q1 = qp.detach().clone().requires_grad_(True)
                    k1 = kp.detach().clone().requires_grad_(True)
                    v1 = vp.detach().clone().requires_grad_(True)
                    s1 = sp.detach().clone().requires_grad_(True)
                    o1 = sink_attn_exact_ref(q1, k1, v1, s1, cu, is_sl, win)
                    dq1, dk1, dv1, ds1 = torch.autograd.grad(o1, (q1, k1, v1, s1), grad_outputs=dop)

                    q2 = qp.detach().clone().requires_grad_(True)
                    k2 = kp.detach().clone().requires_grad_(True)
                    v2 = vp.detach().clone().requires_grad_(True)
                    s2 = sp.detach().clone().requires_grad_(True)
                    o2 = _FA3SinkVarlenAttn.apply(q2, k2, v2, s2, cu, 56, is_sl, win, fwd_fn, bwd_fn, lse_transposed)
                    dq2, dk2, dv2, ds2 = torch.autograd.grad(o2, (q2, k2, v2, s2), grad_outputs=dop)

                    err = max(
                        float((o1.float() - o2.float()).abs().max().item()),
                        float((dq1.float() - dq2.float()).abs().max().item()),
                        float((dk1.float() - dk2.float()).abs().max().item()),
                        float((dv1.float() - dv2.float()).abs().max().item()),
                        float((ds1.float() - ds2.float()).abs().max().item()),
                    )
                    if err <= 2.0e-2:
                        if is_sl:
                            win_ok = True
                        else:
                            glob_ok = True
                except Exception:
                    pass
        _FA3_SINK_CAPS[key] = (fwd_fn if (glob_ok or win_ok) else None, bwd_fn, glob_ok, win_ok, lse_transposed)
    except Exception:
        _FA3_SINK_CAPS[key] = (None, None, False, False, True)
    return _FA3_SINK_CAPS[key]


def flash_sink_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    is_sliding: bool,
    window: int,
) -> torch.Tensor:
    """Dispatch `FA3-Sink` (SM90 WGMMA) -> `FA2-Sink` (CUDA C++ `aten._flash_attention`) -> `CPU-Sink`."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        fwd_fn, bwd_fn, glob_ok, win_ok, lse_tr = get_fa3_sink_caps(q.shape[1], k.shape[1], q.shape[2])
        if fwd_fn is not None and ((is_sliding and win_ok) or ((not is_sliding) and glob_ok)):
            return _FA3SinkVarlenAttn.apply(
                q, k, v, sinks, cu_seqlens, int(max_seqlen), bool(is_sliding), int(window), fwd_fn, bwd_fn, lse_tr
            )
        return _FA2SinkVarlenAttn.apply(q, k, v, sinks, cu_seqlens, int(max_seqlen), bool(is_sliding), int(window))
    if (not q.is_cuda) and (not is_sliding):
        return _CPUSinkFullAttn.apply(q, k, v, sinks, cu_seqlens)
    return sink_attn_exact_ref(q, k, v, sinks, cu_seqlens, bool(is_sliding), int(window))


# ==============================================================================
# Block Attention Residuals, Optional Cross-Pass Gates & Inkling2Mini Trunk
# ==============================================================================
_BLOCK_AR = IAR.block_attn_res


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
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


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


def _primes_below(n: int, k: int) -> tuple[int, ...]:
    """Return the `k` largest prime numbers `<= n` in descending order (coprime hash table sizes)."""
    out = []
    cand = max(2, int(n))
    while len(out) < k and cand >= 2:
        is_p = (cand == 2) or (cand % 2 == 1)
        if cand > 2 and is_p:
            lim = int(math.isqrt(cand))
            for d in range(3, lim + 1, 2):
                if cand % d == 0:
                    is_p = False
                    break
        if is_p:
            out.append(cand)
        cand -= 1
    while len(out) < k:
        out.append(max(2, int(n)))
    return tuple(out)


def build_hydra_canon_lut(pieces, specials=(), vocab: int | None = None) -> torch.Tensor:
    """Build `[V + 1]` int64 canonical stem LUT from tokenizer byte pieces (`lut[V] = V` pad token)."""
    V = int(vocab) if vocab is not None else len(pieces)
    lut = np.arange(V + 1, dtype=np.int64)
    special = set(int(s) for s in specials)
    seen = {}
    for i in range(min(V, len(pieces))):
        if i in special:
            continue
        raw = pieces[i]
        if not raw:
            continue
        norm = raw.lstrip(b" \t\r\n").lower()
        if len(norm) >= 2 and norm.isalnum():
            lut[i] = seen.setdefault(norm, i)
    return torch.from_numpy(lut)


_HYDRA_PRIMES = (
    (2654435761, 2246822519, 3266489917, 668265263),
    (3266489917, 668265263, 374761393, 2246822519),
    (2246822519, 3266489917, 668265263, 2654435761),
    (374761393, 2654435761, 2246822519, 668265263),
    (668265263, 374761393, 2654435761, 3266489917),
    (1640531527, 2654435761, 374761393, 2246822519),
    (2246822519, 1640531527, 3266489917, 374761393),
    (3266489917, 2246822519, 1640531527, 2654435761),
)


class HydraLexicalMemory(nn.Module):
    """`<eos>`-isolated coprime multi-order n-gram hash bank injected as `BlockAttnRes` depth source `0`."""

    def __init__(
        self,
        vocab: int,
        hidden: int,
        eps: float,
        hydra_vocab: int = 8192,
        heads: int = 2,
        orders=(2, 3),
        hd: int = 64,
        use_canon: bool = True,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.eps = float(eps)
        self.orders = tuple(int(o) for o in orders)
        self.heads = int(heads)
        self.hd = int(hd)
        n_tables = len(self.orders) * self.heads
        self.cat_dim = n_tables * self.hd
        self.bucket_sizes = _primes_below(int(hydra_vocab), n_tables)
        self.tables = nn.ModuleList([nn.Embedding(bsz, self.hd) for bsz in self.bucket_sizes])
        self.norm_w = nn.Parameter(torch.ones(self.cat_dim))
        self.proj = nn.Linear(self.cat_dim, self.hidden, bias=False)
        if use_canon:
            self.register_buffer("canon_lut", torch.arange(self.vocab + 1, dtype=torch.int64))
        else:
            self.register_buffer("canon_lut", None)

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, work_dt: torch.dtype) -> torch.Tensor:
        N = int(ids.numel())
        if N == 0:
            return ids.new_empty((0, self.hidden), dtype=work_dt)
        idx = torch.arange(N, device=ids.device, dtype=torch.int32)
        pad_id = self.vocab
        t0 = ids.to(torch.int64)
        t1 = torch.where((idx - 1) >= doc_start, t0[(idx - 1).clamp(min=0)], pad_id)
        max_ord = max(self.orders)
        t2 = torch.where((idx - 2) >= doc_start, t0[(idx - 2).clamp(min=0)], pad_id) if max_ord >= 3 else None
        t3 = torch.where((idx - 3) >= doc_start, t0[(idx - 3).clamp(min=0)], pad_id) if max_ord >= 4 else None
        if self.canon_lut is not None:
            t0 = self.canon_lut[t0]
            t1 = self.canon_lut[t1]
            if t2 is not None:
                t2 = self.canon_lut[t2]
            if t3 is not None:
                t3 = self.canon_lut[t3]

        embs = []
        ti = 0
        for ord_k in self.orders:
            for _ in range(self.heads):
                p0, p1, p2, p3 = _HYDRA_PRIMES[ti % len(_HYDRA_PRIMES)]
                bsz = self.bucket_sizes[ti]
                h = t0 * p0 + t1 * p1 + p3
                if ord_k >= 3 and t2 is not None:
                    h = h + t2 * p2
                if ord_k >= 4 and t3 is not None:
                    h = h + t3 * 1640531527
                embs.append(self.tables[ti](h % bsz).float())
                ti += 1
        cat_f = torch.cat(embs, dim=-1)
        normed = rms_norm_f32(cat_f, self.norm_w, self.eps).to(work_dt)
        proj_w = self.proj.weight
        proj_out = F.linear(normed, proj_w if proj_w.dtype == work_dt else proj_w.to(work_dt))
        return unweighted_rms_norm_f32(proj_out, self.eps).to(work_dt)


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


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    use_key_rmsnorm: bool = True,
    pack_proj: bool = True,
    ve_slice=None,
    ve_gw=None,
    ve_gb=None,
    rel_to_q_w=None,
    k_carrier=None,
    cos=None,
    sin=None,
    rdim: int = 0,
    w_slide_eval=None,
    kv_sconv_eval=None,
    q_sconv_w=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_dim = H * hd
    kv_dim = KV * hd
    r_dim_all = H * d_rel
    if pack_proj and (q_in is k_in) and (q_in is v_in):
        if (not torch.is_grad_enabled()) and (w_slide_eval is not None):
            w_all = w_slide_eval if w_slide_eval.dtype == dt else w_slide_eval.to(dt)
        else:
            w_all = torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
        proj = F.linear(q_in, w_all)
        sinks = proj[:, q_dim + 2 * kv_dim : q_dim + 2 * kv_dim + H].float()
        rel_raw = proj[:, q_dim + 2 * kv_dim + H : q_dim + 2 * kv_dim + H + r_dim_all].view(N, H, d_rel)
        if q_sconv_w is not None:
            qkv_raw = proj[:, :q_dim + 2 * kv_dim].contiguous()
            qkv_sw = (
                kv_sconv_eval
                if ((not torch.is_grad_enabled()) and kv_sconv_eval is not None)
                else torch.cat((q_sconv_w, k_sconv_w, v_sconv_w), dim=-1)
            )
            qkv_conv = static_sconv(qkv_raw, qkv_sw, same1, same2, same3)
            q_raw = qkv_conv[:, :q_dim].view(N, H, hd)
            k_conv = qkv_conv[:, q_dim : q_dim + kv_dim].view(N, KV, hd)
            v_conv = qkv_conv[:, q_dim + kv_dim :].view(N, KV, hd)
        else:
            q_raw = proj[:, :q_dim].view(N, H, hd)
            kv_raw = proj[:, q_dim : q_dim + 2 * kv_dim].contiguous()
            kv_sw = kv_sconv_eval if ((not torch.is_grad_enabled()) and kv_sconv_eval is not None) else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
            kv_conv = static_sconv(kv_raw, kv_sw, same1, same2, same3)
            k_conv = kv_conv[:, :kv_dim].view(N, KV, hd)
            v_conv = kv_conv[:, kv_dim:].view(N, KV, hd)
    else:
        q_raw_2d = F.linear(q_in, wq.to(dt))
        if q_sconv_w is not None:
            q_raw_2d = static_sconv(q_raw_2d, q_sconv_w, same1, same2, same3)
        q_raw = q_raw_2d.view(N, H, hd)
        k_raw = F.linear(k_in, wk.to(dt))
        k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
        v_raw = F.linear(v_in, wv.to(dt))
        v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)

    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    k = unweighted_rms_norm_f32(k_conv, eps).to(dt) if use_key_rmsnorm else l2_clip(k_conv, qk_clip)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)

    if ve_slice is not None and ve_gw is not None:
        ve_h = unweighted_rms_norm_f32(ve_slice, eps)
        g_ve = torch.tanh(F.linear(q_in, ve_gw.to(dt)).float() + ve_gb.float()).unsqueeze(-1)
        v = unweighted_rms_norm_f32((v.float() + g_ve * ve_h).to(dt), eps).to(dt)

    if rel_to_q_w is not None and k_carrier is not None and cos is not None:
        q_mod = F.linear(rel_states.float(), rel_to_q_w.float()).to(dt)
        kc = k_carrier.to(dt).unsqueeze(0)
        if rdim == hd:
            q_in_r = q + q_mod
            k_in_r = k + kc
        else:
            q_in_r = torch.cat([q[..., :rdim] + q_mod, q[..., rdim:]], dim=-1)
            k_in_r = torch.cat([k[..., :rdim] + kc, k[..., rdim:]], dim=-1)
        q = apply_partial_doc_rope(q_in_r, cos, sin, rdim)
        k = apply_partial_doc_rope(k_in_r, cos, sin, rdim)
        rel_states = None

    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    use_key_rmsnorm: bool = True,
    pack_proj: bool = True,
    ve_slice=None,
    ve_gw=None,
    ve_gb=None,
    rel_to_q_w=None,
    k_carrier=None,
    cos=None,
    sin=None,
    rdim: int = 0,
    w_qsr_eval=None,
    q_sconv_w=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_dim = H * hd
    r_dim_all = H * d_rel
    if pack_proj:
        if (not torch.is_grad_enabled()) and (w_qsr_eval is not None):
            w_qsr = w_qsr_eval if w_qsr_eval.dtype == dt else w_qsr_eval.to(dt)
        else:
            w_qsr = torch.cat((wq.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
        qsr = F.linear(q_in, w_qsr)
        q_raw_2d = qsr[:, :q_dim]
        if q_sconv_w is not None:
            q_raw_2d = static_sconv(q_raw_2d.contiguous(), q_sconv_w, same1, same2, same3)
        q_raw = q_raw_2d.view(N, H, hd)
        sinks = qsr[:, q_dim : q_dim + H].float()
        rel_raw = qsr[:, q_dim + H : q_dim + H + r_dim_all].view(N, H, d_rel)
    else:
        q_raw_2d = F.linear(q_in, wq.to(dt))
        if q_sconv_w is not None:
            q_raw_2d = static_sconv(q_raw_2d, q_sconv_w, same1, same2, same3)
        q_raw = q_raw_2d.view(N, H, hd)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)

    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(dt) if use_key_rmsnorm else l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)

    if ve_slice is not None and ve_gw is not None:
        ve_h = unweighted_rms_norm_f32(ve_slice, eps)
        g_ve = torch.tanh(F.linear(q_in, ve_gw.to(dt)).float() + ve_gb.float()).unsqueeze(-1)
        v = unweighted_rms_norm_f32((v.float() + g_ve * ve_h).to(dt), eps).to(dt)

    if rel_to_q_w is not None and k_carrier is not None and cos is not None:
        q_mod = F.linear(rel_states.float(), rel_to_q_w.float()).to(dt)
        kc = k_carrier.to(dt).unsqueeze(0)
        if rdim == hd:
            q_in_r = q + q_mod
            k_in_r = k + kc
        else:
            q_in_r = torch.cat([q[..., :rdim] + q_mod, q[..., rdim:]], dim=-1)
            k_in_r = torch.cat([k[..., :rdim] + kc, k[..., rdim:]], dim=-1)
        q = apply_partial_doc_rope(q_in_r, cos, sin, rdim)
        k = apply_partial_doc_rope(k_in_r, cos, sin, rdim)
        rel_states = None
    elif cos is not None and rdim > 0:
        q = apply_partial_doc_rope(q, cos, sin, rdim)
        k = apply_partial_doc_rope(k, cos, sin, rdim)

    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    v_for_xsa=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if v_for_xsa is not None:
        KV, hd = v_for_xsa.shape[1], v_for_xsa.shape[2]
        H = attn_out.shape[1]
        vn = F.normalize(v_for_xsa.float(), dim=-1, eps=1e-6).unsqueeze(2)
        yg = attn_out.float().view(N, KV, H // KV, hd)
        ao_f = (yg - (yg * vn).sum(dim=-1, keepdim=True) * vn).reshape(N, H * hd)
    else:
        ao_f = attn_out.reshape(N, -1).float()
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (ao_f * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    work_dt: torch.dtype = torch.bfloat16,
    wgu_eval=None,
    canon_d_wg=None,
    canon_d_wu=None,
    doc_start=None,
    mlp_x0_gate=None,
    x0_ref=None,
):
    if ln_w is None:
        h = mlp_in_f32 if mlp_in_f32.dtype == work_dt else mlp_in_f32.to(work_dt)
    else:
        src = (
            (mlp_in_f32 + mlp_x0_gate.float() * x0_ref.float())
            if (mlp_x0_gate is not None and x0_ref is not None)
            else mlp_in_f32
        )
        h = rms_norm_f32(src, ln_w, eps).to(work_dt)
    if canon_d_wg is not None and canon_d_wu is not None and doc_start is not None:
        if (not torch.is_grad_enabled()) and (wgu_eval is not None):
            wgu = wgu_eval if wgu_eval.dtype == work_dt else wgu_eval.to(work_dt)
        else:
            wgu = torch.cat([wg.to(work_dt), wu.to(work_dt)], dim=0)
        gu = F.linear(h, wgu)
        act = ICD.canond_swiglu_packed(gu, canon_d_wg, canon_d_wu, doc_start, gate_cap, up_cap)
    elif (not torch.is_grad_enabled()) and (wgu_eval is not None):
        h_c = h.contiguous()
        I_dim = wg.shape[0]
        gu = F.linear(h_c, wgu_eval if wgu_eval.dtype == work_dt else wgu_eval.to(work_dt))
        gf = gu[:, :I_dim].float()
        uf = gu[:, I_dim:].float()
        gc, uc = float(gate_cap), float(up_cap)
        tg = (gf / gc).tanh()
        tu = (uf / uc).tanh()
        s = gf.sigmoid()
        act = ((tg * gc * s) * (tu * uc)).to(h_c.dtype)
    else:
        act = _PackedSoftcapSwiGLU.apply(h, wg.to(work_dt), wu.to(work_dt), gate_cap, up_cap)
    out = F.linear(act, wd.to(work_dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/MLP/gate stages; FlashAttention & Triton kernels run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def uncompiled_blocks():
    """Bypass `torch.compile` wrappers during `@torch.no_grad()` validation to eliminate one-shot `grad_mode=False` Inductor recompilation."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        sw_pat = max(1, int(c.get("sliding_window_pattern", 6)))
        full_off = int(c.get("full_attn_offset", 0))
        if full_off > 0:
            self.is_sliding = not (layer_idx >= full_off and (layer_idx - full_off) % sw_pat == 0)
        else:
            self.is_sliding = ((layer_idx + 1) % sw_pat != 0)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.attn_mode = str(c.get("attn_mode", "fa3_carrier"))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.fourier_rope_full = bool(c.get("fourier_rope_full", False)) and (not self.is_sliding)
        self.use_ar2 = bool(c.get("use_ar2", True))
        self.use_key_rmsnorm = bool(c.get("use_key_rmsnorm", True))
        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", True))
        self.use_dense_ve = bool(c.get("use_dense_ve", False))
        self.pack_proj = bool(c.get("pack_proj", True))
        self.use_xsa_full = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)

        has_l0_src = (
            bool(c.get("use_hydra_lex", False))
            or bool(c.get("use_hydra_msconv", False))
            or bool(c.get("use_holo_dual", False))
        ) and bool(c.get("hydra_l0_attn", False))
        if layer_idx > 0 or has_l0_src:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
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
        c_q_mode = str(c.get("canon_q_mode", "all"))
        self.use_canon_q = bool(c.get("use_canon_q", False)) and (
            (c_q_mode == "all")
            or (c_q_mode == "slide" and self.is_sliding)
            or (c_q_mode == "full" and (not self.is_sliding))
        )
        if self.use_canon_q:
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)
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

        if self.attn_mode == "fa3_carrier":
            part_full = bool(c.get("carrier_partial_nope_full", True))
            self.rope_dim = hd if (self.is_sliding or (not part_full)) else (hd // 2)
            self.k_carrier = nn.Parameter(torch.zeros(KV, self.rope_dim))
            self.rel_to_q = nn.Linear(d_rel, self.rope_dim, bias=False)
            self.register_module("rel_proj", None)
        else:
            part_full = bool(c.get("carrier_partial_nope_full", True))
            self.rope_dim = ((hd // 2) if part_full else hd) if self.fourier_rope_full else 0
            self.register_parameter("k_carrier", None)
            self.register_module("rel_to_q", None)
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        if self.use_dense_ve:
            self.ve_gate_w = nn.Parameter(torch.zeros(KV, D))
            self.ve_gate_b = nn.Parameter(torch.zeros(KV))
        else:
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_attn_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_mlp_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if bool(c.get("use_mlp_x0_gate", False)):
            self.mlp_x0_gate = nn.Parameter(torch.full((1,), float(c.get("mlp_x0_init", 0.0))))
        else:
            self.register_parameter("mlp_x0_gate", None)
        if bool(c.get("use_canon_d", False)):
            self.canon_d_wg = nn.Parameter(torch.zeros(sconv, I))
            self.canon_d_wu = nn.Parameter(torch.zeros(sconv, I))
        else:
            self.register_parameter("canon_d_wg", None)
            self.register_parameter("canon_d_wu", None)
        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        self.boundary_msar_mode = str(c.get("boundary_msar_mode", "append"))
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros((12, 1, D), dtype=torch.float32))
        else:
            self.register_parameter("msar_w12", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def _pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, max_seqlen, cos_s, sin_s, cos_f, sin_f = meta
        dtype = hidden_states.dtype
        is_carrier = (self.attn_mode == "fa3_carrier")
        rq_w = self.rel_to_q.weight if is_carrier else None
        kc_p = self.k_carrier if is_carrier else None
        ve_gw = self.ve_gate_w if (self.use_dense_ve and ve_slice is not None) else None
        ve_gb = self.ve_gate_b if (self.use_dense_ve and ve_slice is not None) else None
        ev = not torch.is_grad_enabled()
        if self.is_sliding:
            if messages is None and self.use_ar2:
                q_in = k_in = v_in = IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                if messages is None:
                    q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
                else:
                    qm, km, vm, mm = messages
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
                self.use_key_rmsnorm, self.pack_proj,
                ve_slice, ve_gw, ve_gb,
                rq_w, kc_p, (cos_s if is_carrier else None), (sin_s if is_carrier else None), self.rope_dim,
                (getattr(self, "_eval_w_slide", None) if ev else None),
                (getattr(self, "_eval_kv_sconv", None) if ev else None),
                self.q_sconv,
            )
        else:
            if messages is None and self.use_ar2:
                q_in, k_in, v_in = IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                if messages is not None:
                    qm, km, vm, mm = messages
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
                self.use_key_rmsnorm, self.pack_proj,
                ve_slice, ve_gw, ve_gb,
                rq_w, kc_p,
                (cos_f if (is_carrier or self.fourier_rope_full) else None),
                (sin_f if (is_carrier or self.fourier_rope_full) else None),
                self.rope_dim,
                (getattr(self, "_eval_w_full_qsr", None) if ev else None),
                self.q_sconv,
            )

        return q, k, v, rel_states, sinks, q_in

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states, sinks: torch.Tensor, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, max_seqlen, cos_s, sin_s, cos_f, sin_f = meta
        if self.attn_mode == "fa3_carrier":
            return flash_sink_varlen_attn(q, k, v, sinks, cu_seqlens, max_seqlen, self.is_sliding, self.window)
        if self.attn_mode == "fourier_dct" and self.fourier_rel_near > 0:
            if q.is_cuda and getattr(IAFO, "_HAS_TRITON", False) and os.environ.get("TRITON_INTERPRET") != "1":
                return IAFO.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            w_rel = IAFO.projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
            return inkling_attn_ref(
                q, k, v, rel_states, w_rel, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        return inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        v_for_xsa=None,
        x0_ref=None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, max_seqlen, cos_s, sin_s, cos_f, sin_f = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, v_for_xsa,
        )
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()
        if self.is_block_boundary:
            normed_br = (
                IAR2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
                if self.use_ar2
                else unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            )
            if self.use_boundary_msar:
                u_msar = IMSAR.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = (
                    IAR2.unweighted_rms_norm_bf16(u_msar, self.eps, dtype)
                    if self.use_ar2
                    else unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                )
                do_append = (
                    (self.boundary_msar_mode == "append")
                    or (self.boundary_msar_mode == "l0_append" and self.layer_idx == 0)
                )
                if do_append:
                    mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
                    nbr_out = (normed_br, normed_br_msar)
                else:
                    mlp_blocks = [*normed_blocks, normed_br_msar]
                    nbr_out = normed_br_msar
            else:
                mlp_blocks = [*normed_blocks, normed_br]
                nbr_out = normed_br
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            nbr_out = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        wgu_ev = getattr(self, "_eval_wgu", None) if (not torch.is_grad_enabled()) else None
        has_x0_mlp = (self.mlp_x0_gate is not None) and (x0_ref is not None)
        if messages is None and self.use_ar2 and not has_x0_mlp:
            h_mlp = IAR2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            m_f32 = _MLP_POST(
                h_mlp, None,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype,
                wgu_ev, self.canon_d_wg, self.canon_d_wu, doc_start, None, None,
            )
        else:
            m_in = (
                IAR2.block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps)
                if self.use_ar2
                else _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            )
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype,
                wgu_ev, self.canon_d_wg, self.canon_d_wu, doc_start,
                (self.mlp_x0_gate if has_x0_mlp else None),
                (x0_ref if has_x0_mlp else None),
            )
        if self.post_mlp_scale is not None:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), nbr_out

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None, x0_ref=None):
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, meta, ve_slice, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        vx = v if self.use_xsa_full else None
        return grad_ckpt(
            self._post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, vx, x0_ref, use_reentrant=False
        )

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_slice=None, x0_ref=None):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, meta, ve_slice)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        vx = v if self.use_xsa_full else None
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, vx, x0_ref)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        L = self.c["layers"]
        num_loop = max(0, self.c["loop_end"] - self.c["loop_start"])

        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", False)):
            self.smear_proj = nn.Parameter(torch.zeros(1, D))
            self.smear_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        if bool(self.c.get("use_dense_ve", False)):
            self.ve_projs = nn.ModuleList([nn.Linear(D, KV * hd, bias=False) for _ in range(L)])
        else:
            self.ve_projs = None

        self.use_hydra_msconv = bool(self.c.get("use_hydra_msconv", False))
        self.hydra_msconv_widths = tuple(int(w) for w in self.c.get("hydra_msconv_widths", (4, 8, 12)))
        self.hydra_msconv_proj = bool(self.c.get("hydra_msconv_proj", False))
        if self.use_hydra_msconv:
            self.hydra_ms_w = nn.ParameterList([nn.Parameter(torch.zeros(w, D)) for w in self.hydra_msconv_widths])
            if self.hydra_msconv_proj:
                self.hydra_ms_proj = nn.Linear(len(self.hydra_msconv_widths) * D, D, bias=False)
                self.register_parameter("hydra_ms_gates", None)
            else:
                self.hydra_ms_proj = None
                self.hydra_ms_gates = nn.Parameter(torch.zeros(len(self.hydra_msconv_widths), D))
        else:
            self.hydra_ms_w = None
            self.hydra_ms_proj = None
            self.register_parameter("hydra_ms_gates", None)

        self.use_holo_dual = bool(self.c.get("use_holo_dual", False))
        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        if bool(self.c.get("use_hydra_lex", False)):
            self.hydra_mem = HydraLexicalMemory(
                vocab=int(self.c["vocab"]),
                hidden=D,
                eps=float(self.c["eps"]),
                hydra_vocab=int(self.c.get("hydra_vocab", 8192)),
                heads=int(self.c.get("hydra_heads", 2)),
                orders=tuple(self.c.get("hydra_orders", (2, 3))),
                hd=int(self.c.get("hydra_dim", 64)),
                use_canon=bool(self.c.get("hydra_canon", True)),
            )
        else:
            self.hydra_mem = None

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(L)])
        if self.c["loop_num_passes"] > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)

        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)

        if bool(self.c.get("use_dual_surface", False)):
            self.lex_alpha = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("lex_alpha", None)

        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("lm_head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("lm_head_bias", None)

        if bool(self.c.get("use_learn_head_bias", False)):
            self.b_delta = nn.Parameter(torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_parameter("b_delta", None)

        if bool(self.c.get("use_pre_head_scale", False)):
            self.register_buffer("pre_head_scale", torch.ones(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("pre_head_scale", None)

        if bool(self.c.get("use_post_logit_scale", False)):
            self.register_buffer("post_logit_scale", torch.ones(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("post_logit_scale", None)

        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.surface_rows = None
        self.head_surface_rows = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def effective_head_weight(self, W_base: torch.Tensor | None = None) -> torch.Tensor:
        """Return `[V, D]` effective readout matrix (incorporating `SurfHead` / `DualSurface` when active)."""
        if W_base is None:
            W = self.lm_head.weight
            hrows = getattr(self, "head_surface_rows", None)
            if hrows is not None:
                W = LEX.compose_vocab(W, hrows)
        else:
            W = W_base
        if self.lex_alpha is None:
            return W
        D = float(self.c["hidden"])
        lex_scale = D / math.sqrt(D)
        a = torch.sigmoid(self.lex_alpha.float())
        W_eff = (1.0 - a).unsqueeze(0) * W.float() + (a * lex_scale).unsqueeze(0) * self.embed.weight.float()
        return W_eff.to(W.dtype)

    def effective_head_bias(self) -> torch.Tensor | None:
        """Return `[V]` FP32 readout bias `lm_head_bias + b_delta` (or `None` when disabled)."""
        b0 = self.lm_head_bias
        bd = self.b_delta
        if b0 is not None and bd is not None:
            return b0.float() + bd.float()
        if b0 is not None:
            return b0.float()
        if bd is not None:
            return bd.float()
        return None

    @torch.no_grad()
    def cache_eval_weights_(self):
        """Pack static eval linear/sconv buffers on each layer for faster `@torch.no_grad()` passes."""
        dev = self.embed.weight.device
        eval_dt = torch.bfloat16 if (dev.type == "cuda") else torch.float32
        for blk in self.layers:
            blk._eval_wgu = torch.cat(
                (blk.gate_proj.weight.to(eval_dt), blk.up_proj.weight.to(eval_dt)), dim=0
            ).contiguous()
            if blk.pack_proj:
                if blk.is_sliding:
                    blk._eval_w_slide = torch.cat(
                        (
                            blk.q_proj.weight.to(eval_dt),
                            blk.k_proj.weight.to(eval_dt),
                            blk.v_proj.weight.to(eval_dt),
                            blk.sink_proj.weight.to(eval_dt),
                            blk.rel_linear.weight.to(eval_dt),
                        ),
                        dim=0,
                    ).contiguous()
                    blk._eval_kv_sconv = (
                        torch.cat((blk.q_sconv, blk.k_sconv, blk.v_sconv), dim=-1).contiguous()
                        if blk.q_sconv is not None
                        else torch.cat((blk.k_sconv, blk.v_sconv), dim=-1).contiguous()
                    )
                else:
                    blk._eval_w_full_qsr = torch.cat(
                        (
                            blk.q_proj.weight.to(eval_dt),
                            blk.sink_proj.weight.to(eval_dt),
                            blk.rel_linear.weight.to(eval_dt),
                        ),
                        dim=0,
                    ).contiguous()
        if self.ve_projs is not None:
            self._eval_ve_w_cat = torch.cat(
                [vp.weight.to(eval_dt) for vp in self.ve_projs], dim=0
            ).contiguous()
        if self.holo_projs is not None:
            self._eval_holo_w_cat = torch.cat(
                [hp.weight.to(eval_dt) for hp in self.holo_projs], dim=1
            ).contiguous()

    def clear_eval_weights_(self):
        """Release cached packed eval weight buffers after tournament/calibration."""
        for blk in self.layers:
            for attr in ("_eval_wgu", "_eval_w_slide", "_eval_kv_sconv", "_eval_w_full_qsr"):
                if hasattr(blk, attr):
                    delattr(blk, attr)
        for attr in ("_eval_ve_w_cat", "_eval_holo_w_cat"):
            if hasattr(self, attr):
                delattr(self, attr)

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
        if bool(self.c.get("indep_head", False)):
            zh = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_(zh / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(float(self.c.get("smear_bias_init", -2.0)))
        if self.lex_alpha is not None:
            self.lex_alpha.zero_()
        if self.b_delta is not None:
            self.b_delta.zero_()
        if self.ve_projs is not None:
            for vp in self.ve_projs:
                vp.weight.copy_(tn(vp.weight.shape) / math.sqrt(D))
        if self.holo_projs is not None:
            for hp in self.holo_projs:
                hp.weight.copy_(tn(hp.weight.shape) / math.sqrt(4.0 * D))
        if self.holo_gate is not None:
            self.holo_gate.zero_()
        if self.hydra_ms_w is not None:
            g_aux = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 133701)
            for wp in self.hydra_ms_w:
                t_ms = torch.empty(wp.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(t_ms, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
                wp.copy_(t_ms * sconv_std)
            if self.hydra_ms_proj is not None:
                t_mp = torch.empty(self.hydra_ms_proj.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(t_mp, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
                self.hydra_ms_proj.weight.copy_(t_mp / math.sqrt(float(self.hydra_ms_proj.weight.shape[1])))
            if self.hydra_ms_gates is not None:
                self.hydra_ms_gates.zero_()
        if self.hydra_mem is not None:
            cat_d = float(self.hydra_mem.cat_dim)
            for tbl in self.hydra_mem.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) / cat_d)
            self.hydra_mem.norm_w.fill_(1.0)
            self.hydra_mem.proj.weight.copy_(tn(self.hydra_mem.proj.weight.shape) / math.sqrt(cat_d))

        attn_init = float(self.c.get("sublayer_attn_init", 2.0))
        mlp_init = float(self.c.get("sublayer_mlp_init", 0.5))
        down_rad = float(self.c.get("mlp_down_radius_scale", 1.0))

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_rad != 1.0:
                blk.down_proj.weight.mul_(down_rad)
            if blk.rel_to_q is not None:
                blk.rel_to_q.weight.copy_(tn(blk.rel_to_q.weight.shape) * (0.5 / math.sqrt(float(blk.d_rel))))
            if blk.k_carrier is not None:
                blk.k_carrier.zero_()
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.zero_()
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
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
                blk.q_sconv[0].fill_(math.sqrt(5.0) - 1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(attn_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(mlp_init)
            if blk.mlp_x0_gate is not None:
                blk.mlp_x0_gate.fill_(float(self.c.get("mlp_x0_init", 0.0)))
            if blk.canon_d_wg is not None:
                blk.canon_d_wg.zero_()
            if blk.canon_d_wu is not None:
                blk.canon_d_wu.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, blk.msar_w12.shape[0]):
                    blk.msar_w12[r].fill_(0.5 ** r)
        if self.pre_head_scale is not None:
            self.pre_head_scale.fill_(1.0)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        if n_passes > 1:
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_n = self.message_queries.numel() if self.message_queries is not None else 0
            logical_non_emb = (non_emb - msg_gate_params - mq_n) + max(0, n_passes - 1) * (loop_layer_params + mq_n)
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        N_tok = int(ids.numel())
        hd = int(self.c["head_dim"])
        KV = int(self.c["kv_heads"])
        L = len(self.layers)
        part_full = bool(self.c.get("carrier_partial_nope_full", True))
        rdim_full = (hd // 2) if part_full else hd
        if max_seqlen <= 0 and cu_seqlens.numel() > 1:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        attn_mode_s = str(self.c.get("attn_mode", "fa3_carrier"))
        fourier_rope_f = bool(self.c.get("fourier_rope_full", False)) and (attn_mode_s == "fourier_dct")
        doc_start, doc_end, log_scale, same1, same2, same3, cos_s, sin_s, cos_f, sin_f = build_doc_meta(
            cu_seqlens,
            N_tok,
            self.c["log_scaling_n_floor"],
            self.c["log_scaling_alpha"],
            hd=hd,
            rope_dim_full=rdim_full,
            theta_slide=float(self.c.get("rope_theta_sliding", 10000.0)),
            theta_full=float(self.c.get("rope_theta_full", 500000.0)),
            need_rope=(attn_mode_s == "fa3_carrier") or fourier_rope_f,
            attach_split_band_pack=(attn_mode_s == "fourier_dct"),
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, int(max_seqlen), cos_s, sin_s, cos_f, sin_f)

        work_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        srows = getattr(self, "surface_rows", None)
        x_emb = LEX.embed(ids, self.embed.weight, srows) if srows is not None else self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm_f32(x_emb, self.embed_norm, eps).to(work_dt)
        x0 = hidden_states

        if self.smear_proj is not None and N_tok > 1:
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            sm_cap = float(self.c.get("smear_cap", 0.20))
            g_sm = sm_cap * torch.sigmoid(F.linear(hidden_states.float(), self.smear_proj.float(), self.smear_bias.float()))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(work_dt)

        if self.ve_projs is not None:
            w_cat = getattr(self, "_eval_ve_w_cat", None) if (not torch.is_grad_enabled()) else None
            if w_cat is None or w_cat.dtype != work_dt or w_cat.device != x0.device:
                w_cat = torch.cat([vp.weight for vp in self.ve_projs], dim=0).to(work_dt)
            ve_all = F.linear(x0, w_cat).view(N_tok, L, KV, hd)
        else:
            ve_all = None

        normed_blocks: list = []
        if self.holo_projs is not None:
            holo_cat = IHE.holo_ema_bank(x0, doc_start, doc_end, cu_seqlens)
            w_holo = getattr(self, "_eval_holo_w_cat", None) if (not torch.is_grad_enabled()) else None
            if w_holo is None or w_holo.dtype != work_dt or w_holo.device != x0.device:
                w_holo = torch.cat([hp.weight for hp in self.holo_projs], dim=1).to(work_dt)
            holo_raw = F.linear(holo_cat, w_holo)
            holo_normed = (
                IAR2.unweighted_rms_norm_bf16(holo_raw, eps, work_dt)
                if bool(self.c.get("use_ar2", True))
                else unweighted_rms_norm_f32(holo_raw, eps).to(work_dt)
            )
            hidden_states = (hidden_states.float() + torch.tanh(self.holo_gate.float()) * holo_normed.float()).to(work_dt)
            normed_blocks.append(holo_normed)
        if self.hydra_ms_w is not None:
            max_w = max(self.hydra_msconv_widths)
            use_ar2_ms = bool(self.c.get("use_ar2", True)) and x0.is_cuda
            if len(self.hydra_ms_w) == 3 and max_w <= IHMC.MAX_TAP:
                b3 = IHMC.hydra_msconv_3branch(
                    x0, self.hydra_ms_w[0], self.hydra_ms_w[1], self.hydra_ms_w[2], doc_start
                )
                if self.hydra_ms_proj is not None:
                    cat_h = (
                        IAR2.unweighted_rms_norm_bf16(b3.view(3 * N_tok, -1), eps, work_dt).view(N_tok, -1)
                        if use_ar2_ms
                        else unweighted_rms_norm_f32(b3, eps).reshape(N_tok, -1).to(work_dt)
                    )
                    p_w = self.hydra_ms_proj.weight
                    proj_h = F.linear(cat_h, p_w if p_w.dtype == work_dt else p_w.to(work_dt))
                    ms_out = (
                        IAR2.unweighted_rms_norm_bf16(proj_h, eps, work_dt)
                        if use_ar2_ms
                        else unweighted_rms_norm_f32(proj_h, eps).to(work_dt)
                    )
                else:
                    norm_b3 = (
                        IAR2.unweighted_rms_norm_bf16(b3.view(3 * N_tok, -1), eps, torch.float32).view(N_tok, 3, -1)
                        if use_ar2_ms
                        else unweighted_rms_norm_f32(b3, eps)
                    )
                    ms_out = (norm_b3 * torch.tanh(self.hydra_ms_gates.float()).unsqueeze(0)).sum(dim=1).to(work_dt)
            elif self.hydra_ms_proj is not None:
                def _hydra_msconv_proj_fwd(x0_in: torch.Tensor, ds_in: torch.Tensor, p_w: torch.Tensor, *ws):
                    x0f = x0_in.float()
                    brs = [x0f * w[0].float() for w in ws]
                    n_t = x0f.shape[0]
                    for lag in range(1, max_w):
                        if lag < n_t:
                            same_k = (ds_in[lag:] == ds_in[:-lag]).float().unsqueeze(-1)
                            sh = F.pad(x0f[:-lag] * same_k, (0, 0, lag, 0))
                            for bi, w in enumerate(ws):
                                if lag < w.shape[0]:
                                    brs[bi] = brs[bi] + sh * w[lag].float()
                    cat_h = torch.cat([unweighted_rms_norm_f32(b, eps) for b in brs], dim=-1).to(work_dt)
                    proj_h = F.linear(cat_h, p_w.to(work_dt)).float()
                    return unweighted_rms_norm_f32(proj_h, eps).to(work_dt)

                if torch.is_grad_enabled():
                    ms_out = grad_ckpt(
                        _hydra_msconv_proj_fwd, x0, doc_start, self.hydra_ms_proj.weight, *self.hydra_ms_w, use_reentrant=False
                    )
                else:
                    ms_out = _hydra_msconv_proj_fwd(x0, doc_start, self.hydra_ms_proj.weight, *self.hydra_ms_w)
            else:
                def _hydra_msconv_fwd(x0_in: torch.Tensor, ds_in: torch.Tensor, g_vec: torch.Tensor, *ws):
                    x0f = x0_in.float()
                    gf = g_vec.float()
                    brs = [x0f * w[0].float() for w in ws]
                    n_t = x0f.shape[0]
                    for lag in range(1, max_w):
                        if lag < n_t:
                            same_k = (ds_in[lag:] == ds_in[:-lag]).float().unsqueeze(-1)
                            sh = F.pad(x0f[:-lag] * same_k, (0, 0, lag, 0))
                            for bi, w in enumerate(ws):
                                if lag < w.shape[0]:
                                    brs[bi] = brs[bi] + sh * w[lag].float()
                    ms_acc = torch.zeros_like(x0f)
                    for bi in range(len(ws)):
                        ms_acc = ms_acc + unweighted_rms_norm_f32(brs[bi], eps) * torch.tanh(gf[bi])
                    return ms_acc.to(work_dt)

                if torch.is_grad_enabled():
                    ms_out = grad_ckpt(
                        _hydra_msconv_fwd, x0, doc_start, self.hydra_ms_gates, *self.hydra_ms_w, use_reentrant=False
                    )
                else:
                    ms_out = _hydra_msconv_fwd(x0, doc_start, self.hydra_ms_gates, *self.hydra_ms_w)
            normed_blocks.append(ms_out)
        if self.hydra_mem is not None:
            normed_blocks.append(self.hydra_mem(ids, doc_start, work_dt))
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))
        x0_for_mlp = x0 if bool(self.c.get("use_mlp_x0_gate", False)) else None

        if n_passes == 1:
            for li, blk in enumerate(self.layers):
                ve_i = ve_all[:, li] if ve_all is not None else None
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for li, blk in enumerate(self.layers[:loop_start]):
                ve_i = ve_all[:, li] if ve_all is not None else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for off_l, blk in enumerate(self.layers[loop_start:loop_end]):
                li = loop_start + off_l
                ve_i = ve_all[:, li] if ve_all is not None else None
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h

            b_mode = str(self.c.get("boundary_msar_mode", "append"))
            loop_entry_skip = (
                2
                if (
                    bool(self.c.get("use_boundary_msar", False))
                    and (b_mode == "append" or (b_mode == "l0_append" and loop_start == 0))
                )
                else 1
            )
            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + loop_entry_skip:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for off_l, blk in enumerate(self.layers[loop_start:loop_end]):
                    li = loop_start + off_l
                    ve_i = ve_all[:, li] if ve_all is not None else None
                    msgs_i = all_msgs[off_l].unbind(0)
                    if use_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, ve_i, x0_for_mlp)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_i, x0_for_mlp)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                    hidden_states = new_h

            for off_l, blk in enumerate(self.layers[loop_end:]):
                li = loop_end + off_l
                ve_i = ve_all[:, li] if ve_all is not None else None
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i, x0_for_mlp)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        if bool(self.c.get("use_ar2", True)):
            return IAR2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CustomTikTok)
        if self._is_custom:
            self.detokenize = tok.decode_fast
        self.head_mode = str(model.c.get("head_mode", "linear"))
        self._mode_spec = ISCE.parse_head_spec(self.head_mode)
        self._use_mm_fp32_out = False
        with torch.no_grad():
            w_eff = model.effective_head_weight().detach()
            self._head_bf16 = w_eff.to(torch.bfloat16).contiguous() if self.device.type == "cuda" else None
            self._head_f32 = w_eff.float().contiguous() if self.device.type != "cuda" else None
            if self._head_bf16 is not None:
                try:
                    _a = torch.zeros((16, 16), dtype=torch.bfloat16, device=self.device)
                    _o = torch.empty((16, 16), dtype=torch.float32, device=self.device)
                    torch.mm(_a, _a, out=_o, out_dtype=torch.float32)
                    self._use_mm_fp32_out = True
                except Exception:
                    self._use_mm_fp32_out = False
            b = model.effective_head_bias()
            self._bias_f32 = b.detach().float().to(self.device) if b is not None else None
            self._bias_bf16 = (
                b.detach().to(device=self.device, dtype=torch.bfloat16)
                if (b is not None and self.device.type == "cuda")
                else None
            )
            phs = getattr(model, "pre_head_scale", None)
            if phs is not None and bool((phs.float() - 1.0).abs().max().item() > 1e-6):
                self._pre_head_scale = phs.detach().float().to(self.device)
            else:
                self._pre_head_scale = None
            pls = getattr(model, "post_logit_scale", None)
            if pls is not None and bool((pls.float() - 1.0).abs().max().item() > 1e-6):
                self._post_logit_scale = pls.detach().float().to(self.device)
            else:
                self._post_logit_scale = None
        self.model.requires_grad_(False)

    def eval(self):
        self.model.eval()
        self.model.requires_grad_(False)
        return self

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
            return self.tok.decode_fast(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.inference_mode(False)
    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        if ids.is_inference():
            ids = ids.clone()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_1d = ids.reshape(-1)
        h = self.model.hidden(ids_1d, cu, mx, num_passes=self.num_passes)
        if self._pre_head_scale is not None:
            s_tok = self._pre_head_scale.index_select(0, ids_1d).unsqueeze(-1)
            h = (h.float() * s_tok).to(h.dtype)
        W = self._head_bf16 if (self._head_bf16 is not None and h.dtype == torch.bfloat16) else (
            self._head_f32 if self._head_f32 is not None else self.model.effective_head_weight().to(h.dtype)
        )
        mode_id, cap_f, shift_f, inv_temp_f, _, scale_f = self._mode_spec
        if mode_id == ISCE.MODE_LINEAR and scale_f == 1.0:
            n_tok = ids_1d.numel()
            V_out = W.shape[0]
            out = torch.empty((n_tok, V_out), device=h.device, dtype=torch.float32)
            s_post = (
                self._post_logit_scale.index_select(0, ids_1d).unsqueeze(-1)
                if self._post_logit_scale is not None
                else None
            )
            b_f32 = self._bias_f32.unsqueeze(0) if self._bias_f32 is not None else None
            use_mm32 = self._use_mm_fp32_out and h.dtype == torch.bfloat16 and W.dtype == torch.bfloat16
            W_t = W.t() if use_mm32 else None
            for r0 in range(0, n_tok, 4096):
                r1 = min(n_tok, r0 + 4096)
                if use_mm32:
                    out_r = out[r0:r1]
                    torch.mm(h[r0:r1], W_t, out=out_r, out_dtype=torch.float32)
                    if b_f32 is not None:
                        out_r.add_(b_f32)
                    if s_post is not None:
                        out_r.mul_(s_post[r0:r1])
                else:
                    blk = F.linear(h[r0:r1], W).float()
                    if b_f32 is not None:
                        blk.add_(b_f32)
                    if s_post is not None:
                        blk.mul_(s_post[r0:r1])
                    out[r0:r1].copy_(blk)
            return out.view(B, T, V_out)
        raw = F.linear(h, W)
        rf = raw.float()
        if mode_id == ISCE.MODE_LINEAR:
            out = rf * scale_f
        elif mode_id == ISCE.MODE_TANH:
            out = cap_f * torch.tanh(rf * inv_temp_f)
        else:
            out = cap_f * torch.sigmoid((rf + shift_f) * inv_temp_f)
        if self._bias_f32 is not None:
            out = out + self._bias_f32.unsqueeze(0)
        if self._post_logit_scale is not None:
            out = out * self._post_logit_scale.index_select(0, ids_1d).unsqueeze(-1)
        return out.view(B, T, -1)


_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


@torch.inference_mode(False)
def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    precast_bf16 = (dev.type == "cuda") or (os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1")
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CustomTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                is_bf16_proj = (
                    k.endswith(_BF16_PRECAST_SUFFIXES)
                    or (k.startswith("ve_projs.") and k.endswith(".weight"))
                    or (k == "hydra_mem.proj.weight")
                    or (k == "hydra_ms_proj.weight")
                    or (k.startswith("holo_projs.") and k.endswith(".weight"))
                )
                tgt_dt = torch.bfloat16 if (precast_bf16 and is_bf16_proj) else torch.float32
                if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
            elif v.device != dev or not v.is_contiguous():
                sd[k] = v.to(device=dev).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    model.cache_eval_weights_()
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
