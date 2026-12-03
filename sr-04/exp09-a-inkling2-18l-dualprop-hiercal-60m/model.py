"""Fourier-FA3 Unlooped Inkling 2 Mini (`18L x D=1024, loop_num_passes=1`, pure static Group A trunk).

Group A — New trunk (`sr-04/exp09-a-inkling2-18l-dualprop-hiercal-60m`, builds on `sr-04/exp08`
+ Fused SM90 `inkling_attnres_v2` + Packed Training WGMMA GEMMs + Dual-Stream Power-2 `<tool_args>` Sampling
+ 4-Way Repo-Disjoint `ResBias + 3-Level Hierarchical post_id_inv_tau` Calibration):
  1. Unlooped `18L x D=1024` Inkling 2 Mini (`D=1024, H=16, KV=4, hd=64, I=3072, layers=18, loop_num_passes=1`,
     `n_layers_per_attn_res_block=6`, `~218M` non-embedding trunk params + `11.9M` 6-table `HydraLexicalMemory`):
       - Eliminates looped weight tying (`loop_num_passes=1`) and dead `MessageGate`/`message_queries` parameters (`0`
         unused/None-grad tensors), dedicating unique untied weights to every physical visit (`~5,600` steps in 1h).
       - Preserves all core Inkling 2 Mini inductive biases: `5:1` sliding-1024 : Full-32K schedule (`L5, L11, L17`),
         `<eos>`-isolated 4-tap static/dynamic K/V & post-sublayer short convs, L2-clipped Q/K + unweighted V-RMSNorm,
         input-conditioned relative-lag bias + attention sinks, `BlockAttnRes`, and softcapped SwiGLU FFN.
  2. Architectural & kernel stack:
       - `FourierSplitBandInklingAttn` (`inkling_attn_fourier.py`): exact Triton near-band (`dist < 64` + sinks, dense
         zero-atomic `dlog` backward) + exact 32-frequency DCT-II Rotary-Phase Hopper FA3 WGMMA mid-band (`64 <= dist < 1024`,
         `hd_qk=128`) across ALL 18 layers + Hopper FA3 WGMMA far-band (`dist >= 1024`, `hd_qk=64`) on Full-32K layers.
       - `HydraLexicalMemory` (`source0=True`): `<eos>`-isolated canonical-surface `{2, 3, skip-2, 4}`-gram 6-table hash
         memory (`primes=(16381, 16411, 32749, 32771, 24593, 49157)`, `hd=64`), RMSNormed and projected to unit-RMS `D`
         as `normed_blocks[0]` so every layer's `BlockAttnRes` routes multi-gram lexical context (`0` cross-doc leakage).
       - `SublayerScale(post_attn_scale=2.0, post_mlp_scale=0.5)`, `Q-Canon` + `Canon-D` unit-gain convs, `Boundary MSAR-12`,
         `LexSym` coupled `DualSurface` init (`indep_head=True`), `CopyTikTok` `system_bodies`, and `Repo-Sqrt ArgsOnly-LSE0`.
  3. Pure-static stateless causal evaluation, zero stateful or non-static modules.

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
"""
import base64
import json
import math
import os
import re
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fourier as IAF
import inkling_attnres as IAR
import inkling_msar12 as IMS
import inkling_sconv as ISC
import lexical as LEX
from short_decode import decode as _short_decode

try:
    import triton
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001
_BOS_STR = "<|begin_of_text|>"
_SYS_HDR_STR = "<|start_header_id|>system<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_EMPTY_I64 = np.empty(0, dtype=np.int64)

# IsoHomoCopyTikTok lossless byte-level BPE regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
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
    arch="fourier_unlooped_inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=18,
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
    n_layers_per_attn_res_block=6,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=6,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    checkpoint_mode="none",        # "none" | "split_all" | "split_pass01" | "pass01" | "all"
    emb_drop=0.0,
    indep_head=True,
    use_lexsym=True,
    # Architectural & kernel switches (all default-compatible):
    attn_bias_mode="hyb",
    use_fourier_attn=True,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    use_sublayer_scale=True,
    post_attn_scale=2.0,
    post_mlp_scale=0.5,
    use_hydra_mem=True,
    hydra_hd=64,
    hydra_primes=[16381, 16411, 32749, 32771, 24593, 49157],
    lops_scales=False,
    ve_mode="none",                # "none" | "phys3" | "lex_b3" | "pass5_prevnorm" | "pass5_postvnorm"
    ve_gate_dim=32,
    use_smear_gate=True,
    smear_dim=16,
    use_dualsurface=False,
    use_msar12=True,
    use_q_canon=True,
    use_canon_d=True,
    use_full_xsa=False,
    use_blexmixv=False,
    blex_every=3,
    blex_gate_dim=32,
    blex_gate_bias=-1.5,
    has_head_bias=False,
    learn_head_bias=False,
    has_post_id_tau=False,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok) & Conjugate / Surface Tables
# ==============================================================================
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets
    and optional runtime-discovered `<|system_prompt_{k}|>` macro tokens."""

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
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.system_bodies = [str(b) for b in (system_bodies or ()) if b]

        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        for k in range(len(self.system_bodies)):
            tok_name = f"<|system_prompt_{k}|>"
            if tok_name not in self.special_tokens:
                max_id += 1
                self.special_tokens[tok_name] = max_id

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

        self._sys_body_to_prefix_no_bos = {}
        self._sys_body_to_prefix_bos = {}
        self._max_sys_chars = 0
        if self.system_bodies:
            sh_id = self.special_tokens.get("<|start_header_id|>")
            eh_id = self.special_tokens.get("<|end_header_id|>")
            eot_id = self.special_tokens.get("<|eot_id|>")
            sys_role_ids = self._enc.encode("system", allowed_special="all")
            for k, body in enumerate(self.system_bodies):
                tok_name = f"<|system_prompt_{k}|>"
                sid = self.special_tokens[tok_name]
                pb[sid] = body.encode("utf-8")
                if sh_id is not None and eh_id is not None and eot_id is not None and body not in self._sys_body_to_prefix_no_bos:
                    p_nb = np.asarray([sh_id, *sys_role_ids, eh_id, sid, eot_id], dtype=np.int64)
                    p_wb = np.asarray([self.bos_id, sh_id, *sys_role_ids, eh_id, sid, eot_id], dtype=np.int64)
                    self._sys_body_to_prefix_no_bos[body] = p_nb
                    self._sys_body_to_prefix_bos[body] = p_wb
                    if len(body) > self._max_sys_chars:
                        self._max_sys_chars = len(body)

        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def _split_system(self, text: str):
        """Splits a leading `<|start_header_id|>system<|end_header_id|>{body}<|eot_id|>` into `(prefix_ids, rest)`."""
        if not self._sys_body_to_prefix_no_bos or not text:
            return _EMPTY_I64, text
        has_bos = text.startswith(_BOS_STR)
        off0 = len(_BOS_STR) if has_bos else 0
        if not text.startswith(_SYS_HDR_STR, off0):
            return _EMPTY_I64, text
        b0 = off0 + len(_SYS_HDR_STR)
        b1 = text.find(_EOT_STR, b0, b0 + self._max_sys_chars + 16)
        if b1 < 0:
            return _EMPTY_I64, text
        body = text[b0:b1]
        pref = (self._sys_body_to_prefix_bos if has_bos else self._sys_body_to_prefix_no_bos).get(body)
        if pref is None:
            return _EMPTY_I64, text
        return pref, text[b1 + len(_EOT_STR):]

    def encode(self, text: str) -> list:
        pref, rest = self._split_system(text)
        tail = self._enc.encode(rest, allowed_special="all") if rest else []
        if len(pref):
            return pref.tolist() + tail
        return tail

    def encode_to_numpy(self, text: str) -> np.ndarray:
        pref, rest = self._split_system(text)
        if rest:
            try:
                tail = self._enc.encode_to_numpy(rest, allowed_special="all")
            except UnicodeEncodeError:
                tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.int64)
        else:
            tail = _EMPTY_I64
        if len(pref):
            if len(tail) == 0:
                return pref.copy()
            out = np.empty(len(pref) + len(tail), dtype=tail.dtype)
            out[:len(pref)] = pref
            out[len(pref):] = tail
            return out
        return tail

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self._sys_body_to_prefix_no_bos:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        prefs = []
        rests = []
        for t in texts:
            p, r = self._split_system(t)
            prefs.append(p)
            rests.append(r)
        tails = self._enc.encode_batch(rests, num_threads=max(1, int(num_threads)), allowed_special="all")
        return [(p.tolist() + tl) if len(p) else tl for p, tl in zip(prefs, tails)]

    decode = _short_decode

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
        if self.system_bodies:
            payload["system_bodies"] = self.system_bodies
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
            system_bodies=d.get("system_bodies"),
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
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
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


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def _act_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1":
        return torch.bfloat16
    return x.dtype if x.is_floating_point() else torch.float32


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
    cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float, window: int = 1024, rel_ext: int = 1024
):
    """Precompute per-token document bounds, log-position scale, 3-lag masks, and step-cached Fourier split-band pack."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_start._split_band_pack = {}
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3, None, None


def _use_triton_kernels(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and x.is_cuda)


# Re-export short-conv entry points so `torch.compile` traces the custom ops cleanly
static_sconv = ISC.static_sconv
canon_sconv = ISC.canon_sconv
dynamic_sconv = ISC.dynamic_sconv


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


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Compiled Sublayers
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    return IAR.block_attn_res(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    return IAR.message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = _act_dtype(h)
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = block_attn_res_dispatch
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


def _apply_v_norm_and_ve(
    v_conv: torch.Tensor,
    v_in: torch.Tensor,
    ve_tok,
    ve_gate_w,
    KV: int,
    hd: int,
    ve_gate_dim: int,
    ve_prevnorm: bool,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N = v_conv.shape[0]
    if ve_tok is None or ve_gate_w is None:
        return unweighted_rms_norm_f32(v_conv, eps).to(out_dtype)
    ve_g = 2.0 * torch.sigmoid(
        F.linear(v_in[:, :ve_gate_dim], ve_gate_w.squeeze(1).to(v_in.dtype)).float()
    )
    ve_add = ve_tok.view(N, KV, hd).float() * ve_g.unsqueeze(-1)
    if ve_prevnorm:
        return unweighted_rms_norm_f32(v_conv.float() + ve_add, eps).to(out_dtype)
    return (unweighted_rms_norm_f32(v_conv, eps) + ve_add).to(out_dtype)


def _apply_blexmixv(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    x0,
    blex_w,
    blex_gate,
    blex_bias,
    KV: int,
    hd: int,
    blex_gd: int,
) -> torch.Tensor:
    if blex_w is None or x0 is None:
        return v_raw
    N = v_raw.shape[0]
    dt = v_raw.dtype
    ve = F.linear(x0, blex_w if blex_w.dtype == dt else blex_w.to(dt)).view(N, KV, hd)
    sig = torch.sigmoid(
        F.linear(v_in[:, :blex_gd].float(), blex_gate.view(KV, blex_gd).float(), blex_bias.float())
    )
    w_cur = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    w_x0 = (2.0 * sig).to(dt).unsqueeze(-1)
    return (w_cur * v_raw.view(N, KV, hd) + w_x0 * ve).reshape(N, KV * hd)


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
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
    ve_tok,
    ve_gate_w,
    x0,
    blex_w,
    blex_gate,
    blex_bias,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    ve_gate_dim: int,
    blex_gate_dim: int,
    ve_prevnorm: bool,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_dim = H * hd
    kv_dim = KV * hd
    rel_dim = H * d_rel
    if q_in is k_in and q_in is v_in:
        w_pack = torch.cat(
            [
                wq if wq.dtype == dt else wq.to(dt),
                wk if wk.dtype == dt else wk.to(dt),
                wv if wv.dtype == dt else wv.to(dt),
                wsink if wsink.dtype == dt else wsink.to(dt),
                wrel if wrel.dtype == dt else wrel.to(dt),
            ],
            dim=0,
        )
        packed = F.linear(q_in, w_pack)
        q_raw = packed[:, :q_dim]
        if q_canon_w is not None:
            q_raw = canon_sconv(q_raw.contiguous(), q_canon_w, same1, same2, same3)
        q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)
        if blex_w is None or x0 is None:
            kv_raw = packed[:, q_dim:q_dim + 2 * kv_dim].contiguous()
            kv_w = torch.cat([k_sconv_w, v_sconv_w], dim=-1)
            kv_conv = static_sconv(kv_raw, kv_w, same1, same2, same3)
            k = l2_clip(kv_conv[:, :kv_dim].view(N, KV, hd), qk_clip)
            v_conv = kv_conv[:, kv_dim:].view(N, KV, hd)
        else:
            k_raw = packed[:, q_dim:q_dim + kv_dim].contiguous()
            v_raw = packed[:, q_dim + kv_dim:q_dim + 2 * kv_dim].contiguous()
            k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
            k = l2_clip(k_conv, qk_clip)
            v_in_sc = _apply_blexmixv(v_raw, v_in, x0, blex_w, blex_gate, blex_bias, KV, hd, blex_gate_dim)
            v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        v = _apply_v_norm_and_ve(v_conv, v_in, ve_tok, ve_gate_w, KV, hd, ve_gate_dim, ve_prevnorm, eps, dt)
        s0 = q_dim + 2 * kv_dim
        sinks = packed[:, s0:s0 + H].float()
        rel_raw = packed[:, s0 + H:s0 + H + rel_dim].view(N, H, d_rel)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq if wq.dtype == dt else wq.to(dt))
    if q_canon_w is not None:
        q_raw = canon_sconv(q_raw, q_canon_w, same1, same2, same3)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk if wk.dtype == dt else wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == dt else wv.to(dt))
    v_in_sc = _apply_blexmixv(v_raw, v_in, x0, blex_w, blex_gate, blex_bias, KV, hd, blex_gate_dim)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = _apply_v_norm_and_ve(v_conv, v_in, ve_tok, ve_gate_w, KV, hd, ve_gate_dim, ve_prevnorm, eps, dt)

    sinks = F.linear(q_in, wsink if wsink.dtype == dt else wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel if wrel.dtype == dt else wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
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
    ve_tok,
    ve_gate_w,
    x0,
    blex_w,
    blex_gate,
    blex_bias,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    ve_gate_dim: int,
    blex_gate_dim: int,
    ve_prevnorm: bool,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_dim = H * hd
    rel_dim = H * d_rel
    w_qsr = torch.cat(
        [
            wq if wq.dtype == dt else wq.to(dt),
            wsink if wsink.dtype == dt else wsink.to(dt),
            wrel if wrel.dtype == dt else wrel.to(dt),
        ],
        dim=0,
    )
    qsr = F.linear(q_in, w_qsr)
    q_raw = qsr[:, :q_dim]
    if q_canon_w is not None:
        q_raw = canon_sconv(q_raw.contiguous(), q_canon_w, same1, same2, same3)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk if wk.dtype == dt else wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == dt else wv.to(dt))
    v_in_sc = _apply_blexmixv(v_raw, v_in, x0, blex_w, blex_gate, blex_bias, KV, hd, blex_gate_dim)
    v_conv = dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = _apply_v_norm_and_ve(v_conv, v_in, ve_tok, ve_gate_w, KV, hd, ve_gate_dim, ve_prevnorm, eps, dt)

    sinks = qsr[:, q_dim:q_dim + H].float()
    rel_raw = qsr[:, q_dim + H:q_dim + H + rel_dim].view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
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
    pa_scale: float = 1.0,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate if wo_gate.dtype == dt else wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo if wo.dtype == dt else wo.to(dt))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale if pa_scale != 1.0 else out


def _mlp_and_sconv_prenormed(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    mlp_canon_w,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale: float = 1.0,
):
    dt = h.dtype
    I_dim = wg.shape[0]
    w_gu = torch.cat(
        [
            wg if wg.dtype == dt else wg.to(dt),
            wu if wu.dtype == dt else wu.to(dt),
        ],
        dim=0,
    )
    gu = F.linear(h, w_gu)
    gate = gu[:, :I_dim].float()
    up = gu[:, I_dim:].float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    if mlp_canon_w is not None:
        act = canon_sconv(act, mlp_canon_w, same1, same2, same3)
    out = F.linear(act, wd if wd.dtype == dt else wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale if pm_scale != 1.0 else res


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    mlp_canon_w,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: float = 1.0,
):
    dt = _act_dtype(mlp_in_f32)
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    return _mlp_and_sconv_prenormed(
        h, wg, wu, wd, mlp_canon_w, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
    )


def _apply_full_xsa(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Parameter-free GQA Exclusive Self-Attention (`XSA`): projects out unit-normalized post-norm `v` per KV group."""
    N, H, hd = attn_out.shape
    KV = v.shape[1]
    rep = H // KV
    ao_g = attn_out.float().view(N, KV, rep, hd)
    vn_g = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
    dot = (ao_g * vn_g).sum(dim=-1, keepdim=True)
    return (ao_g - dot * vn_g).view(N, H, hd).to(attn_out.dtype)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_prenormed


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    try:
        import torch._dynamo as _dyn
        _dyn.config.cache_size_limit = max(64, int(getattr(_dyn.config, "cache_size_limit", 8)))
        if hasattr(_dyn.config, "recompile_limit"):
            _dyn.config.recompile_limit = max(64, int(_dyn.config.recompile_limit))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_prenormed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class HydraLexicalMemory(nn.Module):
    """`<eos>`-isolated Canonical-Surface `{2, 3, skip-2, 4}`-gram 6-table `HydraLexicalMemory` (`source0=True` unit-RMS block)."""

    def __init__(
        self,
        vocab: int,
        hidden: int,
        primes=(16381, 16411, 32749, 32771, 24593, 49157),
        hd: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.sizes = tuple(int(p) for p in primes)
        assert len(self.sizes) == 6
        self.hd = int(hd)
        self.eps = float(eps)
        self.pad_id = int(vocab) + 1
        self.register_buffer("canon_lut", torch.arange(int(vocab), dtype=torch.int32), persistent=True)
        self.tables = nn.ModuleList([nn.Embedding(sz, self.hd) for sz in self.sizes])
        cat_dim = len(self.sizes) * self.hd
        self.norm = nn.Parameter(torch.ones(cat_dim))
        self.proj = nn.Linear(cat_dim, int(hidden), bias=False)
        self._eval_proj_w = None

    @torch.no_grad()
    def build_eval_pack_(self, dt: torch.dtype):
        self._eval_proj_w = self.proj.weight.to(dt).contiguous()

    @torch.no_grad()
    def clear_eval_pack_(self):
        self._eval_proj_w = None

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, act_dtype: torch.dtype) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return ids.new_empty((0, self.proj.out_features), dtype=act_dtype)
        t0 = self.canon_lut.index_select(0, ids).to(torch.int64)
        pos = torch.arange(N, device=ids.device, dtype=doc_start.dtype) - doc_start
        pad = self.pad_id
        t1 = torch.where(pos >= 1, t0.roll(1, 0), pad)
        t2 = torch.where(pos >= 2, t0.roll(2, 0), pad)
        t3 = torch.where(pos >= 3, t0.roll(3, 0), pad)
        s0, s1, s2, s3, s4, s5 = self.sizes
        cat = torch.cat(
            (
                self.tables[0]((t1 * 1315423911 + t0 * 2654435761) % s0),
                self.tables[1]((t1 * 1000003 + t0 * 1000033) % s1),
                self.tables[2]((t2 * 1000039 + t1 * 1000081 + t0 * 1000099) % s2),
                self.tables[3]((t2 * 1000117 + t1 * 1000121 + t0 * 1000133) % s3),
                self.tables[4]((t2 * 1000151 + t0 * 1000159) % s4),
                self.tables[5]((t3 * 1000171 + t2 * 1000183 + t1 * 1000187 + t0 * 1000193) % s5),
            ),
            dim=-1,
        )
        h_cat = IAR.rms_norm_bf16(cat, self.norm, self.eps, out_dtype=act_dtype)
        if not torch.is_grad_enabled() and self._eval_proj_w is not None and self._eval_proj_w.dtype == act_dtype:
            w_p = self._eval_proj_w
        else:
            w_p = self.proj.weight
            if w_p.dtype != act_dtype:
                w_p = w_p.to(act_dtype)
        proj_out = F.linear(h_cat, w_p)
        return IAR.unweighted_rms_norm_bf16(proj_out, self.eps, out_dtype=act_dtype)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"]) and (c["loop_num_passes"] > 1)
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.I = I
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_fourier_attn = bool(c.get("use_fourier_attn", False))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        use_sub = bool(c.get("use_sublayer_scale", False))
        self.post_attn_scale = float(c.get("post_attn_scale", 2.0)) if use_sub else 1.0
        self.post_mlp_scale = float(c.get("post_mlp_scale", 0.5)) if use_sub else 1.0
        self.lops_scales = bool(c.get("lops_scales", False)) and self.is_loop_layer and (c["loop_num_passes"] > 1)
        self.n_extra_passes = (c["loop_num_passes"] - 1) if self.lops_scales else 0
        self.use_q_canon = bool(c.get("use_q_canon", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_full_xsa = bool(c.get("use_full_xsa", False)) and (not self.is_sliding)
        blex_every = max(1, int(c.get("blex_every", 3)))
        self.has_blex = bool(c.get("use_blexmixv", False)) and ((layer_idx + 1) % blex_every == 0)
        self.blex_gate_dim = min(D, int(c.get("blex_gate_dim", 32)))
        self.blex_gate_bias_init = float(c.get("blex_gate_bias", -1.5))

        ve_mode = str(c.get("ve_mode", "none"))
        if ve_mode == "lex_b3":
            self.has_ve = self.is_block_boundary
        else:
            self.has_ve = ve_mode != "none"
        self.ve_prevnorm = (ve_mode != "pass5_postvnorm")
        self.ve_gate_dim = int(c.get("ve_gate_dim", 32))
        n_visits = int(c["loop_num_passes"]) if self.is_loop_layer else 1

        if layer_idx > 0:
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
        if self.use_q_canon:
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_canon", None)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.has_blex:
            self.blex_proj = nn.Linear(D, KV * hd, bias=False)
            self.blex_gate = nn.Parameter(torch.zeros(KV, 1, self.blex_gate_dim))
            self.blex_bias = nn.Parameter(torch.full((KV,), self.blex_gate_bias_init))
        else:
            self.blex_proj = None
            self.register_parameter("blex_gate", None)
            self.register_parameter("blex_bias", None)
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

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        if self.use_canon_d:
            self.mlp_act_canon = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_act_canon", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        # LoPS-Scales: per-pass 1D/3D routing, norm, temperature & relative-lag horizon modulation (`ndim != 2` -> Adam)
        if self.lops_scales:
            if self.is_sliding:
                self.attn_res_query_lops = nn.ParameterList([nn.Parameter(torch.zeros(D)) for _ in range(self.n_extra_passes)])
                self.input_layernorm_lops = nn.ParameterList([nn.Parameter(torch.ones(D)) for _ in range(self.n_extra_passes)])
            else:
                self.attn_res_query_lops = nn.ParameterList([nn.Parameter(torch.zeros(3, 1, D)) for _ in range(self.n_extra_passes)])
                self.q_input_layernorm_lops = nn.ParameterList([nn.Parameter(torch.ones(D)) for _ in range(self.n_extra_passes)])
                self.k_input_layernorm_lops = nn.ParameterList([nn.Parameter(torch.ones(D)) for _ in range(self.n_extra_passes)])
                self.v_input_layernorm_lops = nn.ParameterList([nn.Parameter(torch.ones(D)) for _ in range(self.n_extra_passes)])
            self.mlp_res_query_lops = nn.ParameterList([nn.Parameter(torch.zeros(D)) for _ in range(self.n_extra_passes)])
            self.post_attention_layernorm_lops = nn.ParameterList([nn.Parameter(torch.ones(D)) for _ in range(self.n_extra_passes)])
            self.q_scale_lops = nn.ParameterList([nn.Parameter(torch.ones(H * hd)) for _ in range(self.n_extra_passes)])
            self.rel_scale_lops = nn.ParameterList([nn.Parameter(torch.ones(H * d_rel)) for _ in range(self.n_extra_passes)])

        # Per-visit low-rank context VE gates (`[KV, 1, ve_gate_dim]`, `ndim == 3` -> Adam, zero-init -> `2*sigmoid(0) = 1.0`)
        if self.has_ve:
            self.ve_gates = nn.ParameterList(
                [nn.Parameter(torch.zeros(KV, 1, self.ve_gate_dim)) for _ in range(n_visits)]
            )
        self._eval_pack = None

    @torch.no_grad()
    def build_eval_pack_(self, dt: torch.dtype):
        """Precomputes packed WGMMA projection matrices & paired KV `static_sconv` taps for `no_grad` inference."""
        rel_f = self.rel_proj.weight.float().contiguous()
        rel_ref = (
            IAF.projected_rel_proj(rel_f, self.fourier_rel_near, self.fourier_rel_freqs).contiguous()
            if self.use_fourier_attn
            else rel_f
        )
        pack = {
            "dtype": dt,
            "wo_gate": self.o_gate_proj.weight.to(dt).contiguous(),
            "wo": self.o_proj.weight.to(dt).contiguous(),
            "w_gu": torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0).to(dt).contiguous(),
            "wd": self.down_proj.weight.to(dt).contiguous(),
            "rel_proj": rel_f,
            "rel_proj_ref": rel_ref,
            "w_blex": self.blex_proj.weight.to(dt).contiguous() if self.has_blex else None,
        }
        if self.is_sliding:
            pack["w_qkv_sr"] = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.sink_proj.weight, self.rel_linear.weight],
                dim=0,
            ).to(dt).contiguous()
            pack["kv_sconv"] = torch.cat([self.k_sconv, self.v_sconv], dim=-1).contiguous()
        else:
            pack["w_q_sr"] = torch.cat(
                [self.q_proj.weight, self.sink_proj.weight, self.rel_linear.weight], dim=0
            ).to(dt).contiguous()
            pack["wk"] = self.k_proj.weight.to(dt).contiguous()
            pack["wv"] = self.v_proj.weight.to(dt).contiguous()
            pack["k_wproj"] = self.k_sconv_proj.weight.to(dt).contiguous()
            pack["v_wproj"] = self.v_sconv_proj.weight.to(dt).contiguous()
        self._eval_pack = pack

    def _select_pass_params(self, pass_idx: int):
        if not self.lops_scales or pass_idx <= 0:
            if self.is_sliding:
                return (
                    self.attn_res_query, self.mlp_res_query,
                    self.input_layernorm, None, None,
                    self.post_attention_layernorm, self.q_scale, self.rel_scale,
                )
            return (
                self.attn_res_query, self.mlp_res_query,
                self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                self.post_attention_layernorm, self.q_scale, self.rel_scale,
            )
        ep = min(pass_idx - 1, self.n_extra_passes - 1)
        if self.is_sliding:
            return (
                self.attn_res_query_lops[ep], self.mlp_res_query_lops[ep],
                self.input_layernorm_lops[ep], None, None,
                self.post_attention_layernorm_lops[ep], self.q_scale_lops[ep], self.rel_scale_lops[ep],
            )
        return (
            self.attn_res_query_lops[ep], self.mlp_res_query_lops[ep],
            self.q_input_layernorm_lops[ep], self.k_input_layernorm_lops[ep], self.v_input_layernorm_lops[ep],
            self.post_attention_layernorm_lops[ep], self.q_scale_lops[ep], self.rel_scale_lops[ep],
        )

    def forward_pre(
        self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, pass_idx: int = 0, ve_tok=None, x0=None
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds, cu_seqlens = meta
        dtype = hidden_states.dtype
        (
            ar_q, _mr_q, ln_q_or_in, ln_k, ln_v, _post_ln, q_sc, rel_sc
        ) = self._select_pass_params(pass_idx)
        ve_gw = self.ve_gates[min(pass_idx, len(self.ve_gates) - 1)] if (self.has_ve and ve_tok is not None) else None
        blex_w = self.blex_proj.weight if self.has_blex else None
        ep = self._eval_pack if (not torch.is_grad_enabled() and self._eval_pack is not None and self._eval_pack["dtype"] == dtype) else None

        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = IAR.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, ar_q, ln_q_or_in, self.eps, out_dtype=dtype
                )
                if ep is not None:
                    N = q_in.shape[0]
                    q_dim = self.H * self.hd
                    kv_dim = self.KV * self.hd
                    rel_dim = self.H * self.d_rel
                    packed = F.linear(q_in, ep["w_qkv_sr"])
                    q_raw = packed[:, :q_dim]
                    if self.q_canon is not None:
                        q_raw = canon_sconv(q_raw.contiguous(), self.q_canon, same1, same2, same3)
                    q = scaled_l2_clip(q_raw.view(N, self.H, self.hd), q_sc.view(self.H, self.hd), self.qk_clip)
                    if ep["w_blex"] is not None and x0 is not None:
                        k_raw = packed[:, q_dim:q_dim + kv_dim]
                        v_raw = packed[:, q_dim + kv_dim:q_dim + 2 * kv_dim]
                        v_in_sc = _apply_blexmixv(
                            v_raw, v_in, x0, ep["w_blex"], self.blex_gate, self.blex_bias,
                            self.KV, self.hd, self.blex_gate_dim,
                        )
                        kv_raw = torch.cat([k_raw, v_in_sc], dim=-1)
                    else:
                        kv_raw = packed[:, q_dim:q_dim + 2 * kv_dim].contiguous()
                    kv_conv = static_sconv(kv_raw, ep["kv_sconv"], same1, same2, same3)
                    k = l2_clip(kv_conv[:, :kv_dim].view(N, self.KV, self.hd), self.qk_clip)
                    v_conv = kv_conv[:, kv_dim:].view(N, self.KV, self.hd)
                    v = _apply_v_norm_and_ve(
                        v_conv, v_in, ve_tok, ve_gw, self.KV, self.hd, self.ve_gate_dim, self.ve_prevnorm, self.eps, dtype
                    )
                    s0 = q_dim + 2 * kv_dim
                    sinks = packed[:, s0:s0 + self.H].float()
                    rel_raw = packed[:, s0 + self.H:s0 + self.H + rel_dim].view(N, self.H, self.d_rel)
                    rel_states = scaled_l2_clip(rel_raw, rel_sc.view(self.H, self.d_rel), self.rel_clip)
                    return q, k, v, rel_states, sinks, q_in
            else:
                h_in = hidden_states if ar_q is None else _BLOCK_AR(normed_blocks, hidden_states, ar_q, self.eps)
                qm, km, vm, mm = messages
                q_in = IAR.rms_norm_bf16(self.q_msg_gate(h_in, qm), ln_q_or_in, self.eps, out_dtype=dtype)
                k_in = IAR.rms_norm_bf16(self.k_msg_gate(h_in, km), ln_q_or_in, self.eps, out_dtype=dtype)
                v_in = IAR.rms_norm_bf16(self.v_msg_gate(h_in, vm), ln_q_or_in, self.eps, out_dtype=dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, q_sc, self.q_canon,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, rel_sc,
                same1, same2, same3, ve_tok, ve_gw,
                x0, blex_w, self.blex_gate, self.blex_bias,
                self.H, self.KV, self.hd, self.d_rel, self.ve_gate_dim, self.blex_gate_dim, self.ve_prevnorm,
                self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if messages is None:
                if ar_q is None:
                    q_in = IAR.rms_norm_bf16(hidden_states, ln_q_or_in, self.eps, out_dtype=dtype)
                    k_in = IAR.rms_norm_bf16(hidden_states, ln_k, self.eps, out_dtype=dtype)
                    v_in = IAR.rms_norm_bf16(hidden_states, ln_v, self.eps, out_dtype=dtype)
                else:
                    q_in, k_in, v_in = IAR.block_attn_res_rms_norm_3way(
                        normed_blocks, hidden_states, ar_q, ln_q_or_in, ln_k, ln_v, self.eps, out_dtype=dtype
                    )
            else:
                if ar_q is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, ar_q, self.eps)
                qm, km, vm, mm = messages
                q_in = IAR.rms_norm_bf16(self.q_msg_gate(qh, qm), ln_q_or_in, self.eps, out_dtype=dtype)
                k_in = IAR.rms_norm_bf16(self.k_msg_gate(kh, km), ln_k, self.eps, out_dtype=dtype)
                v_in = IAR.rms_norm_bf16(self.v_msg_gate(vh, vm), ln_v, self.eps, out_dtype=dtype)
            if ep is not None:
                N = q_in.shape[0]
                ls = log_scale[:, None, None]
                q_dim = self.H * self.hd
                rel_dim = self.H * self.d_rel
                qsr = F.linear(q_in, ep["w_q_sr"])
                q_raw = qsr[:, :q_dim]
                if self.q_canon is not None:
                    q_raw = canon_sconv(q_raw.contiguous(), self.q_canon, same1, same2, same3)
                q = (scaled_l2_clip(q_raw.view(N, self.H, self.hd), q_sc.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)
                k_raw = F.linear(k_in, ep["wk"])
                k_conv = dynamic_sconv(k_raw, k_in, self.k_sconv_static, ep["k_wproj"], same1, same2, same3, self.KV).view(N, self.KV, self.hd)
                k = l2_clip(k_conv, self.qk_clip)
                v_raw = F.linear(v_in, ep["wv"])
                v_in_sc = _apply_blexmixv(
                    v_raw, v_in, x0, ep["w_blex"], self.blex_gate, self.blex_bias,
                    self.KV, self.hd, self.blex_gate_dim,
                )
                v_conv = dynamic_sconv(v_in_sc, v_in, self.v_sconv_static, ep["v_wproj"], same1, same2, same3, self.KV).view(N, self.KV, self.hd)
                v = _apply_v_norm_and_ve(
                    v_conv, v_in, ve_tok, ve_gw, self.KV, self.hd, self.ve_gate_dim, self.ve_prevnorm, self.eps, dtype
                )
                sinks = qsr[:, q_dim:q_dim + self.H].float()
                rel_raw = qsr[:, q_dim + self.H:q_dim + self.H + rel_dim].view(N, self.H, self.d_rel)
                rel_states = (scaled_l2_clip(rel_raw, rel_sc.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)
                return q, k, v, rel_states, sinks, q_in
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, q_sc, self.q_canon,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, rel_sc,
                log_scale, same1, same2, same3, ve_tok, ve_gw,
                x0, blex_w, self.blex_gate, self.blex_bias,
                self.H, self.KV, self.hd, self.d_rel, self.ve_gate_dim, self.blex_gate_dim, self.ve_prevnorm,
                self.qk_clip, self.rel_clip, self.eps,
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _log_scale, _same1, _same2, _same3, _slide_bounds, _full_bounds, cu_seqlens = meta
        ep = self._eval_pack if (not torch.is_grad_enabled() and self._eval_pack is not None) else None
        can_fourier = (
            self.use_fourier_attn
            and (self.fourier_rel_near in (64, 128))
            and (min(self.window, self.rel_ext) > self.fourier_rel_near)
            and ((self.rel_ext - self.fourier_rel_near) > self.fourier_rel_freqs)
        )
        if _use_triton_kernels(q) and q.shape[0] > 0 and can_fourier:
            rel_w = ep["rel_proj"] if ep is not None else self.rel_proj.weight
            ao = IAF.inkling_attn_fourier(
                q, k, v, rel_states, rel_w, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                near_win=self.fourier_rel_near, nfreq=self.fourier_rel_freqs,
            )
        else:
            if ep is not None:
                rel_w = ep["rel_proj_ref"] if can_fourier else ep["rel_proj"]
            else:
                rel_w = (
                    IAF.projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                    if can_fourier
                    else self.rel_proj.weight
                )
            ao = inkling_attn_ref(
                q, k, v, rel_states, rel_w, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_full_xsa and ao.shape[0] > 0:
            ao = _apply_full_xsa(ao, v)
        return ao

    def forward_post(self, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, pass_idx: int = 0, msar_w12=None):
        doc_start, doc_end, _log_scale, same1, same2, same3, _slide_bounds, _full_bounds, _cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        (
            _ar_q, mr_q, _ln_q_or_in, _ln_k, _ln_v, post_ln, _q_sc, _rel_sc
        ) = self._select_pass_params(pass_idx)
        ep = self._eval_pack if (not torch.is_grad_enabled() and self._eval_pack is not None and self._eval_pack["dtype"] == dtype) else None

        if ep is not None:
            N = q_in.shape[0]
            gate = torch.sigmoid(F.linear(q_in, ep["wo_gate"]).float())
            gated = (attn_out.reshape(N, -1).float() * gate).to(dtype)
            proj = F.linear(gated, ep["wo"])
            a_f32 = static_sconv(proj, self.post_attn_sconv, same1, same2, same3).float()
            if self.post_attn_scale != 1.0:
                a_f32 = a_f32 * self.post_attn_scale
        else:
            a_f32 = _ATTN_POST(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
            )

        if self.is_block_boundary:
            normed_br = IAR.unweighted_rms_norm_bf16(block_residual, self.eps, out_dtype=dtype)
            if msar_w12 is not None:
                msar_br = IMS.unit_msar12(normed_br, msar_w12, doc_start, doc_end)
                normed_br_out = (normed_br, msar_br)
                mlp_blocks = [*normed_blocks, normed_br, msar_br]
            else:
                normed_br_out = (normed_br,)
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br_out = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None:
            h_m = IAR.block_attn_res_rms_norm(mlp_blocks, residual, mr_q, post_ln, self.eps, out_dtype=dtype)
            if ep is not None:
                gu = F.linear(h_m, ep["w_gu"])
                gate_m = gu[:, :self.I].float()
                up_m = gu[:, self.I:].float()
                act = (softcap(gate_m, self.gate_cap) * torch.sigmoid(gate_m) * softcap(up_m, self.up_cap)).to(dtype)
                if self.mlp_act_canon is not None:
                    act = canon_sconv(act, self.mlp_act_canon, same1, same2, same3)
                out_m = F.linear(act, ep["wd"])
                m_f32 = static_sconv(out_m, self.post_mlp_sconv, same1, same2, same3).float()
                if self.post_mlp_scale != 1.0:
                    m_f32 = m_f32 * self.post_mlp_scale
            else:
                m_f32 = _MLP_POST_NORMED(
                    h_m,
                    self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.mlp_act_canon, self.post_mlp_sconv, same1, same2, same3,
                    self.gate_cap, self.up_cap, self.post_mlp_scale,
                )
        else:
            m_in = self.mlp_msg_gate(_BLOCK_AR(mlp_blocks, residual, mr_q, self.eps), messages[3])
            if ep is not None:
                h_m = IAR.rms_norm_bf16(m_in, post_ln, self.eps, out_dtype=dtype)
                gu = F.linear(h_m, ep["w_gu"])
                gate_m = gu[:, :self.I].float()
                up_m = gu[:, self.I:].float()
                act = (softcap(gate_m, self.gate_cap) * torch.sigmoid(gate_m) * softcap(up_m, self.up_cap)).to(dtype)
                if self.mlp_act_canon is not None:
                    act = canon_sconv(act, self.mlp_act_canon, same1, same2, same3)
                out_m = F.linear(act, ep["wd"])
                m_f32 = static_sconv(out_m, self.post_mlp_sconv, same1, same2, same3).float()
                if self.post_mlp_scale != 1.0:
                    m_f32 = m_f32 * self.post_mlp_scale
            else:
                h_m = IAR.rms_norm_bf16(m_in, post_ln, self.eps, out_dtype=dtype)
                m_f32 = _MLP_POST_NORMED(
                    h_m,
                    self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.mlp_act_canon, self.post_mlp_sconv, same1, same2, same3,
                    self.gate_cap, self.up_cap, self.post_mlp_scale,
                )
        return (residual + m_f32).to(dtype), normed_br_out

    def forward_split_ckpt(
        self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta,
        pass_idx: int = 0, ve_tok=None, msar_w12=None, x0=None,
    ):
        """Split checkpoint (`sr-71/d-inkling-ckpt`): checkpoint(pre) -> attention (kept) -> checkpoint(post)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, pass_idx, ve_tok, x0, use_reentrant=False
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx, msar_w12,
            use_reentrant=False,
        )

    def forward(
        self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta,
        pass_idx: int = 0, ve_tok=None, msar_w12=None, x0=None,
    ):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(
            hidden_states, normed_blocks, messages, meta, pass_idx, ve_tok, x0
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx, msar_w12)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, surface_rows=None):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        V = self.c["vocab"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        num_loop = max(0, self.c["loop_end"] - self.c["loop_start"])
        n_passes = self.c["loop_num_passes"]
        block_sz = int(self.c["n_layers_per_attn_res_block"])

        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_hydra_mem = bool(self.c.get("use_hydra_mem", False))
        if self.use_hydra_mem:
            self.hydra_mem = HydraLexicalMemory(
                vocab=V,
                hidden=D,
                primes=self.c.get("hydra_primes", [16381, 16411, 32749, 32771, 24593, 49157]),
                hd=int(self.c.get("hydra_hd", 64)),
                eps=self.c["eps"],
            )
        else:
            self.hydra_mem = None
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])

        self.use_msar12 = bool(self.c.get("use_msar12", False))
        if self.use_msar12:
            n_msar = (self.c["layers"] + block_sz - 1) // block_sz
            self.msar_w12 = nn.ParameterList([nn.Parameter(torch.zeros(12, 1, D)) for _ in range(n_msar)])
        else:
            self.msar_w12 = None

        self.lops_scales = bool(self.c.get("lops_scales", False)) and (n_passes > 1)
        if n_passes <= 1:
            self.register_parameter("message_queries", None)
            self.message_queries_lops = None
        elif self.lops_scales and n_passes > 2:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
            self.message_queries_lops = nn.ParameterList(
                [nn.Parameter(torch.zeros(num_loop, 4, D)) for _ in range(n_passes - 2)]
            )
        else:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
            self.message_queries_lops = None

        self.ve_mode = str(self.c.get("ve_mode", "none"))
        if self.ve_mode in ("phys3", "lex_b3"):
            self.n_ve_banks = 3
        elif self.ve_mode in ("pass5_prevnorm", "pass5_postvnorm"):
            self.n_ve_banks = 2 + n_passes
        else:
            self.n_ve_banks = 0
        if self.n_ve_banks > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(self.n_ve_banks)])
            if self.ve_mode == "lex_b3":
                # 3D `[3, 1, KV * hd]` (`ndim != 2`) so `ShardedInklingMuonH` routes to `non_2d` Adam (`wd=0`)
                self.lex_mix_logit = nn.Parameter(torch.full((self.n_ve_banks, 1, KV * hd), -2.0))
            else:
                self.register_parameter("lex_mix_logit", None)
        else:
            self.ve_embeds = None
            self.register_parameter("lex_mix_logit", None)

        self.use_smear_gate = bool(self.c.get("use_smear_gate", False))
        self.smear_dim = int(self.c.get("smear_dim", 16))
        if self.use_smear_gate:
            self.smear_proj = nn.Parameter(torch.zeros(1, 1, self.smear_dim))
            self.smear_lambda = nn.Parameter(torch.zeros(D))

        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.indep_head = bool(self.c.get("indep_head", False))
        self.lm_head = nn.Linear(D, V, bias=False)
        if not self.indep_head:
            self.lm_head.weight = self.embed.weight

        self.learn_head_bias = bool(self.c.get("learn_head_bias", False))
        self.has_head_bias = bool(self.c.get("has_head_bias", False)) or self.learn_head_bias
        if self.learn_head_bias:
            self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        elif self.has_head_bias:
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)

        self.has_post_id_tau = bool(self.c.get("has_post_id_tau", False))
        if self.has_post_id_tau:
            self.register_buffer("post_id_inv_tau", torch.ones(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("post_id_inv_tau", None, persistent=False)

        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.use_dualsurface = bool(self.c.get("use_dualsurface", False)) and (surface_rows is not None)
        if self.use_dualsurface:
            self.register_buffer("surface_rows", surface_rows.long(), persistent=False)
            self.head_surface_rows = self.surface_rows
        else:
            self.surface_rows = None
            self.head_surface_rows = None
        if self.hydra_mem is not None and surface_rows is not None:
            self.set_hydra_canon_lut_(surface_rows[:, 0])
        self._ws_dirty = True

    @torch.no_grad()
    def set_hydra_canon_lut_(self, lut_1d):
        if self.hydra_mem is None or lut_1d is None:
            return
        t = torch.as_tensor(lut_1d, dtype=torch.int32, device=self.hydra_mem.canon_lut.device).reshape(-1)
        assert t.numel() == self.hydra_mem.canon_lut.numel()
        self.hydra_mem.canon_lut.copy_(t)
        self._ws_dirty = True

    def canon_parameters(self) -> list:
        """Returns zero-init unit-gain `Q-Canon` / `Canon-D` conv parameters for `canon_lr_scale` in Adam."""
        out = []
        for blk in self.layers:
            if blk.q_canon is not None:
                out.append(blk.q_canon)
            if blk.mlp_act_canon is not None:
                out.append(blk.mlp_act_canon)
        return out

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def set_head_bias_(self, bias_1d: torch.Tensor):
        b = bias_1d.detach().to(device=self.lm_head.weight.device, dtype=torch.float32).reshape(-1)
        assert b.numel() == self.lm_head.weight.shape[0]
        if isinstance(self.head_bias, nn.Parameter):
            self.head_bias.copy_(b)
        else:
            self._buffers.pop("head_bias", None)
            self.register_buffer("head_bias", b.clone(), persistent=True)
            self.has_head_bias = True
            self.c["has_head_bias"] = True
        self._ws_dirty = True

    @torch.no_grad()
    def set_post_id_inv_tau_(self, tau_1d):
        """Registers per-current-token inverse-temperature `post_id_inv_tau[V]` (or clears if `None`)."""
        if tau_1d is None:
            self._buffers.pop("post_id_inv_tau", None)
            self.register_buffer("post_id_inv_tau", None, persistent=False)
            self.has_post_id_tau = False
            self.c["has_post_id_tau"] = False
            self._ws_dirty = True
            return
        t = torch.as_tensor(tau_1d, dtype=torch.float32, device=self.lm_head.weight.device).reshape(-1)
        assert t.numel() == self.lm_head.weight.shape[0]
        self._buffers.pop("post_id_inv_tau", None)
        self.register_buffer("post_id_inv_tau", t.clone(), persistent=True)
        self.has_post_id_tau = True
        self.c["has_post_id_tau"] = True
        self._ws_dirty = True

    @torch.no_grad()
    def apply_logit_temperature_(self, inv_tau: float):
        """Folds scalar inverse-temperature `1 / tau*` in-place into `lm_head.weight` and `head_bias` (`0.000s` eval)."""
        if not self.indep_head:
            return
        s = float(inv_tau)
        if abs(s - 1.0) > 1e-7:
            self.lm_head.weight.mul_(s)
            if self.head_bias is not None:
                self.head_bias.mul_(s)
            self._ws_dirty = True

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Builds forward-only packed BF16 WGMMA projection weights & paired KV `static_sconv` taps across all blocks."""
        dev = self.embed.weight.device
        dt = _act_dtype(self.embed.weight)
        if dev.type == "cuda":
            if self.hydra_mem is not None:
                self.hydra_mem.build_eval_pack_(dt)
            for blk in self.layers:
                blk.build_eval_pack_(dt)

    @torch.no_grad()
    def clear_eval_pack_(self):
        if self.hydra_mem is not None:
            self.hydra_mem.clear_eval_pack_()
        for blk in self.layers:
            blk._eval_pack = None

    @torch.no_grad()
    def fold_dualsurface_for_save_(self):
        """Fold compile-away DualSurface slices in-place into `embed.weight` and `lm_head.weight` before save."""
        if self.use_dualsurface and self.surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            LEX.fold_surface_rows_(self.lm_head.weight, self.surface_rows)
            self.use_dualsurface = False
            self.c["use_dualsurface"] = False
            self.surface_rows = None
            self.head_surface_rows = None
            self._ws_dirty = True

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        if self.use_dualsurface and self.surface_rows is not None:
            LEX.zero_non_owner_(z, self.surface_rows)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", True)):
            if bool(self.c.get("use_lexsym", False)):
                z_head = z
            else:
                z_head = tn(self.lm_head.weight.shape)
                if self.use_dualsurface and self.surface_rows is not None:
                    LEX.zero_non_owner_(z_head, self.surface_rows)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        if self.hydra_mem is not None:
            hm = self.hydra_mem
            cat_dim = len(hm.sizes) * hm.hd
            for t in hm.tables:
                t.weight.copy_(tn(t.weight.shape) / float(cat_dim))
            hm.norm.fill_(1.0)
            hm.proj.weight.copy_(tn(hm.proj.weight.shape) / math.sqrt(cat_dim))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.post_id_inv_tau is not None:
            self.post_id_inv_tau.fill_(1.0)
        if self.msar_w12 is not None:
            for p_msar in self.msar_w12:
                p_msar.zero_()
                for lag in range(1, 12):
                    p_msar[lag].fill_(2.0 ** (-lag))
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.message_queries_lops is not None:
            for p in self.message_queries_lops:
                p.zero_()
        if self.ve_embeds is not None:
            for emb in self.ve_embeds:
                emb.weight.zero_()
            if self.lex_mix_logit is not None:
                self.lex_mix_logit.fill_(-2.0)
        if self.use_smear_gate:
            self.smear_proj.zero_()
            self.smear_lambda.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.q_canon is not None:
                blk.q_canon.zero_()
            if blk.mlp_act_canon is not None:
                blk.mlp_act_canon.zero_()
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
            if blk.lops_scales:
                for p in blk.attn_res_query_lops:
                    p.zero_()
                for p in blk.mlp_res_query_lops:
                    p.zero_()
                for p in blk.post_attention_layernorm_lops:
                    p.fill_(1.0)
                for p in blk.q_scale_lops:
                    p.fill_(1.0)
                for p in blk.rel_scale_lops:
                    p.fill_(1.0)
                if blk.is_sliding:
                    for p in blk.input_layernorm_lops:
                        p.fill_(1.0)
                else:
                    for p in blk.q_input_layernorm_lops:
                        p.fill_(1.0)
                    for p in blk.k_input_layernorm_lops:
                        p.fill_(1.0)
                    for p in blk.v_input_layernorm_lops:
                        p.fill_(1.0)
            if blk.has_ve:
                for p in blk.ve_gates:
                    p.zero_()
            if blk.has_blex:
                blk.blex_gate.zero_()
                blk.blex_bias.fill_(blk.blex_gate_bias_init)
        self.clear_eval_pack_()
        self._ws_dirty = True

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() if self.indep_head else 0
        hb = self.head_bias.numel() if isinstance(self.head_bias, nn.Parameter) else 0
        ve_p = sum(p.numel() for p in self.ve_embeds.parameters()) if self.ve_embeds is not None else 0
        hydra_tab_p = sum(t.weight.numel() for t in self.hydra_mem.tables) if self.hydra_mem is not None else 0
        hydra_tot_p = sum(p.numel() for p in self.hydra_mem.parameters()) if self.hydra_mem is not None else 0
        canon_p = sum(p.numel() for p in self.canon_parameters())
        non_emb = total - emb - head - hb - ve_p - hydra_tab_p
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head + hb,
            ve_params=ve_p,
            hydra_params=hydra_tot_p,
            canon_params=canon_p,
            embed_plus_head_params=emb + head + hb,
            non_embed_params=non_emb,
        )

    def _lookup_ve(self, stage_idx: int, ids: torch.Tensor, same1: torch.Tensor, act_dtype: torch.dtype):
        if self.ve_embeds is None:
            return None
        if self.ve_mode in ("phys3", "lex_b3"):
            bank = 0 if stage_idx == 0 else (2 if stage_idx >= (1 + self.c["loop_num_passes"]) else 1)
        else:
            bank = min(stage_idx, len(self.ve_embeds) - 1)
        e = self.ve_embeds[bank](ids)
        if self.ve_mode == "lex_b3" and self.lex_mix_logit is not None and e.shape[0] > 1:
            lam = torch.sigmoid(self.lex_mix_logit[bank].squeeze(0).float())
            ef = e.float()
            prev = ef[:-1] * same1
            mixed = torch.cat([ef[:1], (1.0 - lam) * ef[1:] + lam * prev], dim=0)
            return mixed.to(act_dtype)
        return e.to(act_dtype)

    def _msar_for_layer(self, layer_idx: int):
        if self.msar_w12 is None:
            return None
        bsz = int(self.c["n_layers_per_attn_res_block"])
        if layer_idx % bsz != 0:
            return None
        return self.msar_w12[layer_idx // bsz]

    def _pass_ckpt_kind(self, pass_idx: int, n_passes: int) -> str:
        """Returns `"none"`, `"split"`, or `"full"` for loop pass `pass_idx`."""
        if not (torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)):
            return "none"
        mode = str(self.c.get("checkpoint_mode", "split_pass01"))
        if mode == "none":
            return "none"
        if mode == "split_all":
            return "split"
        if mode == "split_pass01":
            return "split" if pass_idx < (n_passes - 1) else "none"
        if mode == "pass01":
            return "full" if pass_idx < (n_passes - 1) else "none"
        return "full"

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (or fp32 on CPU)."""
        if torch.is_grad_enabled() and self.layers and self.layers[0]._eval_pack is not None:
            self.clear_eval_pack_()
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"],
            window=self.c["sliding_window_size"], rel_ext=self.c["rel_extent"],
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds, cu_seqlens)

        if self.use_dualsurface and self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.use_smear_gate and x_emb.shape[0] > 1:
            g_tok = 2.0 * torch.sigmoid(
                F.linear(x_emb[1:, :self.smear_dim].float(), self.smear_proj.squeeze(1).float())
            )
            shifted = (x_emb[:-1].float() * same1) * g_tok
            x_f = x_emb.float()
            x_emb = torch.cat([x_f[:1], x_f[1:] + shifted * self.smear_lambda.float()], dim=0).to(x_emb.dtype)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)

        act_dt = _act_dtype(x_emb)
        hidden_states = IAR.rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=act_dt)
        x0 = hidden_states if bool(self.c.get("use_blexmixv", False)) else None
        normed_blocks: list = [self.hydra_mem(ids, doc_start, act_dt)] if self.hydra_mem is not None else []

        n_total_layers = len(self.layers)
        loop_start = min(self.c["loop_start"], n_total_layers)
        loop_end = min(max(loop_start, self.c["loop_end"]), n_total_layers)

        # Prelude (`L0..loop_start-1`, stage 0)
        ve_pre = self._lookup_ve(0, ids, same1, act_dt)
        for blk in self.layers[:loop_start]:
            mw = self._msar_for_layer(blk.layer_idx)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_pre, mw, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr]
            hidden_states = new_h
        del ve_pre

        if n_passes > 1:
            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            n_entry_add = 2 if self.use_msar12 else 1

        # Core Pass 0 (`L[loop_start..loop_end-1]`, stage 1)
        ve_p0 = self._lookup_ve(1, ids, same1, act_dt)
        ck_p0 = self._pass_ckpt_kind(0, n_passes)
        for blk in self.layers[loop_start:loop_end]:
            mw = self._msar_for_layer(blk.layer_idx)
            if ck_p0 == "split":
                new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, 0, ve_p0, mw, x0)
            elif ck_p0 == "full":
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, ve_p0, mw, x0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_p0, mw, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr]
            hidden_states = new_h
        del ve_p0

        # Core Passes `1 .. n_passes - 1`
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + n_entry_add:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            mq = (
                self.message_queries
                if (self.message_queries_lops is None or p_idx == 1)
                else self.message_queries_lops[min(p_idx - 2, len(self.message_queries_lops) - 1)]
            )
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, mq, eps)
            ve_pi = self._lookup_ve(1 + p_idx, ids, same1, act_dt)
            ck_pi = self._pass_ckpt_kind(p_idx, n_passes)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                mw = self._msar_for_layer(blk.layer_idx)
                msgs_i = all_msgs[li].unbind(0)
                if ck_pi == "split":
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, p_idx, ve_pi, mw, x0)
                elif ck_pi == "full":
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, p_idx, ve_pi, mw, x0, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, p_idx, ve_pi, mw, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr]
                hidden_states = new_h
            del ve_pi

        # Coda (`L[loop_end..]`, stage `1 + n_passes`)
        ve_coda = self._lookup_ve(1 + n_passes, ids, same1, act_dt)
        for blk in self.layers[loop_end:]:
            mw = self._msar_for_layer(blk.layer_idx)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_coda, mw, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr]
            hidden_states = new_h
        del ve_coda

        out_dt = _act_dtype(hidden_states)
        return IAR.block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dtype=out_dt
        )


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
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
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_cached = None
        self._head_t_cached = None
        self._bias_f32 = None
        self._post_tau_f32 = None
        self._head_cached_dtype = None

    def eval(self):
        self.model.eval()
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
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if self.device.type == "cuda" and (self.model._ws_dirty or (self.model.layers and self.model.layers[0]._eval_pack is None)):
            self.model.precast_eval_bf16_()
        ids_flat = ids.reshape(-1)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        if self._head_cached is None or self._head_cached_dtype != h.dtype or self.model._ws_dirty:
            w = self.model.lm_head.weight
            if self.model.use_dualsurface and self.model.surface_rows is not None:
                w = LEX.compose_vocab(w, self.model.surface_rows)
            self._head_cached = w.to(h.dtype).contiguous()
            self._head_t_cached = self._head_cached.t().contiguous()
            hb = self.model.head_bias
            self._bias_f32 = hb.float().contiguous() if hb is not None else None
            pt = self.model.post_id_inv_tau
            self._post_tau_f32 = pt.float().contiguous() if pt is not None else None
            self._head_cached_dtype = h.dtype
            self.model._ws_dirty = False
        N_tok = h.shape[0]
        V = self._head_cached.shape[0]
        if h.is_cuda and h.dtype in (torch.bfloat16, torch.float16):
            out = torch.empty((N_tok, V), device=h.device, dtype=torch.float32)
            step_t = 4096
            for a in range(0, N_tok, step_t):
                b = min(N_tok, a + step_t)
                torch.mm(h[a:b], self._head_t_cached, out_dtype=torch.float32, out=out[a:b])
                if self._bias_f32 is not None:
                    out[a:b].add_(self._bias_f32)
                if self._post_tau_f32 is not None:
                    out[a:b].mul_(self._post_tau_f32.index_select(0, ids_flat[a:b]).unsqueeze(-1))
            return out.view(B, T, V)
        out_cpu = F.linear(h.float(), self._head_cached.float(), self._bias_f32)
        if self._post_tau_f32 is not None:
            out_cpu = out_cpu * self._post_tau_f32.index_select(0, ids_flat).unsqueeze(-1)
        return out_cpu.view(B, T, V)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    if not bool(cfg["model"].get("use_dualsurface", False)):
        with torch.device("meta"):
            model = Inkling2Mini(cfg["model"])
        model.load_state_dict(sd, strict=True, assign=True)
    else:
        model = Inkling2Mini(cfg["model"]).to(dev)
        model.load_state_dict(sd, strict=True)
    model.eval()
    if dev.type == "cuda":
        model.precast_eval_bf16_()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
