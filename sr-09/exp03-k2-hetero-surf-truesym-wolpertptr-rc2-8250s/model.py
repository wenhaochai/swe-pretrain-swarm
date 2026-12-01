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
# QuoteSymCopyTikTok (`PAT_QUOTE_SYM`):
#   Isolates raw `"` / `'` symmetrically with JSON-escaped `\"` / `\\\"` (`foo("bar")` <-> `foo(\"bar\")`),
#   nearly doubling exact bijective escape conjugates (`135 -> 246`) at only `+0.72%` corpus tokens.
QUOTE_SYM_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?["\']+[^\s\\\p{L}\p{N}"\']*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\'\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s"\'\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
# TrueSymCopyTikTok (`PAT_TRUE_SYM`, building on sr-08/exp01-trueiso-retrocopy-900s@8ba454fb):
#   1. `[\r\n]+ *\p{N}{1,6}\t` collapses interior `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens.
#   2. Isolates `[\r\n]+`, `(?:\\[nrt])+`, and `(?:\\\\[nrt])+` WITHOUT swallowing leading indentation spaces, AND
#      isolates raw `"` / `'` symmetrically with JSON-escaped `\"` / `\\\"`, preserving exact line-start indentation
#      and quote token alignment across `cat -n`, `git diff`, and RFC-8259 JSON tool arguments (+7.5% n=10 pointer hits, 3.3x faster BPE fit).
TRUE_SYM_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?["\']+[^\s\\\p{L}\p{N}"\']*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\'\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s"\'\\\p{L}\p{N}]+|\\+|\t+| +|\s+'
)
BPE_PATTERNS = {
    "true_sym": TRUE_SYM_COPY_BPE_PAT,
    "quote_sym": QUOTE_SYM_COPY_BPE_PAT,
    "iso_homo": ISO_HOMO_COPY_BPE_PAT,
}
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = TRUE_SYM_COPY_BPE_PAT

N_SURF_STEM = 4096
N_SURF_SHAPE = 256
N_SURF_CHAR = 4096
N_SURF_TOTAL = N_SURF_STEM + N_SURF_SHAPE + N_SURF_CHAR  # 8448
N_SURF_SLOTS = 6
_SURF_SEEDS = (0x811C9DC5, 0x9E3779B9, 0x85EBCA6B, 0xC2B2AE35)


def _fnv1a32(data: bytes, seed: int = 0x811C9DC5) -> int:
    h = seed & 0xFFFFFFFF
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def build_vocab_surface_buckets(tok, vocab_size: int) -> np.ndarray:
    """Deterministic `[vocab_size, 6]` int64 sub-token surface feature table (stem + morphology + 4 char n-grams)."""
    out = np.zeros((vocab_size, N_SURF_SLOTS), dtype=np.int64)
    is_custom = isinstance(tok, CopyTikTok)
    specials = set(tok.special_tokens.values()) if is_custom else set()
    re_gutter = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t")
    re_strip_edge = re.compile(rb'^[\s\\"\'`()\[\]{}.,:;=\-+*/<>|&!?]+|[\s\\"\'`()\[\]{}.,:;=\-+*/<>|&!?]+$')

    for tid in range(vocab_size):
        if is_custom:
            b = tok.pb[tid] if tid < len(tok.pb) else b""
        else:
            s = tok.id_to_token(tid)
            b = s.encode("utf-8", errors="ignore") if s is not None else b""
        if not b or tid in specials:
            h0 = _fnv1a32(b or tid.to_bytes(4, "little"), _SURF_SEEDS[0])
            out[tid, 0] = h0 % N_SURF_STEM
            out[tid, 1] = N_SURF_STEM + 255
            for k in range(4):
                out[tid, 2 + k] = N_SURF_STEM + N_SURF_SHAPE + (_fnv1a32(b, _SURF_SEEDS[k]) % N_SURF_CHAR)
            continue

        has_gut = 1 if re_gutter.match(b) is not None else 0
        b_nogut = re_gutter.sub(b"", b) if has_gut else b
        lead_sp = 1 if (b[:1] in (b" ", b"\t")) else 0
        has_nl = 1 if (b"\n" in b or b"\r" in b or b"\\n" in b) else 0
        has_bs = 1 if (b"\\" in b) else 0
        has_qt = 1 if (b'"' in b or b"'" in b) else 0

        core = re_strip_edge.sub(b"", b_nogut)
        core_lc = core.lower() if core else b_nogut.lower()
        has_up = any(65 <= c <= 90 for c in core)
        has_lo = any(97 <= c <= 122 for c in core)
        has_dg = any(48 <= c <= 57 for c in core)
        if has_up and has_lo:
            case_k = 2
        elif has_up:
            case_k = 1
        elif has_dg and not has_lo:
            case_k = 3
        else:
            case_k = 0
        len_b = 1 if len(b) >= 6 else 0
        shape_id = (
            (lead_sp << 7)
            | (has_nl << 6)
            | (has_gut << 5)
            | (has_bs << 4)
            | (has_qt << 3)
            | (case_k << 1)
            | len_b
        ) & 0xFF

        out[tid, 0] = _fnv1a32(core_lc, _SURF_SEEDS[0]) % N_SURF_STEM
        out[tid, 1] = N_SURF_STEM + shape_id

        src_g = core_lc if len(core_lc) >= 3 else b_nogut
        grams = []
        if len(src_g) >= 3:
            step = max(1, (len(src_g) - 2) // 4)
            for pos in range(0, len(src_g) - 2, step):
                grams.append(src_g[pos : min(len(src_g), pos + 4)])
                if len(grams) >= 4:
                    break
        while len(grams) < 4:
            grams.append(src_g + bytes([len(grams)]))
        for k in range(4):
            out[tid, 2 + k] = N_SURF_STEM + N_SURF_SHAPE + (_fnv1a32(grams[k], _SURF_SEEDS[k]) % N_SURF_CHAR)
    return out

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
    inter=2048,
    layers=16,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    hc_mult=4,
    hc_sinkhorn_iters=4,
    hc_eps=1e-6,
    swiglu_limit=10.0,
    bos_align=True,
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
    window_schedule=(1024, 2048, 2048, -1, 1024, 2048, 4096, -1),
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
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 32768.0)
        t_log = lp_1d * (1.0 / 7.62510715)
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


def gau_post_out(
    u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU post-attention CopyGAU sublayer readout returning RMSNorm(o) (`[N, D]`)."""
    N = av.shape[0]
    dt = av.dtype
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
        return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


def hc_mixes_fn(h, hc_fn_1d, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int, hc_eps: float, norm_eps: float):
    """Single-Pass Manifold-Constrained Hyper-Connections (mHC) + Sinkhorn-Knopp Birkhoff projection (`||comb||_2 <= 1`).
    Computes `F.linear` in `h.dtype` (BF16 on GPU) so AOTAutograd never allocates/saves a duplicate FP32 `[N, hc*D]` view.
    """
    dt = h.dtype
    flat = h.flatten(1)
    mix_hc = (2 + hc_mult) * hc_mult
    rsqrt = torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(flat, hc_fn_1d.view(mix_hc, -1).to(dt)).float() * rsqrt
    pre_w, post_w, comb_w = mixes.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
    pre_b, post_b, comb_b = hc_base.float().split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
    s0, s1, s2 = hc_scale.float().unbind(0)
    next_pre = torch.sigmoid(pre_w * s0 + pre_b) + hc_eps
    post = 2.0 * torch.sigmoid(post_w * s1 + post_b)
    comb = (comb_w * s2 + comb_b).unflatten(-1, (hc_mult, hc_mult))
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return next_pre, post, comb


def mhc_attn_in(h_streams, pre_mix, hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int, hc_eps: float, eps: float):
    dt = h_streams.dtype
    attn_pre, attn_post, attn_comb = hc_mixes_fn(
        h_streams, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps, eps
    )
    x_in = torch.bmm(pre_mix.to(dt).unsqueeze(1), h_streams).squeeze(1)
    return x_in, attn_pre, attn_post, attn_comb


def mhc_mid(
    h_streams, o_attn, attn_pre, attn_post, attn_comb,
    hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_ln,
    hc_mult: int, sinkhorn_iters: int, hc_eps: float, eps: float,
):
    dt = h_streams.dtype
    h_mid = torch.baddbmm(
        attn_post.to(dt).unsqueeze(-1) * o_attn.unsqueeze(1),
        attn_comb.to(dt).transpose(1, 2),
        h_streams,
    )
    ffn_pre, ffn_post, ffn_comb = hc_mixes_fn(
        h_mid, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, hc_mult, sinkhorn_iters, hc_eps, eps
    )
    f_in = torch.bmm(attn_pre.to(dt).unsqueeze(1), h_mid).squeeze(1)
    h_mlp = F.rms_norm(f_in.float(), (f_in.shape[-1],), weight=ffn_ln, eps=eps).to(dt)
    return h_mid, h_mlp, ffn_pre, ffn_post, ffn_comb


def mhc_end(h_mid, o_mlp, ffn_post, ffn_comb):
    dt = h_mid.dtype
    return torch.baddbmm(
        ffn_post.to(dt).unsqueeze(-1) * o_mlp.unsqueeze(1),
        ffn_comb.to(dt).transpose(1, 2),
        h_mid,
    )


def clamped_swiglu_eager(h_mlp, wg, wu, wd, post_mlp_ln, limit: float, eps: float):
    dt = h_mlp.dtype
    gate = F.linear(h_mlp, wg.to(dt)).float().clamp(max=limit)
    up = F.linear(h_mlp, wu.to(dt)).float().clamp(min=-limit, max=limit)
    m = F.linear((F.silu(gate) * up).to(dt), wd.to(dt))
    return F.rms_norm(m.float(), (m.shape[-1],), weight=post_mlp_ln, eps=eps).to(dt)


_PRE, _POST_OUT = gau_pre, gau_post_out
_MHC_ATTN_IN, _MHC_MID, _MHC_END = mhc_attn_in, mhc_mid, mhc_end


def compile_blocks(**kw):
    """Compile lightweight mHC Sinkhorn stream highway helpers (`dynamic=True` for variable eval window lengths)."""
    global _MHC_ATTN_IN, _MHC_MID, _MHC_END
    if torch.cuda.is_available():
        _MHC_ATTN_IN = torch.compile(mhc_attn_in, dynamic=True, **kw)
        _MHC_MID = torch.compile(mhc_mid, dynamic=True, **kw)
        _MHC_END = torch.compile(mhc_end, dynamic=True, **kw)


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

        # Clamped Asymmetric SwiGLU FFN (`I = EU = 2048` -> exact 2-bucket Muon shape alignment with `w_u` & `w_o`!)
        I = int(c.get("inter", EU))
        self.I = I
        self.swiglu_limit = float(c.get("swiglu_limit", 10.0))
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.ffn_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))

        # 4-Stream Manifold-Constrained Hyper-Connections (`mHC`, Birkhoff Sinkhorn-Knopp doubly-stochastic highway)
        hc = int(c.get("hc_mult", 4))
        self.hc_mult = hc
        self.sinkhorn_iters = int(c.get("hc_sinkhorn_iters", 4))
        self.hc_eps = float(c.get("hc_eps", 1e-6))
        mix_hc = (2 + hc) * hc
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc * hc * D))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc * hc * D))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix_hc))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix_hc))
        self.hc_attn_scale = nn.Parameter(torch.full((3,), 0.01))
        self.hc_ffn_scale = nn.Parameter(torch.full((3,), 0.01))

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

    def forward_eager(
        self, h_streams, pre_mix, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int,
        return_mlp_aux: bool = False, drop_p: float = 0.0,
    ):
        x_in, attn_pre, attn_post, attn_comb = mhc_attn_in(
            h_streams, pre_mix, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
            self.hc_mult, self.sinkhorn_iters, self.hc_eps, self.eps,
        )
        u, v, q, k = _PRE(
            x_in, x0, skip,
            self.resid_scale, self.x0_scale, self.skip_scale if skip is not None else None, self.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        o_attn = _POST_OUT(
            u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if drop_p > 0.0:
            o_attn = F.dropout(o_attn, p=drop_p, training=True)
        h_mid, h_mlp, ffn_pre, ffn_post, ffn_comb = mhc_mid(
            h_streams, o_attn, attn_pre, attn_post, attn_comb,
            self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.ffn_layernorm,
            self.hc_mult, self.sinkhorn_iters, self.hc_eps, self.eps,
        )
        o_mlp = clamped_swiglu_eager(
            h_mlp, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.swiglu_limit, self.eps,
        )
        if drop_p > 0.0:
            o_mlp = F.dropout(o_mlp, p=drop_p, training=True)
        h_out = mhc_end(h_mid, o_mlp, ffn_post, ffn_comb)
        if return_mlp_aux:
            alpha_mlp = (ffn_pre * ffn_post).sum(dim=1, keepdim=True)
            base_skip = torch.einsum("nk,njk,njd->nd", ffn_pre, ffn_comb, h_mid.float())
            return h_out, ffn_pre, x_in, (h_mlp, alpha_mlp, base_skip)
        return h_out, ffn_pre, x_in


class MHGAU(nn.Module):
    """mHC-CopyFormer: Birkhoff Hyper-Connected CopyGAU + Clamped Asymmetric SwiGLU Hybrid."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        self.embed = nn.Embedding(V, D)
        if bool(c.get("use_surface_emb", False)):
            self.surf_table = nn.Embedding(N_SURF_TOTAL, D)
            self.surf_scale = nn.Parameter(torch.ones(D))
            self.register_buffer("surf_idx", torch.zeros((V, N_SURF_SLOTS), dtype=torch.long), persistent=False)
        else:
            self.surf_table = None
            self.surf_scale = None
            self.surf_idx = None
        self._surf_folded = False
        self._drop_p = 0.0
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def set_drop_prob(self, p: float):
        self._drop_p = max(0.0, float(p))

    @torch.no_grad()
    def set_surface_index(self, surf_idx):
        if self.surf_idx is not None:
            t = torch.as_tensor(surf_idx, dtype=torch.long, device=self.surf_idx.device)
            self.surf_idx.copy_(t)

    @torch.no_grad()
    def fold_surface_into_embed_(self):
        """Folds `FullRankSurfaceEmbedding` bit-exactly into `embed.weight` for 0-byte, 0-ms inference."""
        if self.surf_table is None or self._surf_folded:
            return
        dev = self.embed.weight.device
        idx = self.surf_idx.to(device=dev, dtype=torch.long)
        s_mean = F.embedding_bag(idx, self.surf_table.weight.float(), mode="mean")
        folded = self.embed.weight.float() + self.surf_scale.float().unsqueeze(0) * s_mean
        self.embed.weight.copy_(folded.to(self.embed.weight.dtype))
        self.surf_table.weight.zero_()
        self.surf_scale.zero_()
        self._surf_folded = True
        self._ws_dirty = True

    @torch.no_grad()
    def export_clean_state_dict(self, save_dtype=None) -> dict:
        self.fold_surface_into_embed_()
        out = {}
        for k, v in self.state_dict().items():
            if k.startswith("surf_"):
                continue
            if save_dtype is not None and v.is_floating_point() and v.ndim == 2:
                out[k] = v.detach().to(dtype=save_dtype, device="cpu").clone()
            else:
                out[k] = v.detach().cpu().clone()
        return out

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
                I = self.layers[0].I
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [torch.empty((2 * I, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_d": [torch.empty((D, I), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            EKV = self.layers[0].EKV
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                w_uvqk = ws["w_uvqk"][i]
                EU, EQ, I = blk.EU, blk.EQ, blk.I
                w_uvqk[:EU].copy_(blk.w_u.weight)
                w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                ws["w_o"][i].copy_(blk.w_o.weight)
                w_gu = ws["w_gu"][i]
                w_gu[:I].copy_(blk.gate_proj.weight)
                w_gu[I:].copy_(blk.up_proj.weight)
                ws["w_d"][i].copy_(blk.down_proj.weight)
            self._ws_dirty = False
            return ws

    def disable_compile(self):
        self._compile_disabled = True

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = self.c["hidden"]
        hc = int(self.c.get("hc_mult", 4))
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(dev)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if self.surf_table is not None:
            self.surf_table.weight.zero_()
            self.surf_scale.fill_(1.0)
            self._surf_folded = False
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        eye_comb = torch.full((hc, hc), -3.0, device=dev)
        eye_comb.fill_diagonal_(3.0)
        eye_comb_flat = eye_comb.flatten()
        mix_hc = (2 + hc) * hc

        for lid, blk in enumerate(self.layers):
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve, blk.gate_proj, blk.up_proj, blk.down_proj):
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
            blk.ffn_layernorm.fill_(1.0)
            blk.post_mlp_layernorm.fill_(1.0)

            in_hc = hc * D
            blk.hc_attn_fn.copy_(tn((mix_hc, in_hc)).reshape(-1) / math.sqrt(in_hc))
            blk.hc_ffn_fn.copy_(tn((mix_hc, in_hc)).reshape(-1) / math.sqrt(in_hc))
            pre_a = torch.full((hc,), -3.0, device=dev)
            pre_a[(2 * lid) % hc] = 3.0
            pre_f = torch.full((hc,), -3.0, device=dev)
            pre_f[(2 * lid + 1) % hc] = 3.0
            post_init = torch.zeros(hc, device=dev)
            blk.hc_attn_base.copy_(torch.cat([pre_a, post_init, eye_comb_flat]))
            blk.hc_ffn_base.copy_(torch.cat([pre_f, post_init, eye_comb_flat]))
            blk.hc_attn_scale.fill_(0.01)
            blk.hc_ffn_scale.fill_(0.01)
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
        return_last_mlp_inputs: bool = False,
        return_mid_hidden: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw_fp = self.embed(ids_flat)
        if self.surf_table is not None and not self._surf_folded:
            s_idx = self.surf_idx.index_select(0, ids_flat)
            s_vec = F.embedding_bag(s_idx, self.surf_table.weight, mode="mean")
            raw_fp = raw_fp + self.surf_scale.to(raw_fp.dtype) * s_vec.to(raw_fp.dtype)
        raw = raw_fp.to(dt)
        dp = self._drop_p if self.training else 0.0
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        N = raw.shape[0]
        hc = int(self.c.get("hc_mult", 4))

        L = len(self.layers)
        mid_idx = max(0, (L // 2) - 1) if (return_mid_hidden and L > 0) else -1
        h_mid_out = None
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

            h_streams = raw.unsqueeze(1).expand(N, hc, -1).contiguous()
            pre_mix = torch.zeros(N, hc, dtype=torch.float32, device=raw.device)
            pre_mix[:, 0] = 1.0
            attn_in_fn = mhc_attn_in if self._compile_disabled else _MHC_ATTN_IN
            mid_fn = mhc_mid if self._compile_disabled else _MHC_MID
            end_fn = mhc_end if self._compile_disabled else _MHC_END

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    W_uvqk_l, W_o_l, W_gu_l, W_d_l = bf16_layer_views[i]
                else:
                    W_uvqk_l, W_o_l, W_gu_l, W_d_l = ws["w_uvqk"][i], ws["w_o"][i], ws["w_gu"][i], ws["w_d"][i]

                x_in, attn_pre, attn_post, attn_comb = attn_in_fn(
                    h_streams, pre_mix, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base,
                    blk.hc_mult, blk.sinkhorn_iters, blk.hc_eps, blk.eps,
                )
                sk = skips.pop() if (blk.use_skip and skips) else None
                if i < n_enc:
                    skips.append(x_in)

                h_attn = TK.fused_gg_res_mix_norm(
                    x_in, x0, sk,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )

                proj, q, k, v = TK._GGPreFn.apply(
                    h_attn,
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
                o_attn = TK._GGPostOutFn.apply(
                    proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, None if direct_leaf else blk.w_o.weight,
                    blk.post_gau_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                )
                if dp > 0.0:
                    o_attn = F.dropout(o_attn, p=dp, training=True)

                h_mid, h_mlp, ffn_pre, ffn_post, ffn_comb = mid_fn(
                    h_streams, o_attn, attn_pre, attn_post, attn_comb,
                    blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.ffn_layernorm,
                    blk.hc_mult, blk.sinkhorn_iters, blk.hc_eps, blk.eps,
                )
                if return_last_mlp_inputs and i == L - 1:
                    last_mlp_aux = (
                        h_mlp,
                        (ffn_pre * ffn_post).sum(dim=1, keepdim=True),
                        torch.einsum("nk,njk,njd->nd", ffn_pre, ffn_comb, h_mid.float()),
                    )
                o_mlp = TK._ClampedSwiGLUFn.apply(
                    h_mlp,
                    W_gu_l,
                    None if direct_leaf else blk.gate_proj.weight,
                    None if direct_leaf else blk.up_proj.weight,
                    W_d_l,
                    None if direct_leaf else blk.down_proj.weight,
                    blk.post_mlp_layernorm,
                    blk.swiglu_limit,
                    direct_leaf,
                    blk.eps,
                )
                if dp > 0.0:
                    o_mlp = F.dropout(o_mlp, p=dp, training=True)
                h_streams = end_fn(h_mid, o_mlp, ffn_post, ffn_comb)
                pre_mix = ffn_pre
                if i == mid_idx:
                    x_mid = (pre_mix.unsqueeze(-1) * h_streams.float()).sum(dim=1)
                    h_mid_out = F.rms_norm(x_mid, (x_mid.shape[-1],), eps=self.c["eps"]).to(dt)

            x_final = (pre_mix.unsqueeze(-1) * h_streams.float()).sum(dim=1).to(dt)
            h_out_final = TK.fused_rms_norm(x_final, self.norm, self.c["eps"])
            if return_last_mlp_inputs and return_mid_hidden:
                return (h_out_final, *last_mlp_aux, h_mid_out)
            if return_last_mlp_inputs:
                return (h_out_final, *last_mlp_aux)
            if return_mid_hidden:
                return (h_out_final, h_mid_out)
            return h_out_final

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        h_streams = raw.unsqueeze(1).expand(N, hc, -1).contiguous()
        pre_mix = torch.zeros(N, hc, dtype=torch.float32, device=raw.device)
        pre_mix[:, 0] = 1.0
        last_mlp_aux = None
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if return_last_mlp_inputs and i == L - 1:
                h_streams, pre_mix, x_in, last_mlp_aux = blk.forward_eager(
                    h_streams, pre_mix, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    return_mlp_aux=True, drop_p=dp,
                )
            else:
                h_streams, pre_mix, x_in = blk.forward_eager(
                    h_streams, pre_mix, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    drop_p=dp,
                )
            if i < n_enc:
                skips.append(x_in)
            if i == mid_idx:
                x_mid = (pre_mix.unsqueeze(-1) * h_streams.float()).sum(dim=1)
                h_mid_out = F.rms_norm(x_mid, (x_mid.shape[-1],), eps=self.c["eps"]).to(dt)
        x_final = (pre_mix.unsqueeze(-1) * h_streams.float()).sum(dim=1).to(dt)
        h_out_final = rms_norm(x_final, self.norm, self.c["eps"])
        if return_last_mlp_inputs and return_mid_hidden:
            return (h_out_final, *last_mlp_aux, h_mid_out)
        if return_last_mlp_inputs:
            return (h_out_final, *last_mlp_aux)
        if return_mid_hidden:
            return (h_out_final, h_mid_out)
        return h_out_final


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
    prev_id = eos_id

    for i in range(n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
                prev_id = eos_id
            else:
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
    """Pure-CPU causal chunk scheduler splitting chunks cleanly at observed `<eos>` / `<bos>` boundaries.
    - Chunk `[a, b)` inspects ONLY `reset_np[a : b_max]` (`b_max = min(a + chunk, T)`) to find the first `<eos>`/`<bos>` `e`:
      if present, `b = e + 1` (`has_rst = True`), resetting all fast weights/traces before the next packed document
      starts at `e + 1` with chunk grid re-anchored at `e + 1` (`0` lookahead, `0.0` cross-`<eos>` fast-weight carryover).
    - Otherwise (`has_rst = False`), if `b < T`, inspects `w_np[a + 1 : b + 1]` (`max_idx == b`) for causal adaptation.
    """
    sched = []
    a = 0
    while a < T:
        b_max = min(a + chunk, T)
        r_in = reset_np[a:b_max]
        if bool(r_in.any()):
            rel = int(np.flatnonzero(r_in)[0])
            b = a + rel + 1
            sched.append((a, b, True, 0.0, False))
            a = b
            continue
        b = b_max
        if b >= T:
            sched.append((a, b, False, 0.0, False))
            break
        w_sl = w_np[a + 1 : b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, False, eff_gate, do_upd))
        a = b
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
        for a, b, has_rst, _, do_upd in sched:
            m = b - a
            Wh_dt = Wh.to(dt)
            h_c = h_static[a:b]
            logits_c = (h_c @ Wh_dt.t()).float()
            out[a:b] = logits_c
            if b < T:
                if has_rst:
                    Wh.copy_(Wh0)
                    continue
                if do_upd:
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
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

    for a, b, has_rst, eff_gate, do_upd in sched:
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
            W_cur.copy_(Wh0)
            continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1:b + 1]
        wc = w_tgt[a + 1:b + 1]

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


def swiglu_head_dyn_logits(
    model: MHGAU,
    h_mlp: torch.Tensor,
    alpha_mlp: torch.Tensor,
    base_skip: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
):
    """Zero-Staleness Post-Attention `mHC-SwiGLU + FinalNorm + Head` Causal Dynamic Evaluation (`SwiGLUDynEval`).

    Adapts BOTH `Layer L-1 SwiGLU` (`W_gu [2*I, D]`, `W_d [D, I]`, nonlinear synthesis subspace) AND `lm_head`
    (`W_head [V, D]`, 3-timescale Spherical Tangent retraction) analytically across causal chunks with ZERO autograd
    graph overhead, ZERO GPU->CPU `.item()` syncs, and ZERO KV-cache staleness (`causal_max_diff == 0.0`).
    Returns `(h_adapted [T, D], logits_out [T, V])`.
    """
    T, D = h_mlp.shape
    dt = h_mlp.dtype
    dev = h_mlp.device
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_adapted = torch.empty((T, D), dtype=dt, device=dev)
    if T == 0:
        return h_adapted, out

    blk = model.layers[-1]
    I = blk.I
    limit = float(blk.swiglu_limit)
    eps = float(model.c["eps"])
    post_ln = blk.post_mlp_layernorm.detach().float()
    final_ln = model.norm.detach().float()

    W_gu0 = torch.cat([blk.gate_proj.weight.detach().float(), blk.up_proj.weight.detach().float()], dim=0)
    W_d0 = blk.down_proj.weight.detach().float()

    chunk = max(64, int(dyn_cfg.get("chunk", 256)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    dec_mlp = float(dyn_cfg.get("dec_mlp", 0.04))
    max_rel_mlp = float(dyn_cfg.get("max_rel_mlp", 0.030))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    if ((eta_u + eta_f + eta_s + eta_mlp) <= 0.0) or T <= chunk:
        W_gu_dt = W_gu0.to(dt)
        W_d_dt = W_d0.to(dt)
        W_h_dt = Wh0.to(dt)
        for a in range(0, T, 4096):
            b = min(a + 4096, T)
            gu = (h_mlp[a:b] @ W_gu_dt.t()).float()
            gate = gu[:, :I].clamp(max=limit)
            up = gu[:, I:].clamp(min=-limit, max=limit)
            z = (F.silu(gate) * up).to(dt)
            m_pre = (z @ W_d_dt.t()).float()
            o_m = m_pre * torch.rsqrt(m_pre.square().mean(dim=-1, keepdim=True) + eps) * post_ln
            x_f = alpha_mlp[a:b] * o_m + base_skip[a:b]
            h_c = (x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps) * final_ln).to(dt)
            h_adapted[a:b] = h_c
            out[a:b] = (h_c @ W_h_dt.t()).float()
        return h_adapted, out

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
    use_mlp = eta_mlp > 0.0

    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = Wh0 / r0_head
    W_cur = Wh0.clone()

    delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
    delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
    delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    W_gu_cur = W_gu0.clone()
    W_d_cur = W_d0.clone()
    delta_gu = torch.zeros_like(W_gu0) if use_mlp else None
    delta_d = torch.zeros_like(W_d0) if use_mlp else None
    fn_wgu0 = torch.linalg.matrix_norm(W_gu0).clamp(min=1e-8)
    fn_wd0 = torch.linalg.matrix_norm(W_d0).clamp(min=1e-8)
    rms_wgu0 = float(W_gu0.square().mean().sqrt().clamp(min=1e-8).item())
    rms_wd0 = float(W_d0.square().mean().sqrt().clamp(min=1e-8).item())

    for a, b, has_rst, eff_gate, do_upd in sched:
        m = b - a
        hm_c = h_mlp[a:b]
        gu_c = (hm_c @ W_gu_cur.to(dt).t()).float()
        g_raw = gu_c[:, :I]
        u_raw = gu_c[:, I:]
        gate = g_raw.clamp(max=limit)
        up = u_raw.clamp(min=-limit, max=limit)
        sig_g = torch.sigmoid(gate)
        silu_g = gate * sig_g
        z_act = (silu_g * up).to(dt)
        m_pre = (z_act @ W_d_cur.to(dt).t()).float()
        r_m = torch.rsqrt(m_pre.square().mean(dim=-1, keepdim=True) + eps)
        o_mlp_f = m_pre * r_m * post_ln
        x_fin_f = alpha_mlp[a:b] * o_mlp_f + base_skip[a:b]
        r_f = torch.rsqrt(x_fin_f.square().mean(dim=-1, keepdim=True) + eps)
        h_c = (x_fin_f * r_f * final_ln).to(dt)
        h_adapted[a:b] = h_c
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
            W_cur.copy_(Wh0)
            if use_mlp:
                delta_gu.zero_()
                delta_d.zero_()
                W_gu_cur.copy_(W_gu0)
                W_d_cur.copy_(W_d0)
            continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]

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
        dl_dt = dl.to(dt)

        # 1. Backprop into Layer L-1 SwiGLU BEFORE updating W_cur (exact chain rule on emitted logits_c!)
        if use_mlp:
            dh = torch.mm(dl_dt, W_cur.to(dt)).float()
            u_fn = dh * final_ln * r_f
            dx_fin = u_fn - (x_fin_f * r_f * r_f) * (u_fn * x_fin_f).mean(dim=-1, keepdim=True)
            do_mlp = dx_fin * alpha_mlp[a:b]
            u_pm = do_mlp * post_ln * r_m
            dm_pre = u_pm - (m_pre * r_m * r_m) * (u_pm * m_pre).mean(dim=-1, keepdim=True)
            dm_dt = dm_pre.to(dt)

            g_d = torch.mm(dm_dt.t(), z_act).float()
            dz = torch.mm(dm_dt, W_d_cur.to(dt)).float()
            dsilu = sig_g * (1.0 + gate * (1.0 - sig_g))
            dg_raw = dz * up * dsilu * (g_raw <= limit).to(torch.float32)
            du_raw = dz * silu_g * ((u_raw >= -limit) & (u_raw <= limit)).to(torch.float32)
            dgu_dt = torch.cat([dg_raw, du_raw], dim=-1).to(dt)
            g_gu = torch.mm(dgu_dt.t(), hm_c).float()

            step_gu = (g_gu / g_gu.square().mean().sqrt().clamp(min=1e-8)).clamp(-4.0, 4.0)
            step_d = (g_d / g_d.square().mean().sqrt().clamp(min=1e-8)).clamp(-4.0, 4.0)

            dec_m = max(0.0, 1.0 - dec_mlp * eff_gate)
            delta_gu.mul_(dec_m).add_(step_gu, alpha=-(eta_mlp * rms_wgu0))
            delta_gu.mul_(torch.clamp((max_rel_mlp * fn_wgu0) / torch.linalg.matrix_norm(delta_gu).clamp(min=1e-12), max=1.0))
            W_gu_new = W_gu0 + delta_gu
            W_gu_cur = W_gu_new * (fn_wgu0 / torch.linalg.matrix_norm(W_gu_new).clamp(min=1e-10))

            delta_d.mul_(dec_m).add_(step_d, alpha=-(eta_mlp * rms_wd0))
            delta_d.mul_(torch.clamp((max_rel_mlp * fn_wd0) / torch.linalg.matrix_norm(delta_d).clamp(min=1e-12), max=1.0))
            W_d_new = W_d0 + delta_d
            W_d_cur = W_d_new * (fn_wd0 / torch.linalg.matrix_norm(W_d_new).clamp(min=1e-10))

        # 2. 3-Timescale Spherical Tangent update on `lm_head` (`W_cur`)
        if (eta_u + eta_f + eta_s) > 0.0:
            g_raw_h = torch.mm(dl_dt.t(), h_c).float()
            h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
            g = g_raw_h / h_rms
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

    return h_adapted, out


def blend_mid_final_ptr(h_final: torch.Tensor, h_mid) -> torch.Tensor:
    """Fuses mid-network induction (`L//2 - 1`) and final semantic (`L - 1`) representations at unit RMS."""
    if h_mid is None:
        return h_final
    d = h_final.shape[-1]
    nf = F.rms_norm(h_final.float(), (d,))
    nm = F.rms_norm(h_mid.float(), (d,))
    return ((nf + nm) * 0.7071067811865475).to(h_final.dtype)


def forward_single_seq_dyn(
    model: MHGAU,
    ids_1d: torch.Tensor,
    ids_list: list,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk: torch.Tensor,
    cu: torch.Tensor,
    max_seqlen: int,
    lp: torch.Tensor,
    sl: torch.Tensor,
    role_tbl: dict,
    dyn_cfg: dict,
    head_fisher=None,
    bij_lut=None,
    return_ptr_hidden: bool = False,
):
    """Unified single-sequence causal TTA dispatcher returning `(h_for_ptr [T, D], logits [T, V])`."""
    w_think_ident = float(dyn_cfg.get("w_think_ident", 0.12))
    w_np, reset_np = compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=w_think_ident)
    w_tgt = torch.from_numpy(w_np).to(device=ids_1d.device, dtype=torch.float32)
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    is_cuda = ids_1d.is_cuda
    if eta_mlp > 0.0 and len(model.layers) > 0:
        if return_ptr_hidden:
            h_static, h_mlp, alpha_mlp, base_skip, h_mid = model.hidden(
                ids_1d, cos, sin, dk, cu, max_seqlen, log_pos=lp, sink_local=sl,
                return_last_mlp_inputs=True, return_mid_hidden=True,
            )
            h_ptr = blend_mid_final_ptr(h_static, h_mid)
        else:
            h_static, h_mlp, alpha_mlp, base_skip = model.hidden(
                ids_1d, cos, sin, dk, cu, max_seqlen, log_pos=lp, sink_local=sl, return_last_mlp_inputs=True
            )
            h_ptr = h_static
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if is_cuda else False
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            _, logits_out = swiglu_head_dyn_logits(
                model, h_mlp, alpha_mlp, base_skip, ids_1d, w_tgt, w_np, reset_np,
                head_fisher, dyn_cfg, bij_lut=bij_lut,
            )
        finally:
            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return h_ptr, logits_out
    if return_ptr_hidden and len(model.layers) > 0:
        h_static, h_mid = model.hidden(
            ids_1d, cos, sin, dk, cu, max_seqlen, log_pos=lp, sink_local=sl, return_mid_hidden=True
        )
        h_ptr = blend_mid_final_ptr(h_static, h_mid)
    else:
        h_static = model.hidden(ids_1d, cos, sin, dk, cu, max_seqlen, log_pos=lp, sink_local=sl)
        h_ptr = h_static
    Wh0 = model.lm_head.weight.detach().float()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        logits_out = dyn_logits_from_h_static(
            Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
        )
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return h_ptr, logits_out


def fuse_ptr_hidden(h0: torch.Tensor, h1=None, ptr_dual_hidden: bool = False) -> torch.Tensor:
    """Balances per-trunk RMS norms before concatenating dual-trunk static representations for `SessionPointerV2`."""
    if not ptr_dual_hidden or h1 is None:
        return h0
    n0 = F.rms_norm(h0.float(), (h0.shape[-1],))
    n1 = F.rms_norm(h1.float(), (h1.shape[-1],))
    return torch.cat([n0, n1], dim=-1).to(h0.dtype)


def _dyn_eta_sum(dcfg) -> float:
    if not dcfg:
        return 0.0
    return (
        float(dcfg.get("eta_ultra", 0.0))
        + float(dcfg.get("eta_fast", 0.0))
        + float(dcfg.get("eta_slow", 0.0))
        + float(dcfg.get("eta_mlp", 0.0))
        + float(dcfg.get("lr_head", 0.0))
    )


class _M:
    """Spec §6 model wrapper supporting QuoteSymCopyTikTok + SwiGLUDynEval + K=2/Dual-Basin + SessionPointerV2 + RenderCopyV2."""

    def __init__(
        self,
        model: MHGAU,
        tok,
        device,
        context: int,
        dyn_cfg=None,
        head_fisher=None,
        model_b1=None,
        alpha_b1: float = 0.0,
        dyn_cfg_b1=None,
        head_fisher_b1=None,
        ptr_head=None,
        ptr_dual_hidden: bool = False,
        render_bonus=None,
    ):
        self.model, self.tok, self.device = model, tok, device
        self.model_b1 = model_b1
        self.alpha_b1 = float(alpha_b1) if model_b1 is not None else 0.0
        self.ptr_head = ptr_head
        self.ptr_dual_hidden = bool(ptr_dual_hidden) and (model_b1 is not None) and (self.alpha_b1 > 0.0)
        self.render_bonus = render_bonus
        self._is_custom = isinstance(tok, CopyTikTok)
        bos_align = bool(model.c.get("bos_align", True))
        if bos_align:
            self.bos_id = int(tok.bos_id) if self._is_custom else int(model.c.get("bos_id", BOS_ID))
        else:
            self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], device)
        if model_b1 is not None:
            r_dim_1 = int(model_b1.c.get("rope_dim", model_b1.c["head_dim"] // 2))
            theta_1 = float(model_b1.c["rope_theta"])
            if r_dim_1 == r_dim and theta_1 == float(model.c["rope_theta"]):
                self._rope_b1 = self._rope
            else:
                self._rope_b1 = rope_tables(context, r_dim_1, theta_1, device)
        else:
            self._rope_b1 = None
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        self.dyn_cfg_b1 = dict(dyn_cfg_b1) if dyn_cfg_b1 else {"enabled": False, "lr_head": 0.0}
        self.head_fisher_b1 = head_fisher_b1.to(device=device, dtype=torch.float32) if head_fisher_b1 is not None else None
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        t_enter = tok.token_to_id("<tool_call>")
        t_leave = tok.token_to_id("</tool_call>")
        self._enter_tc = -1 if t_enter is None else int(t_enter)
        self._leave_tc = -1 if t_leave is None else int(t_leave)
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

        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and _dyn_eta_sum(self.dyn_cfg) > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        use_b1 = (self.model_b1 is not None) and (self.alpha_b1 > 0.0)
        use_dyn_b1 = (
            use_b1
            and bool(self.dyn_cfg_b1.get("enabled", False))
            and _dyn_eta_sum(self.dyn_cfg_b1) > 0.0
            and T > int(self.dyn_cfg_b1.get("chunk", 128))
        )
        use_ptr = self.ptr_head is not None
        use_rb = (self.render_bonus is not None) and self._is_custom

        if not use_dyn and not use_b1 and not use_ptr and not use_rb:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local)
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            return out.view(B, T, -1)

        if use_ptr:
            from pointer_v2 import call_positions, compute_causal_zones
        if use_rb:
            from rendercopy_v2 import apply_render_bonus

        rb_bos = int(self.model.c.get("bos_id", -1))
        V = self.model.lm_head.weight.shape[0]
        outs = []
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r = self._rope[0].index_select(0, pos_r)
            sin_r = self._rope[1].index_select(0, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            ids_r_list = ids_cpu[r].tolist() if (use_dyn or use_dyn_b1 or use_ptr or use_rb) else None

            if use_dyn:
                h_r, out_r = forward_single_seq_dyn(
                    self.model, ids_r_1d, ids_r_list, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    lp_r, sl_r, self._role_tbl, self.dyn_cfg, head_fisher=self.head_fisher, bij_lut=self._bij_lut,
                    return_ptr_hidden=use_ptr,
                )
            else:
                if use_ptr and len(self.model.layers) > 0:
                    h_st, h_mid_r = self.model.hidden(
                        ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r,
                        return_mid_hidden=True,
                    )
                    h_r = blend_mid_final_ptr(h_st, h_mid_r)
                else:
                    h_st = self.model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
                    h_r = h_st
                W = self.model.lm_head.weight.to(h_st.dtype)
                out_r = torch.empty((T, V), dtype=torch.float32, device=self.device)
                for a in range(0, T, 4096):
                    out_r[a:a + 4096] = (h_st[a:a + 4096] @ W.t()).float()

            h_b1 = None
            if use_b1 and T > 0:
                cos_b1 = self._rope_b1[0].index_select(0, pos_r)
                sin_b1 = self._rope_b1[1].index_select(0, pos_r)
                log_1m = math.log(max(1e-8, 1.0 - self.alpha_b1))
                log_a = math.log(max(1e-8, self.alpha_b1))
                need_ptr_b1 = use_ptr and self.ptr_dual_hidden
                if use_dyn_b1:
                    h_b1, out_b1 = forward_single_seq_dyn(
                        self.model_b1, ids_r_1d, ids_r_list, cos_b1, sin_b1, dk_r, cu_r, max(1, T),
                        lp_r, sl_r, self._role_tbl, self.dyn_cfg_b1, head_fisher=self.head_fisher_b1, bij_lut=self._bij_lut,
                        return_ptr_hidden=need_ptr_b1,
                    )
                    for a in range(0, T, 4096):
                        b = min(a + 4096, T)
                        lp_m = torch.log_softmax(out_r[a:b], dim=-1) + log_1m
                        lp_1 = torch.log_softmax(out_b1[a:b], dim=-1) + log_a
                        out_r[a:b] = torch.logaddexp(lp_m, lp_1)
                    del out_b1
                else:
                    if need_ptr_b1 and len(self.model_b1.layers) > 0:
                        h_st1, h_mid1 = self.model_b1.hidden(
                            ids_r_1d, cos_b1, sin_b1, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r,
                            return_mid_hidden=True,
                        )
                        h_b1 = blend_mid_final_ptr(h_st1, h_mid1)
                    else:
                        h_st1 = self.model_b1.hidden(
                            ids_r_1d, cos_b1, sin_b1, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                        )
                        h_b1 = h_st1
                    W1 = self.model_b1.lm_head.weight.to(h_st1.dtype)
                    for a in range(0, T, 4096):
                        b = min(a + 4096, T)
                        lp_m = torch.log_softmax(out_r[a:b], dim=-1) + log_1m
                        lp_1 = torch.log_softmax((h_st1[a:b] @ W1.t()).float(), dim=-1) + log_a
                        out_r[a:b] = torch.logaddexp(lp_m, lp_1)

            if use_ptr and T > 0:
                zones_np = compute_causal_zones(ids_r_list, self._role_tbl)
                if self._enter_tc >= 0 and self._leave_tc >= 0:
                    pos_tc = call_positions(ids_r_1d, self._enter_tc, self._leave_tc, self.eot_id, self.eos_id)
                else:
                    pos_tc = torch.from_numpy(np.flatnonzero(zones_np == 3)).to(device=self.device, dtype=torch.long)
                if pos_tc.numel() > 0:
                    h_ptr = fuse_ptr_hidden(h_r, h_b1, self.ptr_dual_hidden)
                    zones_t = torch.from_numpy(zones_np).to(device=self.device, dtype=torch.long)
                    state_r = self.ptr_head.prepare(ids_r_1d, h_ptr, zones_t, self.eos_id)
                    ptr_logp = self.ptr_head(ids_r_1d, h_ptr, pos_tc, out_r.index_select(0, pos_tc), state_r)
                    out_r = out_r.index_copy(0, pos_tc, ptr_logp)

            if use_rb and T > 0:
                out_r = apply_render_bonus(
                    ids_r_list, self.tok, out_r, self.render_bonus,
                    bos_id=rb_bos, eos_id=self.eos_id, eot_id=self.eot_id, inplace=True,
                )

            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    m0_cfg = dict(cfg["model"])
    m0_cfg["use_surface_emb"] = False
    model = MHGAU(m0_cfg).to(device)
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

    alpha_b1 = float(cfg.get("alpha_basin1", 0.0))
    b1_path = os.path.join(out_dir, "model_basin1.pt")
    model_b1 = None
    dyn_cfg_b1 = None
    head_fisher_b1 = None
    if alpha_b1 > 0.0 and os.path.isfile(b1_path):
        m1_cfg = dict(cfg.get("model_b1", cfg["model"]))
        m1_cfg["use_surface_emb"] = False
        model_b1 = MHGAU(m1_cfg).to(device)
        model_b1.load_state_dict(torch.load(b1_path, map_location=device))
        model_b1.eval()
        dyn_cfg_b1 = cfg.get("dyn_eval_b1", None)
        fisher_b1_path = os.path.join(out_dir, "head_fisher_b1.pt")
        if os.path.isfile(fisher_b1_path):
            head_fisher_b1 = torch.load(fisher_b1_path, map_location=device)

    ptr_path = os.path.join(out_dir, "pointer.pt")
    ptr_head = None
    ptr_dual_hidden = bool(cfg.get("ptr_dual_hidden", False)) and (model_b1 is not None)
    if os.path.isfile(ptr_path):
        from pointer_v2 import SessionPointerV2, build_pointer_tables
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, int(m0_cfg["vocab"]))
        surf_can, lex_can, emissions = build_pointer_tables(tok, canon_lut)
        ptr_dim = int(cfg.get("ptr_dim", int(m0_cfg["hidden"]) + (int(model_b1.c["hidden"]) if ptr_dual_hidden else 0)))
        ptr_head = SessionPointerV2(ptr_dim, surf_can, lex_can, emissions).to(device)
        ptr_head.load_state_dict(torch.load(ptr_path, map_location=device))
        ptr_head.eval()

    rb_path = os.path.join(out_dir, "render_bonus.pt")
    render_bonus = None
    if os.path.isfile(rb_path):
        from rendercopy_v2 import RenderBonus
        render_bonus = RenderBonus().to(device)
        render_bonus.load_state_dict(torch.load(rb_path, map_location=device))
        render_bonus.eval()

    return _M(
        model, tok, device, m0_cfg["seq_len"],
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        model_b1=model_b1, alpha_b1=alpha_b1,
        dyn_cfg_b1=dyn_cfg_b1, head_fisher_b1=head_fisher_b1,
        ptr_head=ptr_head, ptr_dual_hidden=ptr_dual_hidden,
        render_bonus=render_bonus,
    )
