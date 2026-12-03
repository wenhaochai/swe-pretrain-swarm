"""Pure-Static Hybrid Copy-GAU + SwiGLU Causal Language Model (`sr-31` Group B Data Efficiency).

Strictly Rule-1 compliant (`ANNOUNCEMENTS 14:00 UTC`):
  - Pure static causal trunk + static linear head (`0` external retrieval, `0` test-time adaptation).
  - Supports both standard unshared `L`-layer `MHGAU` (`sr-35/exp04@e3b8d3a9` #1 overall) and
    `(B31-2) Parcae-LoopCore` (`Prairie et al., 2026`, `arXiv:2604.12946`; `Zeitoun et al., 2026`, `arXiv:2604.21254`)
    `begin + Kx middle + end` parameter-shared middle-block looping with per-visit `Hyperloop` residual scales,
    per-visit `RMSNorm`s, and per-visit `w_ve` lexical value projections (100% SM90 Triton-fused).
  - Supports `(B31-1b) RepoPrior-LogitDebias` via static folded `logit_bias` buffer (`[vocab]`, `0.0 s` eval cost).
  - Incorporates Group D `sr-54 #12306ca` fast small-sequence `CopyTikTok.decode`.
"""
import base64
import inspect
import json
import math
import os
import re
import sys

# Force per-rank local /tmp cache dirs BEFORE importing tempfile or torch (`Cause N4`, `nanotb/394`).
_JIT_RANK = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
_JIT_ROOT = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_JIT_RANK}"
os.makedirs(_JIT_ROOT, exist_ok=True)
os.environ["TMPDIR"] = _JIT_ROOT
os.environ["TRITON_CACHE_DIR"] = os.path.join(_JIT_ROOT, "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_JIT_ROOT, "inductor")
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(_JIT_ROOT, "ext")
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCH_EXTENSIONS_DIR"], exist_ok=True)
import tempfile as _tempfile_init
_tempfile_init.tempdir = _JIT_ROOT

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lexical as LEX
import triton_kernels as TK
import inkling_trunk as IT

Inkling2Mini = IT.Inkling2Mini
INKLING_CONFIG = IT.INKLING_CONFIG
compile_inkling_blocks = IT.compile_inkling_blocks

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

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
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=768,
    mlp_dim=1536,
    layers=12,
    parcae_spec="",
    completep_base=0,
    heads=12,
    kv_heads=12,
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
    attn_out_init_scale=1.0,
    window_schedule=(1024, 2048, 4096, 8192, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}


def parse_parcae_spec(spec: str, n_layers: int) -> list:
    """Parses `'B+KxM+E'` (e.g. `'2+2x8+2'` on `n_layers=12` -> `20` logical visits) into physical block indices."""
    s = (spec or "").strip()
    if not s:
        return list(range(int(n_layers)))
    m = re.match(r"^(\d+)\+(\d+)x(\d+)\+(\d+)$", s)
    if not m:
        raise ValueError(f"Invalid parcae_spec={spec!r}; expected 'B+KxM+E' (e.g. '2+2x8+2')")
    n_beg, k_loop, n_mid, n_end = (int(m.group(i)) for i in range(1, 5))
    if n_beg + n_mid + n_end != int(n_layers):
        raise ValueError(
            f"parcae_spec={spec!r} requires B+M+E == layers ({n_beg}+{n_mid}+{n_end} != {n_layers})"
        )
    if k_loop < 1 or n_mid < 1:
        raise ValueError(f"parcae_spec={spec!r} requires K >= 1 and M >= 1")
    return (
        list(range(0, n_beg))
        + list(range(n_beg, n_beg + n_mid)) * k_loop
        + list(range(n_beg + n_mid, int(n_layers)))
    )


def _compute_visit_window(c: dict, visit_idx: int, n_visits: int) -> int:
    sched = c.get("window_schedule")
    if sched:
        w_raw = int(sched[visit_idx % len(sched)])
        return -1 if (w_raw < 0 or visit_idx == n_visits - 1) else w_raw
    pat = c.get("window_pattern", "SSSL").upper()
    is_long = (pat[visit_idx % len(pat)] == "L") or (visit_idx == n_visits - 1)
    return -1 if is_long else int(c.get("short_window", -1))


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self._sys_hdr_id = self.special_tokens.get(SYSTEM_HEADER)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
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
        self._has_enc_np = hasattr(self._enc, "encode_to_numpy")
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for s, idx in self.system_bodies.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        # Group D @sr-56 (sr-56/singleton-offsets@8c649d3c): O(1) singleton decode table for nanotb.score
        self.single_text = tuple(b.decode("utf-8", errors="replace") for b in pb)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.char_len_np = np.asarray(char_len, dtype=np.int32)

    def _split_system(self, text: str):
        # Group D @sr-53 (sr-53/system-body-token@d0609844) + `<|begin_of_text|>` eval parity fix:
        # Raw evaluation and training trajectories start with `<|begin_of_text|><|start_header_id|>system...`.
        if not self.system_bodies or self._sys_hdr_id is None:
            return (), text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if not text.startswith(SYSTEM_HEADER, start):
            return (), text
        start_body = start + len(SYSTEM_HEADER)
        end = text.find("<|eot_id|>", start_body, start_body + 32780)
        if end < 0:
            return (), text
        body_id = self.system_bodies.get(text[start_body:end])
        if body_id is None:
            return (), text
        prefix = (self.bos_id, self._sys_hdr_id, body_id) if start else (self._sys_hdr_id, body_id)
        return prefix, text[end:]

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        tail = self._enc.encode(rest, allowed_special="all")
        return [*prefix, *tail] if prefix else tail

    def encode_array(self, text: str) -> np.ndarray:
        # Group D @sr-56 (sr-56/fasttag-array-encode@352074a9): zero-Python-list numpy BPE encode
        prefix, rest = self._split_system(text)
        if self._has_enc_np:
            try:
                arr = self._enc.encode_to_numpy(rest, allowed_special="all")
            except UnicodeEncodeError:
                safe = rest.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
                arr = self._enc.encode_to_numpy(safe, allowed_special="all")
        else:
            try:
                arr = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
            except UnicodeEncodeError:
                safe = rest.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
                arr = np.asarray(self._enc.encode(safe, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return arr
        out_dt = np.uint32 if arr.itemsize < 4 else arr.dtype
        out = np.empty(len(prefix) + len(arr), dtype=out_dt)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = arr
        return out

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        parts = [self._split_system(t) for t in texts]
        tails = self._enc.encode_batch([r for _, r in parts], num_threads=max(1, int(num_threads)), allowed_special="all")
        return [[*p, *t] if p else t for (p, _), t in zip(parts, tails)]

    def decode(self, ids) -> str:
        # Group D @sr-54 (#12306ca) + @sr-56 (8c649d3c): O(1) n=1/n=2 fast path + Rust multi-token decode
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            return self.single_text[int(ids[0])]
        if n == 2:
            i0, i1 = int(ids[0]), int(ids[1])
            cl = self.char_len
            if cl[i0] >= 0 and cl[i1] >= 0:
                st = self.single_text
                return st[i0] + st[i1]
            pb = self.pb
            return (pb[i0] + pb[i1]).decode("utf-8", errors="replace")
        ids_l = ids if isinstance(ids, list) else [int(i) for i in ids]
        try:
            return self._enc.decode(ids_l, errors="replace")
        except KeyError:
            pb = self.pb
            return b"".join(pb[int(i)] for i in ids_l).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str):
        # Group D @sr-56 (8c649d3c): zero-Python-loop vectorized (n, 2) int64 offsets for nanotb.score
        if not text:
            return np.zeros((0, 2), dtype=np.int64)
        ids_arr = self.encode_array(text)
        n = int(ids_arr.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)
        cl = self.char_len_np[ids_arr]
        out = np.empty((n, 2), dtype=np.int64)
        if int(cl.min()) >= 0:
            np.cumsum(cl, dtype=np.int64, out=out[:, 1])
            out[0, 0] = 0
            if n > 1:
                out[1:, 0] = out[:-1, 1]
            return out
        pb = self.pb
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids_arr.tolist()):
            if not buf:
                c = int(cl[i])
                if c >= 0:
                    end = pos + c
                    out[i, 0] = pos
                    out[i, 1] = end
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            out[read : i + 1, 0] = pos
            out[read : i + 1, 1] = end
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            out[read:n, 0] = pos
            out[read:n, 1] = pos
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
            "system_bodies": self.system_bodies,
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
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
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

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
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
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True,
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

    a_c = torch.complex(ar, ai).unsqueeze(0)
    z_c = torch.cat([torch.complex(xqr, xqi), torch.complex(xkr, xki)], dim=1)
    if N > 1:
        z0 = torch.zeros((1, 1, 1), dtype=torch.complex64, device=qf.device)
        m_c = torch.where(dk.view(N, 1, 1), a_c.expand(N, H_holo, 16), z0).repeat(1, 2, 1)
        step = 1
        while step < N:
            z_c = torch.cat([z_c[:step], z_c[step:] + m_c[step:] * z_c[:-step]], dim=0)
            m_c = torch.cat([m_c[:step], m_c[step:] * m_c[:-step]], dim=0)
            step <<= 1
    sq_c, sk_c = z_c[:, :H_holo, :], z_c[:, H_holo:, :]
    sqr, sqi = sq_c.real, sq_c.imag
    skr, ski = sk_c.real, sk_c.imag
    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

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
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink, k_ro_bias,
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
    if k_ro_bias is not None and r_dim == 32:
        kf = torch.cat([kf[:, :, :32] + k_ro_bias.view(1, KV, 32).float(), kf[:, :, 32:]], dim=-1)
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


_PRE, _POST = gau_pre, gau_post


def compile_blocks(**kw):
    global _PRE, _POST
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


class ParcaeVisitAdapter(nn.Module):
    """Per-visit adapter for looped middle blocks (`Prairie et al., 2026` Parcae + `Zeitoun et al., 2026` Hyperloop).
    Gives each extra loop visit `v_idx` its own `w_ve` (`[EKV, D]` -> disjoint `dve_all_buf` row slice in SM90 Triton!),
    per-visit `RMSNorm` weights, and per-visit `Hyperloop` `(resid_scale, x0_scale, skip_scale)` while sharing 92% of
    the heavy GAU + SwiGLU 2D projection parameters (`w_u, w_v, w_q, w_k, w_o, w_gate, w_up, w_down`) across visits.
    """

    def __init__(self, c: dict, visit_idx: int, n_visits: int, EKV: int, has_mlp: bool):
        super().__init__()
        D = int(c["hidden"])
        self.visit_idx = int(visit_idx)
        self.window = _compute_visit_window(c, visit_idx, n_visits)
        self.use_skip = bool(c.get("unet_skips", True)) and (visit_idx >= n_visits // 2)
        self.w_ve = nn.Linear(D, EKV, bias=False)
        self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        self.use_mlp_x0 = bool(c.get("use_mlp_x0", False)) and bool(has_mlp)
        self.mlp_x0_init = float(c.get("mlp_x0_init", 0.1))
        if has_mlp:
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
            if self.use_mlp_x0:
                self.mlp_resid_scale = nn.Parameter(torch.full((1,), 1.0))
                self.mlp_x0_scale = nn.Parameter(torch.full((1,), self.mlp_x0_init))
            else:
                self.register_parameter("mlp_resid_scale", None)
                self.register_parameter("mlp_x0_scale", None)
        else:
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)
            self.register_parameter("mlp_resid_scale", None)
            self.register_parameter("mlp_x0_scale", None)


class MHGAULayer(nn.Module):
    """Hybrid Copy-GAU + SwiGLU block."""

    def __init__(self, c: dict, layer_idx: int, visit_idx: int = None, n_visits: int = None):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        assert H % KV == 0 and g_u >= 1 and r_dim % 2 == 0 and 0 <= r_dim <= hd
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        v_eff = layer_idx if visit_idx is None else int(visit_idx)
        nv_eff = int(c["layers"]) if n_visits is None else int(n_visits)
        self.H, self.KV, self.G_q, self.g_u, self.hd = H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, c["eps"]
        self.beta_low = float(c.get("diag_beta_low", 0.20))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        self.window = _compute_visit_window(c, v_eff, nv_eff)
        self.use_holo_cfg = bool(c.get("use_holo", False)) and (r_dim == 32) and (H == KV) and (H >= 4)
        # Ensure holo_logit exists whenever global_shift_nope is enabled so looped visits with window=-1 use SM90 Triton!
        self.use_holo = self.use_holo_cfg and (
            (v_eff % 6) >= 2 or self.window < 0 or self.window >= 4096 or bool(c.get("parcae_spec", ""))
        )
        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_skip = bool(c.get("unet_skips", True)) and (v_eff >= nv_eff // 2)
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and (self.window < 0)
        self.use_recency = bool(c.get("use_recency", False)) and (r_dim == 32)
        self.use_k_ro_bias = bool(c.get("use_k_ro_bias", False)) and (r_dim == 32)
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
        if self.use_k_ro_bias:
            self.k_ro_bias = nn.Parameter(torch.zeros(KV * 32))
        else:
            self.register_parameter("k_ro_bias", None)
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
        self.use_mlp_x0 = bool(c.get("use_mlp_x0", False)) and (self.mlp_dim > 0)
        self.mlp_x0_init = float(c.get("mlp_x0_init", 0.1))
        if self.mlp_dim > 0:
            self.w_gate = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_up = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_down = nn.Linear(self.mlp_dim, D, bias=False)
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
            if self.use_mlp_x0:
                self.mlp_resid_scale = nn.Parameter(torch.full((1,), 1.0))
                self.mlp_x0_scale = nn.Parameter(torch.full((1,), self.mlp_x0_init))
            else:
                self.register_parameter("mlp_resid_scale", None)
                self.register_parameter("mlp_x0_scale", None)
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)
            self.register_parameter("mlp_resid_scale", None)
            self.register_parameter("mlp_x0_scale", None)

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

    def forward_visit(self, x, x0, skip, vp, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        win = vp.window
        do_sh = bool(self.do_shift or (win < 0 and self.use_holo))
        u, v, q, k = _PRE(
            x, x0, skip,
            vp.resid_scale, vp.x0_scale, vp.skip_scale, vp.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, vp.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink, self.k_ro_bias,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            do_sh, self.use_holo, self.use_lexmix_v, self.eps,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, win)
        x_mid = _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            vp.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.mlp_dim > 0:
            if vp.mlp_resid_scale is not None and vp.mlp_x0_scale is not None:
                dt_m = x_mid.dtype
                x_mlp_in = x_mid * vp.mlp_resid_scale.to(dt_m) + x0 * vp.mlp_x0_scale.to(dt_m)
            else:
                x_mlp_in = x_mid
            h_mlp = rms_norm(x_mlp_in, vp.mlp_layernorm, self.eps)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, vp.post_mlp_layernorm, self.eps)
        return x_mid


class MHGAU(nn.Module):
    """SM90 Inter-Layer Fused Hybrid Copy-GAU + SwiGLU with optional `Parcae-LoopCore` + `RepoPrior-LogitDebias`."""

    def __init__(self, c: dict, init_weights: bool = True):
        super().__init__()
        self.c = dict(c)
        V, D = int(c["vocab"]), int(c["hidden"])
        L_phys = int(c["layers"])
        self.visit_block_idx = parse_parcae_spec(str(c.get("parcae_spec", "")), L_phys)
        self.n_visits = len(self.visit_block_idx)
        self.is_looped = self.n_visits != L_phys or self.visit_block_idx != list(range(L_phys))

        # Determine first-occurrence visit index for each physical block
        first_visit_of_blk = {}
        for v_idx, b_idx in enumerate(self.visit_block_idx):
            if b_idx not in first_visit_of_blk:
                first_visit_of_blk[b_idx] = v_idx

        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([
            MHGAULayer(c, b_idx, visit_idx=first_visit_of_blk[b_idx], n_visits=self.n_visits)
            for b_idx in range(L_phys)
        ])

        # Extra visit adapters ONLY for repeated visits (`pass_idx >= 1`), preserving 100% state_dict identity when unlooped
        extra_list = []
        self._visit_extra_idx = [-1] * self.n_visits
        seen_blk = set()
        EKV = self.layers[0].EKV if L_phys > 0 else (int(c["kv_heads"]) * int(c["head_dim"]))
        has_mlp = int(c.get("mlp_dim", 0)) > 0
        for v_idx, b_idx in enumerate(self.visit_block_idx):
            if b_idx in seen_blk:
                self._visit_extra_idx[v_idx] = len(extra_list)
                extra_list.append(ParcaeVisitAdapter(c, v_idx, self.n_visits, EKV, has_mlp))
            else:
                seen_blk.add(b_idx)
        self.extra_visits = nn.ModuleList(extra_list)

        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        # (B31-1b) Static folded cross-repo specificity prior logit bias (`0.0 s` inference cost!)
        self.register_buffer("logit_bias", torch.zeros(V, dtype=torch.float32))
        self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32))
        # Compile-away DualSurface row lookups (`@sr-51` / `@sr-26`); folded into `embed.weight` & `lm_head.weight` post-SWA
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        if init_weights:
            self.reset_parameters()

    def set_surface_rows(self, rows):
        if rows is None:
            self.surface_rows = None
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long).contiguous()

    def set_head_surface_rows(self, rows):
        if rows is None:
            self.head_surface_rows = None
        else:
            self.head_surface_rows = rows.to(device=self.lm_head.weight.device, dtype=torch.long).contiguous()

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None:
            return LEX.embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    def effective_head_weight(self) -> torch.Tensor:
        if self.head_surface_rows is not None:
            return LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows)
        return self.lm_head.weight

    @torch.no_grad()
    def fold_surface_rows(self) -> bool:
        folded_any = False
        if self.surface_rows is not None:
            V = int(self.embed.weight.shape[0])
            ids = torch.arange(V, device=self.embed.weight.device, dtype=torch.long)
            folded = LEX.embed(ids, self.embed.weight, self.surface_rows)
            self.embed.weight.copy_(folded)
            self.surface_rows = None
            folded_any = True
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None
            folded_any = True
        return folded_any

    def get_visit_provider(self, v_idx: int):
        ex_i = self._visit_extra_idx[v_idx]
        if ex_i >= 0:
            return self.extra_visits[ex_i]
        return self.layers[self.visit_block_idx[v_idx]]

    def all_ve_linears(self) -> list:
        return [self.get_visit_provider(v_idx).w_ve for v_idx in range(self.n_visits)]

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            L = len(self.layers)
            V_log = self.n_visits
            if self._packed_ws is None:
                D = self.c["hidden"]
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                D_ff = self.layers[0].mlp_dim
                dev = self.embed.weight.device
                ve_lins = self.all_ve_linears()
                self._packed_ws = {
                    "w_ve_all": torch.empty((V_log * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(lin.weight for lin in ve_lins),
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
            for v_idx in range(V_log):
                vp = self.get_visit_provider(v_idx)
                w_ve_all[v_idx * EKV : (v_idx + 1) * EKV].copy_(vp.w_ve.weight)
            for i, blk in enumerate(self.layers):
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

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        dev = self.embed.weight.device
        D = self.c["hidden"]
        if dev.type == "cuda":
            g = torch.Generator(device=dev).manual_seed(int(seed))

            def tn(shape):
                t = torch.empty(shape, dtype=torch.float32, device=dev)
                nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
                return t
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))

            def tn(shape):
                t = torch.empty(shape, dtype=torch.float32)
                nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
                return t.to(dev)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.logit_bias.zero_()
        self.id_inv_tau.fill_(1.0)
        self._const_one.fill_(1.0)
        self._const_zero.zero_()
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        # CompleteP / Parcae depth-aware residual scaling so V_log visits maintain unit residual variance
        cp_base = int(self.c.get("completep_base", 0))
        if cp_base > 0 and self.n_visits > cp_base:
            res_post_init = math.sqrt(float(cp_base) / float(self.n_visits))
        elif self.is_looped and self.n_visits > len(self.layers):
            res_post_init = math.sqrt(float(len(self.layers)) / float(self.n_visits))
        else:
            res_post_init = 1.0

        attn_out_scale = float(self.c.get("attn_out_init_scale", 1.0))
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
            if blk.k_ro_bias is not None:
                blk.k_ro_bias.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_(
                    (torch.eye(blk.H, device=blk.w_ctw0.device, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1)
                )
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(res_post_init * attn_out_scale)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(res_post_init)
                if blk.mlp_resid_scale is not None:
                    blk.mlp_resid_scale.fill_(1.0)
                    blk.mlp_x0_scale.fill_(blk.mlp_x0_init)

        for vp in self.extra_visits:
            vp.w_ve.weight.copy_(tn(vp.w_ve.weight.shape) / math.sqrt(vp.w_ve.weight.shape[1]))
            vp.resid_scale.fill_(1.1)
            vp.x0_scale.fill_(0.1)
            if vp.skip_scale is not None:
                vp.skip_scale.fill_(1.0)
            vp.input_layernorm.fill_(1.0)
            vp.post_gau_layernorm.fill_(res_post_init * attn_out_scale)
            if vp.mlp_layernorm is not None:
                vp.mlp_layernorm.fill_(1.0)
                vp.post_mlp_layernorm.fill_(res_post_init)
                if vp.mlp_resid_scale is not None:
                    vp.mlp_resid_scale.fill_(1.0)
                    vp.mlp_x0_scale.fill_(vp.mlp_x0_init)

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

        V_log = self.n_visits
        use_triton_fast = (
            V_log > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(
                not ((self.get_visit_provider(v).window < 0 and bool(self.c.get("global_shift_nope", True)))
                     and not self.layers[self.visit_block_idx[v]].use_holo)
                for v in range(V_log)
            )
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
            n_enc = V_log // 2
            skips = []
            x = raw

            vp0 = self.get_visit_provider(0)
            b0 = self.layers[self.visit_block_idx[0]]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                vp0.resid_scale, vp0.x0_scale, None,
                vp0.input_layernorm, b0.eps,
            )

            for v_idx in range(V_log):
                b_idx = self.visit_block_idx[v_idx]
                blk = self.layers[b_idx]
                vp = self.get_visit_provider(v_idx)
                win_v = vp.window
                sk_mask = sink_global if win_v < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[b_idx]
                    W_uvqk_l, W_o_l = lv[0], lv[1]
                    W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][b_idx], ws["w_o"][b_idx]
                    W_gu_l, W_down_l = ws["w_gu"][b_idx], ws["w_down"][b_idx]

                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if v_idx == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    None if direct_leaf else blk.w_u.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink, blk.k_ro_bias,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    v_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, win_v)

                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        vp.post_gau_layernorm,
                        x0, None,
                        vp.mlp_resid_scale if vp.mlp_resid_scale is not None else self._const_one,
                        vp.mlp_x0_scale if vp.mlp_x0_scale is not None else self._const_zero,
                        None,
                        vp.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if v_idx < V_log - 1:
                        nxt_vp = self.get_visit_provider(v_idx + 1)
                        if nxt_vp.use_skip:
                            if v_idx < n_enc:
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

                        x, h = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            vp.post_mlp_layernorm,
                            x0, skip_next,
                            nxt_vp.resid_scale, nxt_vp.x0_scale,
                            nxt_vp.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt_vp.input_layernorm,
                            skip_is_self, direct_leaf, blk.eps,
                        )
                        if v_idx < n_enc and not skip_is_self:
                            skips.append(x)
                    else:
                        return TK._SwiGLUPostFinalNormFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            vp.post_mlp_layernorm, self.norm,
                            direct_leaf, blk.eps,
                        )
                elif v_idx < V_log - 1:
                    nxt_vp = self.get_visit_provider(v_idx + 1)
                    if nxt_vp.use_skip:
                        if v_idx < n_enc:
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
                        vp.post_gau_layernorm,
                        x0, skip_next,
                        nxt_vp.resid_scale, nxt_vp.x0_scale,
                        nxt_vp.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt_vp.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if v_idx < n_enc and not skip_is_self:
                        skips.append(x)
                else:
                    return TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        vp.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )

        # Eager / CPU reference path (100% mathematically equivalent)
        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = V_log // 2
        skips = []
        x = raw
        for v_idx in range(V_log):
            blk = self.layers[self.visit_block_idx[v_idx]]
            vp = self.get_visit_provider(v_idx)
            sk = skips.pop() if (vp.use_skip and skips) else None
            sk_mask = sink_global if vp.window < 0 else sink_loc
            x = blk.forward_visit(x, x0, sk, vp, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if v_idx < n_enc:
                skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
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
    pos_ids = np.ones(N, dtype=np.int64)
    pos_ids[0] = 0
    if len(pos_starts) > 1:
        pos_ids[pos_starts[1:]] = 1 - np.diff(pos_starts)
    np.cumsum(pos_ids, out=pos_ids)
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def make_model(m_cfg: dict, init_weights: bool = True):
    arch = str((m_cfg or {}).get("arch", "mhgau")).strip().lower()
    if arch.startswith("inkling"):
        return IT.Inkling2Mini(m_cfg, init_weights=init_weights)
    merged = dict(CONFIG)
    if m_cfg is not None:
        merged.update(m_cfg)
    merged["arch"] = "mhgau"
    return MHGAU(merged, init_weights=init_weights)


class _StaticM:
    """Pure static, strictly stateless causal LM wrapper for `nanotb.score` (`Rule 1` compliant).
    Supports K=1 single trunk (`Inkling2Mini` or `MHGAU`) or K>=2 cross-architecture pure-static
    Hybrid Linear + PoE log-probability ensemble.
    """

    test_time_adaptation = False

    def __init__(
        self,
        models,
        tok,
        device,
        context: int,
        weights=None,
        beta_geo: float = 0.0,
        inv_tau: float = 1.0,
        ens_id_inv_tau=None,
    ):
        if isinstance(models, nn.Module):
            models = [models]
        self.models = list(models)
        self.model = self.models[0]
        w_raw = [max(1e-8, float(x)) for x in (weights if weights else [1.0 / len(self.models)] * len(self.models))]
        w_sum = sum(w_raw)
        self.weights = [x / w_sum for x in w_raw]
        self.log_weights = [math.log(max(1e-12, x)) for x in self.weights]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.inv_tau = float(inv_tau)
        self.ens_id_inv_tau = None
        if ens_id_inv_tau is not None:
            et = torch.as_tensor(ens_id_inv_tau, dtype=torch.float32, device=torch.device(device)).contiguous()
            if et.numel() > 0 and bool((et - 1.0).abs().max().item() > 1e-6):
                self.ens_id_inv_tau = et
        self.tok = tok
        self.device = torch.device(device)
        self.context = int(context)
        self.max_seq_len = int(context)
        self.bos_id = None
        self.test_time_adaptation = False
        self._is_custom = isinstance(tok, CopyTikTok)
        self.eos_id = int(self.model.c.get("eos_id", EOS_ID))
        self.eot_id = int(self.model.c.get("eot_id", -1))
        self._is_inkling = [bool(getattr(m, "is_inkling", False)) for m in self.models]
        self._rope_specs = [
            None if is_ink else (int(m.c.get("rope_dim", 32)), float(m.c.get("rope_theta", 1000000.0)))
            for m, is_ink in zip(self.models, self._is_inkling)
        ]
        self._ropes = [
            None if spec is None else rope_tables(self.context, spec[0], spec[1], self.device)
            for spec in self._rope_specs
        ]
        self._rope_cap = int(self.context)
        self._head_t_cache = [None] * len(self.models)
        self._head_t_keys = [None] * len(self.models)
        self._mm_fp32_out = None

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids) -> str:
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def encode(self, text: str):
        return self.tokenize(text)

    def decode(self, ids) -> str:
        return self.detokenize(ids)

    def _ensure_ropes(self, T: int):
        if T > self._rope_cap:
            with torch.inference_mode(False):
                self._ropes = [
                    None if spec is None else rope_tables(T, spec[0], spec[1], self.device)
                    for spec in self._rope_specs
                ]
            self._rope_cap = int(T)

    def _run_member_hidden(self, k: int, ids_r_1d, cu_r, max_r: int, pos_r, dk_r, lp_r, sl_r):
        m = self.models[k]
        if self._is_inkling[k]:
            return m.hidden(ids_r_1d, cu_r, max(1, max_r))
        cos_r = self._ropes[k][0].index_select(0, pos_r)
        sin_r = self._ropes[k][1].index_select(0, pos_r)
        return m.hidden(
            ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, max_r), log_pos=lp_r, sink_local=sl_r
        )

    def _get_head_t_and_bias(self, k: int, h_dtype: torch.dtype):
        m = self.models[k]
        w_src = m.lm_head.weight
        hs_src = m.head_surface_rows
        w_ver = -2 if w_src.is_inference() else w_src._version
        hs_ver = (-1 if hs_src is None else (-2 if hs_src.is_inference() else hs_src._version))
        w_key = (
            w_ver,
            w_src.data_ptr(),
            w_src.device,
            h_dtype,
            hs_ver,
            hs_src.data_ptr() if hs_src is not None else 0,
        )
        if self._head_t_cache[k] is None or self._head_t_keys[k] != w_key:
            with torch.inference_mode(False):
                W_act = m.effective_head_weight().detach()
                if W_act.is_inference():
                    W_act = W_act.clone()
                W_cast = W_act if W_act.dtype == h_dtype else W_act.to(h_dtype)
                self._head_t_cache[k] = W_cast.t().contiguous()
            self._head_t_keys[k] = w_key
        bias = m.effective_bias() if hasattr(m, "effective_bias") else m.logit_bias
        has_b = bool((bias.abs().max().item() > 0.0)) if bias is not None else False
        b_row = bias.float().view(1, -1) if has_b else None
        return self._head_t_cache[k], b_row

    def _get_post_tau(self, k: int, ids_1d: torch.Tensor):
        m = self.models[k]
        tau = getattr(m, "id_inv_tau", None)
        if tau is None or tau.numel() == 0:
            return None
        if not bool((tau - 1.0).abs().max().item() > 1e-6):
            return None
        return tau.index_select(0, ids_1d).float().unsqueeze(-1)

    def _proj_chunk(self, h_slice: torch.Tensor, W_t: torch.Tensor, b_row, dst: torch.Tensor, post_tau_slice=None):
        if self._mm_fp32_out is None:
            if h_slice.is_cuda and h_slice.dtype == torch.bfloat16:
                try:
                    torch.mm(h_slice[:1], W_t, out=dst[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        if self._mm_fp32_out:
            torch.mm(h_slice, W_t, out=dst, out_dtype=torch.float32)
        else:
            dst.copy_((h_slice @ W_t).float())
        if b_row is not None:
            dst.add_(b_row)
        if post_tau_slice is not None:
            dst.mul_(post_tau_slice)

    @torch.inference_mode()
    def logits(self, input_ids) -> torch.Tensor:
        if not isinstance(input_ids, torch.Tensor):
            ids_2d = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        else:
            ids_2d = input_ids.to(device=self.device, dtype=torch.long)
        if ids_2d.ndim == 1:
            ids_2d = ids_2d.unsqueeze(0)
        B, T = ids_2d.shape
        V = int(self.model.c["vocab"])
        if B == 0 or T == 0:
            return torch.zeros((B, T, V), dtype=torch.float32, device=self.device)
        need_gau = not all(self._is_inkling)
        if need_gau:
            self._ensure_ropes(T)
        chunk = 4096

        outs = []
        for r in range(B):
            ids_r_2d = ids_2d[r : r + 1]
            ids_r_1d = ids_r_2d.reshape(-1)
            cu_r, max_r, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, self.eos_id)
            if need_gau:
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r | (ids_r_1d == self.eot_id)) if self.eot_id >= 0 else (~dk_r)
            else:
                lp_r = None
                sl_r = None
            out_r = torch.empty((T, V), dtype=torch.float32, device=self.device)

            if len(self.models) == 1:
                h = self._run_member_hidden(0, ids_r_1d, cu_r, max_r, pos_r, dk_r, lp_r, sl_r)
                W_t, b_row = self._get_head_t_and_bias(0, h.dtype)
                pt0 = self._get_post_tau(0, ids_r_1d)
                for i0 in range(0, T, chunk):
                    i1 = min(T, i0 + chunk)
                    self._proj_chunk(h[i0:i1], W_t, b_row, out_r[i0:i1], None if pt0 is None else pt0[i0:i1])
                outs.append(out_r.view(1, T, V))
                continue

            hs = []
            W_ts = []
            b_rows = []
            pts = []
            for k in range(len(self.models)):
                hk = self._run_member_hidden(k, ids_r_1d, cu_r, max_r, pos_r, dk_r, lp_r, sl_r)
                hs.append(hk)
                wt, br = self._get_head_t_and_bias(k, hk.dtype)
                W_ts.append(wt)
                b_rows.append(br)
                pts.append(self._get_post_tau(k, ids_r_1d))

            bg = self.beta_geo
            buf = torch.empty((min(chunk, T), V), dtype=torch.float32, device=self.device)
            geo_buf = (
                torch.empty((min(chunk, T), V), dtype=torch.float32, device=self.device)
                if (1e-7 < bg < 1.0 - 1e-7)
                else None
            )
            log_1m_bg = math.log(max(1e-12, 1.0 - bg)) if geo_buf is not None else 0.0
            log_bg = math.log(max(1e-12, bg)) if geo_buf is not None else 0.0
            ens_pt_r = (
                self.ens_id_inv_tau.index_select(0, ids_r_1d).float().unsqueeze(-1)
                if self.ens_id_inv_tau is not None
                else None
            )

            for i0 in range(0, T, chunk):
                i1 = min(T, i0 + chunk)
                sz = i1 - i0
                acc = out_r[i0:i1]
                sc = buf[:sz]
                self._proj_chunk(hs[0][i0:i1], W_ts[0], b_rows[0], acc, None if pts[0] is None else pts[0][i0:i1])
                acc.copy_(F.log_softmax(acc, dim=-1))
                if bg <= 1e-7:
                    acc.add_(self.log_weights[0])
                    for k in range(1, len(self.models)):
                        self._proj_chunk(hs[k][i0:i1], W_ts[k], b_rows[k], sc, None if pts[k] is None else pts[k][i0:i1])
                        sc.copy_(F.log_softmax(sc, dim=-1))
                        sc.add_(self.log_weights[k])
                        torch.logaddexp(acc, sc, out=acc)
                elif bg >= 1.0 - 1e-7:
                    acc.mul_(self.weights[0])
                    for k in range(1, len(self.models)):
                        self._proj_chunk(hs[k][i0:i1], W_ts[k], b_rows[k], sc, None if pts[k] is None else pts[k][i0:i1])
                        sc.copy_(F.log_softmax(sc, dim=-1))
                        acc.add_(sc, alpha=self.weights[k])
                    acc.copy_(F.log_softmax(acc, dim=-1))
                else:
                    gb = geo_buf[:sz]
                    gb.copy_(acc).mul_(self.weights[0])
                    acc.add_(self.log_weights[0])
                    for k in range(1, len(self.models)):
                        self._proj_chunk(hs[k][i0:i1], W_ts[k], b_rows[k], sc, None if pts[k] is None else pts[k][i0:i1])
                        sc.copy_(F.log_softmax(sc, dim=-1))
                        gb.add_(sc, alpha=self.weights[k])
                        sc.add_(self.log_weights[k])
                        torch.logaddexp(acc, sc, out=acc)
                    gb.copy_(F.log_softmax(gb, dim=-1))
                    acc.add_(log_1m_bg)
                    gb.add_(log_bg)
                    torch.logaddexp(acc, gb, out=acc)
                need_renorm = False
                if ens_pt_r is not None:
                    acc.mul_(ens_pt_r[i0:i1])
                    need_renorm = True
                if abs(self.inv_tau - 1.0) > 1e-6:
                    acc.mul_(self.inv_tau)
                    need_renorm = True
                if need_renorm:
                    acc.copy_(F.log_softmax(acc, dim=-1))
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def _load_member_fast(m_cfg: dict, ckpt_path: str, device):
    dev = torch.device(device)
    with torch.device("meta"):
        model = make_model(m_cfg, init_weights=False)
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point() and (v.device != dev or v.dtype != torch.float32 or not v.is_contiguous()):
                sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
            elif not v.is_floating_point() and (v.device != dev or not v.is_contiguous()):
                sd[k] = v.to(device=dev).contiguous()
    if "logit_bias" not in sd:
        sd["logit_bias"] = torch.zeros(int(m_cfg["vocab"]), dtype=torch.float32, device=dev)
    if "id_inv_tau" not in sd:
        sd["id_inv_tau"] = torch.ones(int(m_cfg["vocab"]), dtype=torch.float32, device=dev)
    model.load_state_dict(sd, assign=True, strict=True)
    if isinstance(model, MHGAU):
        model._const_one = torch.ones(1, dtype=torch.float32, device=dev)
        model._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
    elif dev.type == "cuda" and getattr(model, "is_inkling", False):
        for blk in model.layers:
            for attr in (
                "q_proj", "k_proj", "v_proj", "ve_proj", "o_gate_proj", "o_proj",
                "sink_proj", "rel_linear", "k_sconv_proj", "v_sconv_proj",
                "gate_proj", "up_proj", "down_proj",
            ):
                lin = getattr(blk, attr, None)
                if isinstance(lin, nn.Linear) and lin.weight.dtype != torch.bfloat16:
                    lin.weight = nn.Parameter(lin.weight.to(torch.bfloat16).contiguous(), requires_grad=False)
            if getattr(blk, "holo_projs", None) is not None:
                for hm in blk.holo_projs:
                    if isinstance(hm, nn.Linear) and hm.weight.dtype != torch.bfloat16:
                        hm.weight = nn.Parameter(hm.weight.to(torch.bfloat16).contiguous(), requires_grad=False)
                blk._eval_holo_cat = torch.cat([hm.weight.detach() for hm in blk.holo_projs], dim=1).contiguous()
    model.eval()
    return model


_load_mhgau_fast = _load_member_fast


def load(out_dir, device):
    with torch.inference_mode(False):
        with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        ens_ckpts = cfg.get("ensemble_ckpts")
        ens_weights = cfg.get("ensemble_weights")
        beta_geo = float(cfg.get("ensemble_beta_geo", 0.0))
        ens_id_tau = None
        ens_tau_file = cfg.get("ensemble_id_inv_tau_file")
        if isinstance(ens_tau_file, str) and ens_tau_file:
            ens_tau_path = os.path.join(out_dir, ens_tau_file)
            if os.path.isfile(ens_tau_path):
                ens_id_tau = torch.load(ens_tau_path, map_location=device, weights_only=True)
        models = []
        if isinstance(ens_ckpts, list) and len(ens_ckpts) >= 2:
            ens_cfgs = cfg.get("ensemble_model_cfgs") or [cfg["model"]] * len(ens_ckpts)
            for ck_name, m_cfg in zip(ens_ckpts, ens_cfgs):
                models.append(_load_member_fast(m_cfg, os.path.join(out_dir, ck_name), device))
        else:
            models.append(_load_member_fast(cfg["model"], os.path.join(out_dir, "model.pt"), device))
        custom_path = os.path.join(out_dir, "custom_tok.json")
        if os.path.isfile(custom_path):
            tok = CopyTikTok.load(custom_path)
        else:
            from tokenizers import Tokenizer
            tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
            tok = Tokenizer.from_file(tok_path)
        return _StaticM(
            models,
            tok,
            device,
            int(cfg["model"].get("seq_len", 32768)),
            weights=ens_weights,
            beta_geo=beta_geo,
            inv_tau=float(cfg.get("ensemble_inv_tau", 1.0)),
            ens_id_inv_tau=ens_id_tau,
        )
