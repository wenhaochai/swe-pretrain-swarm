"""Group A `[A][60m]` Wide-12L `Inkling 2 Mini` (`D=1536, I=4608, H=24, KV=4, hd=64, block=3, BoundFull[L3,L9]`) + Zero-Pad `HoloDual` (`ar_reset_boundary=False`) + Orthonormal DCT-II Split-Band Hopper FA3 + 1-Pass `BlockAttnRes+RMSNorm+x0_mlp_gate` (`inkling_attnres_v2`) + SM90 `Canon-D SwiGLU` + Per-Channel `SublayerScale(2.0, 0.5)` + `ArgsOnly-LSE0` (`sr-12/exp10`).
"""
import base64
import contextlib
from functools import partial
import json
import math
import os
import re
import sys
import tempfile

# Isolate per-process Triton/Inductor/temp dirs during multi-GPU `nanotb.score` before `import torch`
if not os.environ.get("TRITON_CACHE_DIR", "").startswith("/tmp/nanotb_jit_"):
    _sc_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_sc"
    _sc_tmp = f"{_sc_root}/tmp"
    for _sd in (_sc_root, _sc_tmp, f"{_sc_root}/triton", f"{_sc_root}/inductor", f"{_sc_root}/torch_ext"):
        os.makedirs(_sd, mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = _sc_tmp
    os.environ["TEMP"] = _sc_tmp
    os.environ["TMP"] = _sc_tmp
    tempfile.tempdir = _sc_tmp
    os.environ["TRITON_CACHE_DIR"] = f"{_sc_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_sc_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_sc_root}/torch_ext"

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import lexical as LEX
from inkling_attn_fourier import inkling_attn_fourier, projected_rel_proj
from inkling_attn_fused import _HAS_TRITON, inkling_attn_fused, precompute_attn_bounds
from inkling_attnres_v2 import (
    block_attn_res,
    block_attn_res_rms_norm,
    block_attn_res_rms_norm_3way,
    rms_norm_bf16,
    self_check as _ar_self_check,
    set_triton_enabled as _set_ar_triton,
    unweighted_rms_norm_bf16,
)
from inkling_canond_swiglu import (
    canond_swiglu as _fused_canond_swiglu,
    self_check as _canond_self_check,
    set_triton_enabled as _set_canond_triton,
)
from inkling_holo_ema import (
    holo_ema_bank,
    self_check as _holo_self_check,
    set_triton_enabled as _set_holo_triton,
)
from inkling_hydra_msconv import hydra_msconv as _fused_hydra_msconv
from inkling_msar12 import unit_msar_12tap as _fused_unit_msar_12tap
from inkling_sconv import (
    dynamic_sconv as _fused_dynamic_sconv,
    self_check as _dyn_sconv_self_check,
    set_triton_enabled as _set_dyn_sconv_triton,
)
from inkling_split_band_attn import inkling_split_band_attn, precompute_split_band_bounds
from inkling_static_sconv import (
    self_check as _static_sconv_self_check,
    set_triton_enabled as _set_static_sconv_triton,
    static_sconv as _fused_static_sconv,
    unit_sconv as _fused_unit_sconv,
)
from ordered_mix import message_attn_res_all, score_head

_CKPT_FN = partial(grad_ckpt, use_reentrant=False, preserve_rng_state=False)


def run_triton_self_checks(device: torch.device | str = "cuda") -> dict[str, bool]:
    """Run startup forward+backward parity self-checks on all custom Triton modules; auto-disables any failing kernel."""
    dev = torch.device(device)
    checks = {
        "attnres_v2": (_ar_self_check, _set_ar_triton),
        "static_sconv": (_static_sconv_self_check, _set_static_sconv_triton),
        "canond_swiglu": (_canond_self_check, _set_canond_triton),
        "dyn_sconv": (_dyn_sconv_self_check, _set_dyn_sconv_triton),
        "holo_ema": (_holo_self_check, _set_holo_triton),
    }
    out: dict[str, bool] = {}
    for name, (chk_fn, toggle_fn) in checks.items():
        try:
            ok = bool(chk_fn(dev))
        except Exception:
            ok = False
        if not ok:
            toggle_fn(False)
        out[name] = ok
    return out

def apply_collective_self_checks(res: dict[str, bool]) -> None:
    """Applies rank-synchronized Triton self-check verdicts identically across all DDP ranks before `compile_blocks`."""
    toggles = {
        "attnres_v2": _set_ar_triton,
        "static_sconv": _set_static_sconv_triton,
        "canond_swiglu": _set_canond_triton,
        "dyn_sconv": _set_dyn_sconv_triton,
        "holo_ema": _set_holo_triton,
    }
    for name, ok in res.items():
        fn = toggles.get(name)
        if fn is not None:
            fn(bool(ok))


BOS_ID, EOS_ID = 128000, 128001

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n"

ISO_HOMO_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
MACRO_BPE_PAT = ISO_HOMO_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling2_mini_wide12_d1536_holodual_noreset_fourier_fa3_x0mlp_canond_subscale_argslse0",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1536,
    inter=4608,
    layers=12,
    heads=24,
    kv_heads=4,
    head_dim=64,
    seq_len=32768,
    sliding_window_size=512,
    d_rel=16,
    rel_extent=1024,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    qk_l2_clip_threshold=16.0,    # 2 * sqrt(head_dim=64), matching official Inkling 2 Mini
    rel_l2_clip_threshold=8.0,    # 2 * sqrt(d_rel=16), matching official Inkling 2 Mini
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    full_attn_every=6,
    full_attn_offset=3,           # `3` -> BoundFull `[L3, L9]` on Wide-12L (`-0.00620 BPB` `8/8`)
    n_layers_per_attn_res_block=3, # Boundaries `L0, L3, L6, L9` (`4 + 1 HoloDual = 5 <= 7` 1-pass `inkling_attnres_v2`)
    ar_reset_boundary=False,      # Unbroken residual stream across BlockAttnRes boundaries (`-0.11024 BPB` `8/8` w/ HoloDual)
    msar_every=0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    split_checkpoint_loop=True,
    unckpt_full_loop=True,
    emb_drop=0.0,
    embed_gain=1.0,
    embed_init_std=0.0,       # <= 0.0 uses `1/sqrt(D)` when `emb_sqrtD=True`, else `1/D`
    emb_sqrtD=True,           # `#33e57c7`: fixes `1/D^2 < eps=1e-6` `0.545x` RMS collapse at `D=1536`
    indep_head=True,          # `#33e57c7`: independent `lm_head` init when `emb_sqrtD=True`
    o_proj_init_scale=1.0,
    down_proj_init_scale=1.0,
    ve_layers="",
    ve_init_scale=0.0,
    ve_gate_init_bias=-1.5,
    ve_gate_type="sigmoid2",
    ve_dualsurf=False,
    ve_complementary=True,
    lexmix_mode="none",
    use_smear=True,           # `<eos>`-isolated AnchorSmear on `x0`
    use_holo_dual=True,       # Zero-pad `(1536, 1536)` `40 = 5*8` `HoloDual` (`0.0, 0.50, 0.85, 0.96`, `-0.07366 BPB` `8/8`)
    use_hydra_source=False,   # Optional `{4,8,12}`-tap HydraMSConvSource alternative
    use_boundary_msar=False,  # Optional `K=12` MSAR-12 boundary trace
    use_x0_mlp_gate=True,     # Pre-SwiGLU scalar `x0_mlp_gate * x0` (`nanotb/438`, `-0.00663 BPB`), fused in `inkling_attnres_v2`
    x0_mlp_init=0.08,
    use_canon_d=True,         # Zero-extra-VRAM SM90 4-tap `Canon-D` residual conv on SwiGLU gate & up pre-softcap
    canon_d_gain=3.0,
    use_xsa_full=False,       # Disabled by default on 2-full-layer Wide-12L (`+0.0110` regression)
    attn_sub_scale=2.0,       # Per-channel FP32 `post_attn_scale` init (`2.0`)
    mlp_sub_scale=0.5,        # Per-channel FP32 `post_mlp_scale` init (`0.5`)
    learnable_sub_scale=True, # Per-channel FP32 `post_attn_scale`/`post_mlp_scale` vectors (`nanotb/426`, `nanotb/447`)
    use_split_band_attn=True,
    use_fourier_attn=True,    # Orthonormal DCT-II Split-Band Hopper FA3 (`near=64, nfreq=32`)
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    logit_softcap=False,
    logit_softcap_mode="asym23", # `"asym23"` or `"asym23_prebias"`
    use_logit_bias=True,      # Frozen repo-balanced `<tool_args>` LSE=0 log-marginal prior
    learnable_logit_bias=False,
    use_head_bias=False,      # Optional AdamW-trained `lm_head.bias` (`wd=0.02`) + `disp_mode`
    disp_mode="pos_excess",
    eps=1e-6,
)


def softcap_logits(
    z: torch.Tensor,
    logit_bias: torch.Tensor | None = None,
    prebias: bool = False,
) -> torch.Tensor:
    """Asymmetric sigmoid logit softcap in FP32 (`asym23` or `asym23_prebias`)."""
    zf = z.float()
    if prebias:
        if logit_bias is not None:
            zf = zf + logit_bias.float()
        return 23.0 * torch.sigmoid((zf + 5.0) * (1.0 / 7.5))
    out = 23.0 * torch.sigmoid((zf + 5.0) * (1.0 / 7.5))
    return (out + logit_bias.float()) if logit_bias is not None else out


# -------------------------------------------------------------------------------------- Lossless MacroTikTok BPE
class MacroTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: list | None = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.system_bodies = sorted(
            [(int(mid), str(body)) for mid, body in (system_bodies or [])],
            key=lambda x: -len(x[1]),
        )
        self._sys_body_to_id = {body: mid for mid, body in self.system_bodies}
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max((mid for mid, _ in self.system_bodies), default=0),
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="macro_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._sys_prefix_ids = (
            self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for mid, body in self.system_bodies:
            pb[mid] = body.encode("utf-8")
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
        if self._sys_body_to_id:
            bos = "<|begin_of_text|>"
            start = len(bos) if text.startswith(bos) else 0
            if text.startswith(SYSTEM_HEADER, start):
                off = start + len(SYSTEM_HEADER)
                end = text.find("<|eot_id|>", off, off + 32780)
                if end >= 0:
                    mid = self._sys_body_to_id.get(text[off:end])
                    if mid is not None:
                        pref = ([self.bos_id] if start else []) + self._sys_prefix_ids + [mid]
                        return pref, text[end:]
        return None, text

    def encode(self, text: str) -> list:
        if not self.system_bodies:
            return self._enc.encode(text, allowed_special="all")
        pref, rest = self._split_system(text)
        ids = self._enc.encode(rest, allowed_special="all")
        return (pref + ids) if pref is not None else ids

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        nt = max(1, int(num_threads))
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=nt, allowed_special="all")
        prefs = []
        rests = []
        for t in texts:
            p, r = self._split_system(t)
            prefs.append(p)
            rests.append(r)
        enc_rests = self._enc.encode_batch(rests, num_threads=nt, allowed_special="all")
        return [(p + ids) if p is not None else ids for p, ids in zip(prefs, enc_rests)]

    def decode(self, ids) -> str:
        pb = self.pb
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                return pb[int(ids[0])].decode("utf-8", errors="replace")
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
            "type": "macro_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        if self.system_bodies:
            payload["system_bodies"] = [
                [int(mid), base64.b64encode(body.encode("utf-8")).decode("ascii")]
                for mid, body in self.system_bodies
            ]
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
        system_bodies = [
            (int(mid), base64.b64decode(b64).decode("utf-8"))
            for mid, b64 in d.get("system_bodies", [])
        ]
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies=system_bodies,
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
    if not isinstance(tok, MacroTikTok):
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
    seen = set()
    for p in candidates:
        if p and p not in seen:
            seen.add(p)
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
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


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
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
    """Zero-GIL pure-NumPy causal document boundary builder."""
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
    n_floor: int = 8192,
    alpha: float = 0.1,
    sliding_window: int = 1024,
    rel_extent: int = 1024,
    need_bwd: bool = True,
    use_triton_bounds: bool = False,
    use_split_band_attn: bool = True,
    use_fourier_attn: bool = False,
):
    """Zero-sync linear-time document bounds, lag masks, and once-per-sequence Triton tile bounds."""
    dev = cu_seqlens.device
    if n_tokens == 0:
        z = torch.zeros(0, dtype=torch.int32, device=dev)
        zf = torch.zeros(0, dtype=torch.float32, device=dev)
        zm = torch.zeros(0, 1, dtype=torch.float32, device=dev)
        return z, z, zf, zm, zm, zm, None, None
    idx = torch.arange(n_tokens, device=dev, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg].contiguous()
        doc_end = cu_seqlens[seg + 1].contiguous()
        pos = idx - doc_start
    doc_start._split_band_pack = {}
    log_scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    if use_triton_bounds and _HAS_TRITON and (not use_fourier_attn):
        if use_split_band_attn:
            slide_bounds, full_bounds = precompute_split_band_bounds(
                doc_start, doc_end, n_tokens, int(sliding_window), int(rel_extent), need_bwd=need_bwd
            )
        else:
            slide_bounds, full_bounds = precompute_attn_bounds(
                doc_start, doc_end, n_tokens, int(sliding_window), need_bwd=need_bwd
            )
    else:
        slide_bounds = full_bounds = None
    return doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated)
# ==============================================================================
# Group D (`sr-54/d-inkling-static-sconv`) fused SM90 Triton + opaque custom-op 4-tap static short conv & unit-scale Canon conv
static_sconv = _fused_static_sconv
unit_sconv = _fused_unit_sconv
canond_swiglu = _fused_canond_swiglu

# Fused SM90 Triton `<eos>`-isolated `{4, 8, 12}`-tap multi-scale causal depthwise conv (`HydraMSConvSource`)
hydra_msconv = _fused_hydra_msconv

# Fused SM90 Triton `<eos>`-isolated `K=12` unit-anchor boundary depth source (`M1_boundary_msar12`, `sr-15@38be8e631`)
unit_msar_12tap = _fused_unit_msar_12tap

# Group D (`sr-71/d-inkling-sconv@b18446e6`) opaque custom-op dynamic short conv (prevents Inductor V-RMSNorm fusion explosion)
dynamic_sconv = _fused_dynamic_sconv


# ==============================================================================
# Exact Differentiable PyTorch Reference Attention (for CPU / parity verification)
# ==============================================================================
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
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
_BLOCK_AR = block_attn_res


def _act_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.bfloat16 if (x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else x.dtype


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


class _PackLinear2(torch.autograd.Function):
    """Forward-only `[w0; w1]` GEMM packing (64-row aligned `(wq, wrel)`, zero-alloc `addmm_` backward)."""

    @staticmethod
    def forward(ctx, h, w0, w1):
        buf = torch.cat((w0, w1))
        out = F.linear(h, buf)
        ctx.save_for_backward(h, w0, w1)
        return out.split((w0.size(0), w1.size(0)), dim=1)

    @staticmethod
    def backward(ctx, d0, d1):
        h, w0, w1 = ctx.saved_tensors
        d0, d1 = d0.contiguous(), d1.contiguous()
        dx = d0 @ w0
        dx.addmm_(d1, w1)
        return dx, d0.T @ h, d1.T @ h


class _PackLinear4(torch.autograd.Function):
    """Forward-only `[wq; wk; wv; wrel]` GEMM packing (`2432 = 38*64` on `D=1536`, `2240 = 35*64` on `D=1280`, zero-alloc `addmm_` backward)."""

    @staticmethod
    def forward(ctx, h, w0, w1, w2, w3):
        buf = torch.cat((w0, w1, w2, w3))
        out = F.linear(h, buf)
        ctx.save_for_backward(h, w0, w1, w2, w3)
        return out.split((w0.size(0), w1.size(0), w2.size(0), w3.size(0)), dim=1)

    @staticmethod
    def backward(ctx, d0, d1, d2, d3):
        h, w0, w1, w2, w3 = ctx.saved_tensors
        d0, d1, d2, d3 = d0.contiguous(), d1.contiguous(), d2.contiguous(), d3.contiguous()
        dx = d0 @ w0
        dx.addmm_(d1, w1)
        dx.addmm_(d2, w2)
        dx.addmm_(d3, w3)
        return dx, d0.T @ h, d1.T @ h, d2.T @ h, d3.T @ h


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
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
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
    ve_in_dim: int,
    ve_complementary: bool,
    eval_qkvr_w: torch.Tensor | None = None,
    eval_kv_sconv: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_dim = H * hd
    kv_dim = KV * hd
    rel_dim = H * d_rel

    if (q_in is k_in) and (q_in is v_in):
        sink_raw = F.linear(q_in, wsink.to(dt))
        if eval_qkvr_w is not None and not torch.is_grad_enabled():
            qkvr = F.linear(q_in, eval_qkvr_w.to(dt))
            if ve is None or ve_gb is None:
                q_raw, kv_raw, rel_raw = qkvr.split((q_dim, 2 * kv_dim, rel_dim), dim=1)
                kv_sc_w = eval_kv_sconv if eval_kv_sconv is not None else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
                k_conv_f, v_conv_f = static_sconv(kv_raw, kv_sc_w, same1, same2, same3).split((kv_dim, kv_dim), dim=1)
                k = l2_clip(k_conv_f.view(N, KV, hd), qk_clip)
                v = unweighted_rms_norm_f32(v_conv_f.view(N, KV, hd), eps).to(q_in.dtype)
            else:
                q_raw, k_raw, v_raw, rel_raw = qkvr.split((q_dim, kv_dim, kv_dim, rel_dim), dim=1)
                k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
                k = l2_clip(k_conv, qk_clip)
                if ve_gw is not None:
                    g_ve = 2.0 * torch.sigmoid(F.linear(v_in[:, :ve_in_dim].float(), ve_gw.float(), ve_gb.float()))
                else:
                    g_ve = torch.tanh(ve_gb.float()).unsqueeze(0)
                if ve_complementary:
                    v_raw = (
                        (2.0 - g_ve).unsqueeze(-1) * v_raw.view(N, KV, hd).float()
                        + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                    ).to(v_raw.dtype).view(N, kv_dim)
                else:
                    v_raw = (
                        v_raw.view(N, KV, hd).float() + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                    ).to(v_raw.dtype).view(N, kv_dim)
                v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
                v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)
        else:
            q_raw, k_raw, v_raw, rel_raw = _PackLinear4.apply(
                q_in, wq.to(dt), wk.to(dt), wv.to(dt), wrel.to(dt)
            )
            k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
            k = l2_clip(k_conv, qk_clip)
            if ve is not None and ve_gb is not None:
                if ve_gw is not None:
                    g_ve = 2.0 * torch.sigmoid(F.linear(v_in[:, :ve_in_dim].float(), ve_gw.float(), ve_gb.float()))
                else:
                    g_ve = torch.tanh(ve_gb.float()).unsqueeze(0)
                if ve_complementary:
                    v_raw = (
                        (2.0 - g_ve).unsqueeze(-1) * v_raw.view(N, KV, hd).float()
                        + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                    ).to(v_raw.dtype).view(N, kv_dim)
                else:
                    v_raw = (
                        v_raw.view(N, KV, hd).float() + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                    ).to(v_raw.dtype).view(N, kv_dim)
            v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
            v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)
    else:
        q_raw, rel_raw = _PackLinear2.apply(q_in, wq.to(dt), wrel.to(dt))
        sink_raw = F.linear(q_in, wsink.to(dt))
        k_raw = F.linear(k_in, wk.to(dt))
        k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
        k = l2_clip(k_conv, qk_clip)
        v_raw = F.linear(v_in, wv.to(dt))
        if ve is not None and ve_gb is not None:
            if ve_gw is not None:
                g_ve = 2.0 * torch.sigmoid(F.linear(v_in[:, :ve_in_dim].float(), ve_gw.float(), ve_gb.float()))
            else:
                g_ve = torch.tanh(ve_gb.float()).unsqueeze(0)
            if ve_complementary:
                v_raw = (
                    (2.0 - g_ve).unsqueeze(-1) * v_raw.view(N, KV, hd).float()
                    + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                ).to(v_raw.dtype).view(N, kv_dim)
            else:
                v_raw = (
                    v_raw.view(N, KV, hd).float() + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
                ).to(v_raw.dtype).view(N, kv_dim)
        v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)
    sinks = sink_raw.float()
    rel_states = scaled_l2_clip(rel_raw.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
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
    ve: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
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
    ve_in_dim: int,
    ve_complementary: bool,
    eval_qr_w: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_dim = H * hd
    rel_dim = H * d_rel
    if eval_qr_w is not None and not torch.is_grad_enabled():
        q_raw, rel_raw = F.linear(q_in, eval_qr_w.to(dt)).split((q_dim, rel_dim), dim=1)
    else:
        q_raw, rel_raw = _PackLinear2.apply(q_in, wq.to(dt), wrel.to(dt))
    sink_raw = F.linear(q_in, wsink.to(dt))
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve is not None and ve_gb is not None:
        if ve_gw is not None:
            g_ve = 2.0 * torch.sigmoid(F.linear(v_in[:, :ve_in_dim].float(), ve_gw.float(), ve_gb.float()))
        else:
            g_ve = torch.tanh(ve_gb.float()).unsqueeze(0)
        if ve_complementary:
            v_raw = (
                (2.0 - g_ve).unsqueeze(-1) * v_raw.view(N, KV, hd).float()
                + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
            ).to(v_raw.dtype).view(N, KV * hd)
        else:
            v_raw = (
                v_raw.view(N, KV, hd).float() + g_ve.unsqueeze(-1) * ve.view(N, KV, hd).float()
            ).to(v_raw.dtype).view(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = sink_raw.float()
    rel_states = (scaled_l2_clip(rel_raw.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    v_xsa: torch.Tensor | None,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    pa_scale_vec: torch.Tensor | None,
    sub_scale: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if v_xsa is not None:
        G = H // KV
        y_f = attn_out.view(N, KV, G, hd).float()
        v_f = v_xsa.view(N, KV, 1, hd).float()
        proj = (y_f * v_f).sum(dim=-1, keepdim=True) / (v_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        y_flat = (y_f - proj * v_f).reshape(N, H * hd)
    else:
        y_flat = attn_out.reshape(N, -1).float()
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (y_flat * gate).to(q_in.dtype)
    proj_out = F.linear(gated, wo.to(dt))
    out_f32 = static_sconv(proj_out, pa_sconv_w, same1, same2, same3).float()
    if pa_scale_vec is not None:
        return out_f32 * pa_scale_vec.float()
    return (out_f32 * sub_scale) if sub_scale != 1.0 else out_f32


class _GateUp(torch.autograd.Function):
    """Forward-only `[wg; wu]` GEMM packing (`sr-54/d-inkling-sublayers@2cc1b429`, zero-alloc `addmm_` VJP)."""

    @staticmethod
    def forward(ctx, h, wg, wu):
        buf = torch.cat((wg, wu))
        gu = F.linear(h, buf)
        ctx.save_for_backward(h, wg, wu)
        return gu.split((wg.size(0), wu.size(0)), dim=1)

    @staticmethod
    def backward(ctx, dg, du):
        h, wg, wu = ctx.saved_tensors
        dg, du = dg.contiguous(), du.contiguous()
        dx = du @ wu
        dx.addmm_(dg, wg)
        return dx, dg.T @ h, du.T @ h


def _mlp_and_sconv(
    h_normed: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    cd_gate_w: torch.Tensor | None,
    cd_up_w: torch.Tensor | None,
    cd_gain: float,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale_vec: torch.Tensor | None,
    sub_scale: float,
    eval_gu_w: torch.Tensor | None = None,
):
    dt = _act_dtype(h_normed)
    h = h_normed if h_normed.dtype == dt else h_normed.to(dt)
    if eval_gu_w is not None and not torch.is_grad_enabled():
        gate_raw, up_raw = F.linear(h, eval_gu_w.to(dt)).split((wg.size(0), wu.size(0)), dim=1)
    else:
        gate_raw, up_raw = _GateUp.apply(h, wg.to(dt), wu.to(dt))
    if cd_gate_w is not None and cd_up_w is not None:
        act = canond_swiglu(
            gate_raw, up_raw, cd_gate_w * cd_gain, cd_up_w * cd_gain, doc_start, gate_cap=gate_cap, up_cap=up_cap
        )
    else:
        gate = gate_raw.float()
        up = up_raw.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    out_f32 = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale_vec is not None:
        return out_f32 * pm_scale_vec.float()
    return (out_f32 * sub_scale) if sub_scale != 1.0 else out_f32


def _hydra_post_fn(cat_f32: torch.Tensor, proj_w: torch.Tensor, eps: float, act_dt: torch.dtype) -> torch.Tensor:
    cat_norm = unweighted_rms_norm_bf16(cat_f32, eps, out_dtype=act_dt)
    mem = F.linear(cat_norm, proj_w.to(act_dt))
    return unweighted_rms_norm_bf16(mem, eps, out_dtype=act_dt)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_HYDRA_POST = _hydra_post_fn


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; Triton attention & Block AttnRes run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_POST = torch.compile(_hydra_post_fn, **kw)


def uncompile_blocks():
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _HYDRA_POST = _hydra_post_fn


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily route block pre/post helpers to eager functions while preserving warm Inductor caches."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST)
    uncompile_blocks()
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_POST = saved


class HydraMSConvSource(nn.Module):
    """`<eos>`-isolated `{4, 8, 12}`-tap multi-scale causal depthwise conv on `x0` -> `BlockAttnRes` depth source."""

    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        # Keep parameters in FP32 so `GenericZeRO1MuonH` zero-copy flat AdamW buffer (`wd=0.0`) works directly!
        self.taps24 = nn.Parameter(torch.zeros((24, 1, width), dtype=torch.float32))
        self.proj = nn.Linear(width * 3, width, bias=False, dtype=torch.float32)

    def forward(self, x0: torch.Tensor, doc_start: torch.Tensor, act_dt: torch.dtype) -> torch.Tensor:
        cat_f32 = hydra_msconv(x0, self.taps24, doc_start)
        return _HYDRA_POST(cat_f32, self.proj.weight, self.eps, act_dt)


def parse_ve_layer_map(ve_layers_spec, n_layers: int) -> dict[int, int]:
    """Parse comma-separated `ve_layers` (e.g. `"2,4,5,8,11"`) -> `{layer_idx: ve_table_idx}`."""
    if not ve_layers_spec:
        return {}
    if isinstance(ve_layers_spec, (list, tuple)):
        raw = [int(x) for x in ve_layers_spec]
    else:
        s = str(ve_layers_spec).strip()
        if not s or s.lower() in ("none", "off", "-1"):
            return {}
        raw = [int(tok.strip()) for tok in s.split(",") if tok.strip()]
    out = {}
    for l_idx in raw:
        if 0 <= l_idx < n_layers and l_idx not in out:
            out[l_idx] = len(out)
    return out


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int, ve_idx: int = -1):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        d_rel, rel_ext, sconv = int(c["d_rel"]), int(c["rel_extent"]), int(c["sconv_kernel_size"])
        self.layer_idx = int(layer_idx)
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_off = int(c.get("full_attn_offset", full_every - 1)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_off)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        bsz_ar = int(c["n_layers_per_attn_res_block"])
        self.is_block_boundary = (layer_idx % bsz_ar == 0)
        self.is_block_exit = ((layer_idx + 1) % bsz_ar == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", False))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = rel_ext
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])
        self.use_split_band_attn = bool(c.get("use_split_band_attn", True))
        self.use_fourier_attn = bool(c.get("use_fourier_attn", False))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.ve_complementary = bool(c.get("ve_complementary", False))
        self.ve_gate_type = str(c.get("ve_gate_type", "sigmoid2")).lower()
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.attn_sub_scale = float(c.get("attn_sub_scale", 1.0))
        self.mlp_sub_scale = float(c.get("mlp_sub_scale", 1.0))
        self.learnable_sub_scale = bool(c.get("learnable_sub_scale", True))
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)

        if self.use_holo_dual:
            # 4 x `(D, D)` in `layers[0]` -> `(1536, 1536)` NorMuonH bucket `40 = 5 * 8` (`0` pad slots!)
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        lexmix_mode = str(c.get("lexmix_mode", "none")).lower()
        self.has_lexmix = (
            (lexmix_mode in ("boundary8", "block_exit") and self.is_block_exit)
            or (lexmix_mode == "every3" and ((layer_idx + 1) % 3 == 0))
            or (lexmix_mode == "b3" and ((layer_idx % 3 == 0) or self.is_block_exit))
            or (lexmix_mode == "b8" and ((layer_idx % 3 in (0, 2)) or self.is_block_exit))
            or (lexmix_mode == "every2" and ((layer_idx + 1) % 2 == 0))
            or (lexmix_mode in ("all", "all24"))
        )
        self.ve_idx = int(ve_idx)
        if self.has_lexmix or self.ve_idx >= 0:
            self.ve_in_dim = min(32, D)
            n_gate_passes = max(1, int(c["loop_num_passes"])) if self.is_loop_layer else 1
            self.n_gate_passes = n_gate_passes
            if self.ve_gate_type == "scalar_tanh":
                self.register_parameter("ve_gate_w", None)
            else:
                # 3-D `[n_gate_passes, KV, ve_in_dim]` + `"ve_gate"` name -> routed to FP32 AdamW (`wd=0.0`), never NorMuonH!
                self.ve_gate_w = nn.Parameter(torch.zeros((n_gate_passes, KV, self.ve_in_dim), dtype=torch.float32))
            self.ve_gate_b = nn.Parameter(
                torch.full((n_gate_passes, KV), float(c.get("ve_gate_init_bias", 0.0)), dtype=torch.float32)
            )
            if self.has_lexmix:
                # 2-D `layers.*.lexmix_projs.*.weight` `[KV*hd, D]` -> routed to NorMuonH `(D, KV*hd)` sphere bucket!
                self.lexmix_projs = nn.ModuleList([nn.Linear(D, KV * hd, bias=False) for _ in range(n_gate_passes)])
            else:
                self.lexmix_projs = None
        else:
            self.ve_in_dim = 0
            self.n_gate_passes = 0
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)
            self.lexmix_projs = None

        if layer_idx > 0 or bool(c.get("use_hydra_source", False)):
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros((3, 1, D), dtype=torch.float32))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.use_x0_mlp_gate = bool(c.get("use_x0_mlp_gate", False))
        self.x0_mlp_init = float(c.get("x0_mlp_init", 0.08))
        if self.use_x0_mlp_gate:
            self.x0_mlp_gate = nn.Parameter(torch.full((1,), self.x0_mlp_init, dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gate", None)

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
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
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.learnable_sub_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.attn_sub_scale, dtype=torch.float32))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.mlp_sub_scale, dtype=torch.float32))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.canon_d_gain = float(c.get("canon_d_gain", 3.0))
        if self.use_canon_d:
            self.canon_d_gate = nn.Parameter(torch.zeros((sconv, 1, I), dtype=torch.float32))
            self.canon_d_up = nn.Parameter(torch.zeros((sconv, 1, I), dtype=torch.float32))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)
        msar_every = int(c.get("msar_every", 0))
        has_msar_here = ((layer_idx % msar_every) == 0) if msar_every > 0 else self.is_block_boundary
        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary and has_msar_here
        # Cap total BlockAttnRes depth sources at <= 7 (`MAX_FUSED_BLOCKS = 7`, 1-pass `inkling_attnres_v2`) if HoloDual + MSAR combine
        self.msar_dual = self.use_boundary_msar and not (bool(c.get("use_holo_dual", False)) and layer_idx >= 9)
        if self.msar_dual:
            self.msar_w12 = nn.Parameter(torch.zeros((12, 1, D), dtype=torch.float32))
        else:
            self.register_parameter("msar_w12", None)

        self.__dict__["_eval_qkvr_w"] = None
        self.__dict__["_eval_kv_sconv"] = None
        self.__dict__["_eval_qr_w"] = None
        self.__dict__["_eval_gu_w"] = None
        self.__dict__["_eval_holo_w"] = None

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.k_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.v_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)
            self.mlp_msg_gate = MessageGate(D, int(c["loop_gate_rank"]), self.eps)

    def _pre_attn(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        qm,
        km,
        vm,
        log_scale: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        ve: torch.Tensor | None,
        pass_idx: int,
    ):
        dtype = hidden_states.dtype
        if ve is not None and self.ve_gate_b is not None:
            gp = min(int(pass_idx), self.n_gate_passes - 1)
            ve_gw = self.ve_gate_w[gp] if self.ve_gate_w is not None else None
            ve_gb = self.ve_gate_b[gp]
        else:
            ve_gw = ve_gb = None

        if self.is_sliding:
            if qm is None:
                q_in = k_in = v_in = block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, out_dtype=dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                q_in = rms_norm_bf16(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps, out_dtype=dtype)
                k_in = rms_norm_bf16(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps, out_dtype=dtype)
                v_in = rms_norm_bf16(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps, out_dtype=dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                ve, ve_gw, ve_gb,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.ve_in_dim, self.ve_complementary,
                self.__dict__.get("_eval_qkvr_w"),
                self.__dict__.get("_eval_kv_sconv"),
            )
        else:
            if qm is None:
                q_in, k_in, v_in = block_attn_res_rms_norm_3way(
                    normed_blocks,
                    hidden_states,
                    self.attn_res_query,
                    self.q_input_layernorm,
                    self.k_input_layernorm,
                    self.v_input_layernorm,
                    self.eps,
                    out_dtype=dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
                q_in = rms_norm_bf16(qh, self.q_input_layernorm, self.eps, out_dtype=dtype)
                k_in = rms_norm_bf16(kh, self.k_input_layernorm, self.eps, out_dtype=dtype)
                v_in = rms_norm_bf16(vh, self.v_input_layernorm, self.eps, out_dtype=dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                ve, ve_gw, ve_gb,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.ve_in_dim, self.ve_complementary,
                self.__dict__.get("_eval_qr_w"),
            )
        return q_in, q, k, v, rel_states, sinks

    def _run_attn(self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, slide_bounds, full_bounds):
        if self.use_fourier_attn:
            return inkling_attn_fourier(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                near_win=self.fourier_rel_near, nfreq=self.fourier_rel_freqs,
            )
        use_triton_attn = _HAS_TRITON and (q.is_cuda or os.environ.get("NANOTB_CPU_TRITON_ATTN") == "1")
        if use_triton_attn or (self.use_split_band_attn and q.shape[0] > 2048):
            attn_fn = inkling_split_band_attn if self.use_split_band_attn else inkling_attn_fused
            return attn_fn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                bounds=(slide_bounds if self.is_sliding else full_bounds),
            )
        return inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post_attn(
        self,
        attn_out: torch.Tensor,
        v_xsa: torch.Tensor | None,
        q_in: torch.Tensor,
        block_residual: torch.Tensor,
        normed_blocks: list,
        mm,
        doc_start: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        x0_mlp: torch.Tensor | None = None,
    ):
        dtype = block_residual.dtype
        a_f32 = _ATTN_POST(
            attn_out, v_xsa, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
            self.H, self.KV, self.hd, self.post_attn_scale, self.attn_sub_scale,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_bf16(block_residual, self.eps, out_dtype=dtype)
            if self.msar_dual and self.msar_w12 is not None:
                u_msar = unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = unweighted_rms_norm_bf16(u_msar, self.eps, out_dtype=dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
                nbr_out = (normed_br, normed_br_msar)
            else:
                mlp_blocks = [*normed_blocks, normed_br]
                nbr_out = normed_br
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            nbr_out = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        x0_src = x0_mlp if (self.x0_mlp_gate is not None and x0_mlp is not None) else None
        if mm is None:
            m_norm = block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps,
                out_dtype=dtype, x0=x0_src, x0_gate=self.x0_mlp_gate,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps, x0=x0_src, x0_gate=self.x0_mlp_gate)
            m_in = self.mlp_msg_gate(m_in, mm)
            m_norm = rms_norm_bf16(m_in, self.post_attention_layernorm, self.eps, out_dtype=dtype)
        m_f32 = _MLP_POST(
            m_norm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, self.canon_d_gate, self.canon_d_up, self.canon_d_gain,
            doc_start, same1, same2, same3, self.gate_cap, self.up_cap,
            self.post_mlp_scale, self.mlp_sub_scale,
            self.__dict__.get("_eval_gu_w"),
        )
        return (residual + m_f32).to(dtype), nbr_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        ve: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds, x0_mlp = meta
        qm, km, vm, mm = (None, None, None, None) if messages is None else messages
        q_in, q, k, v, rel_states, sinks = self._pre_attn(
            hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3, ve, pass_idx
        )
        attn_out = self._run_attn(q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, slide_bounds, full_bounds)
        v_xsa = v if self.use_xsa else None
        return self._post_attn(
            attn_out, v_xsa, q_in, hidden_states, normed_blocks, mm, doc_start, same1, same2, same3, x0_mlp
        )

    def split_checkpoint_forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        ve: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        """`sr-71/d-inkling-ckpt` (`nanotb/311`): checkpoints `_pre_attn` and `_post_attn` while keeping `_run_attn`
        saved tensors (`42 -> 24` attention forwards/step, `1.066x` faster, `0.0` bitwise diff).
        """
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds, x0_mlp = meta
        qm, km, vm, mm = (None, None, None, None) if messages is None else messages
        q_in, q, k, v, rel_states, sinks = _CKPT_FN(
            self._pre_attn, hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3, ve, pass_idx
        )
        attn_out = self._run_attn(q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, slide_bounds, full_bounds)
        v_xsa = v if self.use_xsa else None
        return _CKPT_FN(
            self._post_attn, attn_out, v_xsa, q_in, hidden_states, normed_blocks, mm, doc_start, same1, same2, same3, x0_mlp
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if int(self.c["loop_num_passes"]) > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
            assert 0 < int(self.c["loop_start"]) <= int(self.c["loop_end"]) <= int(self.c["layers"])
        else:
            L_cfg = int(self.c["layers"])
            self.c["loop_start"] = max(0, min(int(self.c["loop_start"]), L_cfg))
            self.c["loop_end"] = max(int(self.c["loop_start"]), min(int(self.c["loop_end"]), L_cfg))
        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        n_layers = int(self.c["layers"])
        has_loop = int(self.c["loop_num_passes"]) > 1
        num_loop = max(0, int(self.c["loop_end"]) - int(self.c["loop_start"])) if has_loop else 0

        self.ve_layer_map = parse_ve_layer_map(self.c.get("ve_layers", ""), n_layers)
        num_ve = len(self.ve_layer_map)
        self.c["num_ve_tables"] = num_ve
        self.embed_gain = float(self.c.get("embed_gain", 1.0))

        # Keep `embed` & `ve_embeds` in FP32 so `GenericZeRO1MuonH` zero-copy flat AdamW buffer works directly!
        self.embed = nn.Embedding(V, D, dtype=torch.float32)
        if num_ve > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd, dtype=torch.float32) for _ in range(num_ve)])
        else:
            self.ve_embeds = None

        self.embed_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros((1, D), dtype=torch.float32))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.use_hydra_source = bool(self.c.get("use_hydra_source", False))
        if self.use_hydra_source:
            self.hydra_source = HydraMSConvSource(D, eps=float(self.c["eps"]))
        else:
            self.hydra_source = None
        self.layers = nn.ModuleList([Block(self.c, i, ve_idx=self.ve_layer_map.get(i, -1)) for i in range(n_layers)])
        if num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D, dtype=torch.float32))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.lm_head = nn.Linear(D, V, bias=bool(self.c.get("use_head_bias", False)))
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.disp_mode = str(self.c.get("disp_mode", "pos_excess"))

        if bool(self.c.get("learnable_logit_bias", False)):
            self.c["use_logit_bias"] = True
            self.logit_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        elif bool(self.c.get("use_logit_bias", False)):
            self.register_buffer("logit_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("logit_bias", None, persistent=False)

        if bool(self.c.get("use_post_id_tau", False)):
            self.register_buffer("post_id_inv_tau", torch.ones(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("post_id_inv_tau", None, persistent=False)

        # Non-persistent DualSurface & dispersion-gate buffers (`persistent=False`, folded before save)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)

    def effective_logit_bias(self) -> torch.Tensor | None:
        b = self.lm_head.bias
        hp = self.logit_bias
        if b is None:
            return hp if (hp is not None and hp.numel() > 0) else None
        g = self.disp_gate
        if g is None or g.numel() == 0:
            b_eff = b
        else:
            b_med = b.detach().median()
            diff = b - b_med
            if self.disp_mode == "full_center":
                b_eff = b_med + g * diff
            else:
                b_eff = b_med + g * torch.clamp(diff, min=0.0) + torch.clamp(diff, max=0.0)
        if hp is not None and hp.numel() > 0:
            return b_eff.float() + hp.float()
        return b_eff

    @torch.no_grad()
    def set_logit_bias(self, bias_vec: torch.Tensor):
        v = bias_vec.detach().to(device=self.lm_head.weight.device, dtype=torch.float32)
        if self.lm_head.bias is not None and not bool(self.c.get("use_logit_bias", False)):
            self.lm_head.bias.copy_(v)
        elif self.logit_bias is not None and self.logit_bias.shape == v.shape:
            self.logit_bias.copy_(v)
        else:
            self.c["use_logit_bias"] = True
            if bool(self.c.get("learnable_logit_bias", False)):
                self.logit_bias = nn.Parameter(v.clone())
            else:
                self.register_buffer("logit_bias", v.clone(), persistent=True)

    @torch.no_grad()
    def set_post_id_inv_tau(self, inv_tau_vec: torch.Tensor):
        v = inv_tau_vec.detach().to(device=self.lm_head.weight.device, dtype=torch.float32)
        self.c["use_post_id_tau"] = True
        if self.post_id_inv_tau is not None and self.post_id_inv_tau.shape == v.shape:
            self.post_id_inv_tau.copy_(v)
        else:
            self.register_buffer("post_id_inv_tau", v.clone(), persistent=True)

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        emb_std_cfg = float(self.c.get("embed_init_std", 0.0))
        if emb_std_cfg > 0.0:
            emb_std = emb_std_cfg
        elif bool(self.c.get("emb_sqrtD", True)):
            emb_std = 1.0 / math.sqrt(float(D))
        else:
            emb_std = 1.0 / float(D)
        ve_bias = float(self.c.get("ve_gate_init_bias", 0.0))

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z * emb_std)
        self.lm_head.weight.copy_((z / math.sqrt(float(D))).to(self.lm_head.weight.dtype))
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()

        self.embed_norm.fill_(1.0)
        if self.use_smear and self.smear_proj is not None and self.smear_bias is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.logit_bias is not None:
            self.logit_bias.zero_()

        o_init_sc = float(self.c.get("o_proj_init_scale", 1.0))
        d_init_sc = float(self.c.get("down_proj_init_scale", 1.0))
        for blk in self.layers:
            lex_set = set(blk.lexmix_projs) if blk.lexmix_projs is not None else set()
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m not in lex_set) and (m not in holo_set):
                    m.weight.copy_((tn(m.weight.shape) / math.sqrt(float(m.weight.shape[1]))).to(m.weight.dtype))
            if o_init_sc != 1.0:
                blk.o_proj.weight.mul_(o_init_sc)
            if d_init_sc != 1.0:
                blk.down_proj.weight.mul_(d_init_sc)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.fill_(blk.x0_mlp_init)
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
            if blk.post_attn_scale is not None and blk.post_mlp_scale is not None:
                blk.post_attn_scale.fill_(blk.attn_sub_scale)
                blk.post_mlp_scale.fill_(blk.mlp_sub_scale)
            if blk.canon_d_gate is not None and blk.canon_d_up is not None:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, blk.msar_w12.shape[0]):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.ve_gate_b is not None:
                if blk.ve_gate_w is not None:
                    blk.ve_gate_w.zero_()
                blk.ve_gate_b.fill_(ve_bias)
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    ht = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_((ht.to(dev) / math.sqrt(4.0 * float(hm.weight.shape[1]))).to(hm.weight.dtype))

        # Draw `indep_head`, `lexmix_projs`, `ve_embeds`, & `hydra_source` AFTER `embed`/`layers` so trunk RNG stays 100% identical!
        if bool(self.c.get("indep_head", True)):
            z_head = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_((z_head / math.sqrt(float(D))).to(self.lm_head.weight.dtype))
        for blk in self.layers:
            if blk.lexmix_projs is not None:
                for lp in blk.lexmix_projs:
                    lp.weight.copy_((tn(lp.weight.shape) / math.sqrt(float(lp.weight.shape[1]))).to(lp.weight.dtype))
        if self.ve_embeds is not None:
            ve_sc = float(self.c.get("ve_init_scale", 0.0))
            if ve_sc == 0.0:
                for ve_tab in self.ve_embeds:
                    ve_tab.weight.zero_()
            else:
                ve_std = ve_sc / math.sqrt(float(D))
                for ve_tab in self.ve_embeds:
                    ve_tab.weight.copy_(tn(ve_tab.weight.shape) * ve_std)
        if self.hydra_source is not None:
            self.hydra_source.taps24.copy_(tn(self.hydra_source.taps24.shape) * sconv_std)
            self.hydra_source.proj.weight.copy_(
                (tn(self.hydra_source.proj.weight.shape) / math.sqrt(float(3 * D))).to(self.hydra_source.proj.weight.dtype)
            )

    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.0, max_bias: float = 0.5, use_ddp: bool = False, return_stats: bool = False):
        return 1.0, 1.0

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        ve_emb = sum(p.numel() for p in self.ve_embeds.parameters()) if self.ve_embeds is not None else 0
        lexmix_p = sum(
            p.numel()
            for blk in self.layers
            if blk.lexmix_projs is not None
            for p in blk.lexmix_projs.parameters()
        )
        head = self.lm_head.weight.numel()
        non_emb = total - emb - ve_emb - head
        loop_s, loop_e, n_passes = int(self.c["loop_start"]), int(self.c["loop_end"]), int(self.c["loop_num_passes"])
        if n_passes > 1 and self.message_queries is not None:
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_num = self.message_queries.numel()
            logical_non_emb = (non_emb - msg_gate_params - mq_num) + max(0, n_passes - 1) * (loop_layer_params + mq_num)
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb + ve_emb,
            ve_params=ve_emb,
            ve_embed_params=ve_emb,
            lexmix_params=lexmix_p,
            lm_head_params=head,
            embed_plus_head_params=emb + ve_emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
            logical_stored_non_embed=logical_non_emb,
            logical_active_non_embed=logical_non_emb,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        collect_moe_counts: bool = False,
    ) -> torch.Tensor:
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (or fp32 on CPU)."""
        n_tok = ids.numel()
        act_dt = torch.bfloat16 if (ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else torch.float32
        if n_tok == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=act_dt, device=ids.device)
        n_passes = int(self.c.get("eval_num_passes", self.c["loop_num_passes"])) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        use_grad = torch.is_grad_enabled()
        use_triton_bounds = _HAS_TRITON and (ids.is_cuda or os.environ.get("NANOTB_CPU_TRITON_ATTN") == "1")
        doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds = build_doc_meta(
            cu_seqlens,
            n_tok,
            int(self.c["log_scaling_n_floor"]),
            float(self.c["log_scaling_alpha"]),
            sliding_window=int(self.c["sliding_window_size"]),
            rel_extent=int(self.c["rel_extent"]),
            need_bwd=use_grad,
            use_triton_bounds=use_triton_bounds,
            use_split_band_attn=bool(self.c.get("use_split_band_attn", True)),
            use_fourier_attn=bool(self.c.get("use_fourier_attn", False)),
        )
        meta_base = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.embed_gain != 1.0:
            x_emb = x_emb * self.embed_gain
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)

        hidden_states = rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=act_dt)
        if self.use_smear and self.smear_proj is not None and self.smear_bias is not None and n_tok > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.to(act_dt)).float() + self.smear_bias.float()
            )
            prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)

        # `x0` is DualSurface-tied + <eos>-isolated AnchorSmear-enriched: feeds `x0_mlp_gate`, `HoloDual`, & `LexMix`!
        x0 = hidden_states
        x0_mlp = x0 if any(blk.x0_mlp_gate is not None for blk in self.layers) else None
        meta = (*meta_base, x0_mlp)

        if self.ve_embeds is not None:
            if bool(self.c.get("ve_dualsurf", False)) and self.surface_rows is not None and self.surface_rows.numel() > 0:
                ve_cache = [LEX.embed(ids, ve_tab.weight, self.surface_rows).to(act_dt) for ve_tab in self.ve_embeds]
            else:
                ve_cache = [ve_tab(ids).to(act_dt) for ve_tab in self.ve_embeds]
        else:
            ve_cache = None

        def _visit_ve(blk: Block, p_idx: int):
            if blk.lexmix_projs is not None:
                gp = min(int(p_idx), len(blk.lexmix_projs) - 1)
                return F.linear(x0, blk.lexmix_projs[gp].weight.to(act_dt))
            if ve_cache is not None and blk.ve_idx >= 0:
                return ve_cache[blk.ve_idx]
            return None

        normed_blocks: list = []
        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            eval_hw = b0.__dict__.get("_eval_holo_w")
            if eval_hw is not None and not torch.is_grad_enabled():
                w_holo = eval_hw.to(in_dt)
            else:
                w_holo = torch.cat([hm.weight.to(in_dt) for hm in b0.holo_projs], dim=1)
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(act_dt)
            normed_blocks.append(unweighted_rms_norm_bf16(hp, eps, out_dtype=act_dt))
        if self.hydra_source is not None:
            normed_blocks.append(self.hydra_source(x0, doc_start, act_dt))

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        for blk in self.layers[:loop_start]:
            ve_l = _visit_ve(blk, 0)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve=ve_l, pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = use_grad and bool(self.c.get("checkpoint_loop", True))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_checkpoint_loop", True))
        unckpt_full = bool(self.c.get("unckpt_full_loop", False))

        for blk in self.layers[loop_start:loop_end]:
            ve_l = _visit_ve(blk, 0)
            if use_split_ckpt:
                new_h, nbr = blk.split_checkpoint_forward(hidden_states, normed_blocks, None, meta, ve=ve_l, pass_idx=0)
            elif use_ckpt and (blk.is_sliding or not unckpt_full):
                new_h, nbr = _CKPT_FN(blk, hidden_states, normed_blocks, None, meta, ve_l, 0)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve=ve_l, pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        loop_entry_skip = (2 if self.layers[loop_start].msar_dual else 1) if loop_start < len(self.layers) else 1
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + loop_entry_skip :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                ve_l = _visit_ve(blk, p_idx)
                if use_split_ckpt:
                    new_h, nbr = blk.split_checkpoint_forward(hidden_states, normed_blocks, msgs_i, meta, ve=ve_l, pass_idx=p_idx)
                elif use_ckpt and (blk.is_sliding or not unckpt_full):
                    new_h, nbr = _CKPT_FN(blk, hidden_states, normed_blocks, msgs_i, meta, ve_l, p_idx)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve=ve_l, pass_idx=p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            ve_l = _visit_ve(blk, 0)
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve=ve_l, pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        return block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dtype=act_dt
        )

    def train(self, mode: bool = True):
        if mode:
            self.clear_eval_pack_()
        return super().train(mode)

    @torch.no_grad()
    def clear_eval_pack_(self):
        for blk in self.layers:
            blk.__dict__["_eval_qkvr_w"] = None
            blk.__dict__["_eval_kv_sconv"] = None
            blk.__dict__["_eval_qr_w"] = None
            blk.__dict__["_eval_gu_w"] = None
            blk.__dict__["_eval_holo_w"] = None

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Precast pure-BF16 Linear weights & prepack 64-row-aligned WGMMA QKVR/QR/GateUp/Holo + KV-sconv buffers for `nanotb.score`."""
        keep_fp32 = {self.lm_head} | {blk.rel_proj for blk in self.layers}
        for sub in self.modules():
            if isinstance(sub, nn.Linear) and sub not in keep_fp32:
                sub.weight = nn.Parameter(sub.weight.to(torch.bfloat16).contiguous(), requires_grad=False)
        for blk in self.layers:
            if blk.is_sliding:
                blk.__dict__["_eval_qkvr_w"] = torch.cat(
                    (
                        blk.q_proj.weight.to(torch.bfloat16),
                        blk.k_proj.weight.to(torch.bfloat16),
                        blk.v_proj.weight.to(torch.bfloat16),
                        blk.rel_linear.weight.to(torch.bfloat16),
                    ),
                    dim=0,
                ).contiguous()
                blk.__dict__["_eval_kv_sconv"] = torch.cat((blk.k_sconv, blk.v_sconv), dim=-1).contiguous()
                blk.__dict__["_eval_qr_w"] = None
            else:
                blk.__dict__["_eval_qkvr_w"] = None
                blk.__dict__["_eval_kv_sconv"] = None
                blk.__dict__["_eval_qr_w"] = torch.cat(
                    (
                        blk.q_proj.weight.to(torch.bfloat16),
                        blk.rel_linear.weight.to(torch.bfloat16),
                    ),
                    dim=0,
                ).contiguous()
            blk.__dict__["_eval_gu_w"] = torch.cat(
                (blk.gate_proj.weight.to(torch.bfloat16), blk.up_proj.weight.to(torch.bfloat16)), dim=0
            ).contiguous()
            if blk.holo_projs is not None:
                blk.__dict__["_eval_holo_w"] = torch.cat(
                    [hm.weight.to(torch.bfloat16) for hm in blk.holo_projs], dim=1
                ).contiguous()
            else:
                blk.__dict__["_eval_holo_w"] = None

    @torch.no_grad()
    def fold_dualsurf_(self):
        """Fold live `DualSurface` morphological channels & `disp_gate` into `embed`, `ve_embeds`, and `lm_head`."""
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            if self.ve_embeds is not None and bool(self.c.get("ve_dualsurf", False)):
                for ve_tab in self.ve_embeds:
                    LEX.fold_surface_rows_(ve_tab.weight, self.surface_rows)
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
        if self.lm_head.bias is not None and self.disp_gate is not None and self.disp_gate.numel() > 0:
            b = self.lm_head.bias.detach().float()
            g = self.disp_gate.detach().to(device=b.device, dtype=torch.float32)
            b_med = b.median()
            diff = b - b_med
            if self.disp_mode == "full_center":
                b_clamped = b_med + g * diff
            else:
                b_clamped = b_med + g * torch.clamp(diff, min=0.0) + torch.clamp(diff, max=0.0)
            self.lm_head.bias.copy_(b_clamped.to(self.lm_head.bias.dtype))
        self.disp_gate = None
        self.surface_rows = None
        self.head_surface_rows = None

    def forward(self, ids_2d: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        B, T = ids_2d.shape
        ids_flat = ids_2d.reshape(-1)
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        h = self.hidden(ids_flat, cu, mx, num_passes=num_passes)
        w = self.lm_head.weight
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            w = LEX.compose_vocab(w, self.head_surface_rows)
        prebias = str(self.c.get("logit_softcap_mode", "asym23")).lower() == "asym23_prebias"
        rs = (
            self.post_id_inv_tau.index_select(0, ids_flat)
            if (self.post_id_inv_tau is not None and self.post_id_inv_tau.numel() > 0)
            else None
        )
        return score_head(
            h,
            w,
            chunk=4096,
            softcap=bool(self.c.get("logit_softcap", False)),
            logit_bias=self.effective_logit_bias(),
            softcap_prebias=prebias,
            row_scale=rs,
        ).view(B, T, -1)


Inkling2MoE = Inkling2Mini


# ==============================================================================
# Spec 8.2 Inference Wrapper & Fast Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Stateless strictly-causal Spec 8.2 model object (`test_time_adaptation=False`)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.context = int(context)
        self.num_passes = num_passes
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.logit_softcap = bool(model.c.get("logit_softcap", False))
        self.softcap_prebias = str(model.c.get("logit_softcap_mode", "asym23")).lower() == "asym23_prebias"
        self.test_time_adaptation = False
        self._is_custom = isinstance(tok, MacroTikTok)
        w_dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._W_head = model.lm_head.weight.detach().to(device=self.device, dtype=w_dt).contiguous()
        self._W_head_t = self._W_head.t()
        eff_b = model.effective_logit_bias()
        self._logit_bias = (
            eff_b.detach().to(device=self.device, dtype=torch.float32).contiguous()
            if eff_b is not None
            else None
        )
        pit = model.post_id_inv_tau
        self._post_id_inv_tau = (
            pit.detach().to(device=self.device, dtype=torch.float32).contiguous()
            if (pit is not None and pit.numel() > 0)
            else None
        )

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            out_dt = torch.float32 if (self.logit_softcap or self._logit_bias is not None or self._post_id_inv_tau is not None or self.device.type != "cuda") else torch.bfloat16
            return torch.empty((B, T, self._W_head.shape[0]), dtype=out_dt, device=self.device)
        ids_flat = ids.reshape(-1)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        rs = self._post_id_inv_tau.index_select(0, ids_flat) if self._post_id_inv_tau is not None else None
        return score_head(
            h,
            self._W_head,
            chunk=4096,
            softcap=self.logit_softcap,
            weight_t=self._W_head_t,
            logit_bias=self._logit_bias,
            softcap_prebias=self.softcap_prebias,
            row_scale=rs,
        ).view(B, T, -1)


def load(out_dir: str, device, num_passes: int | None = None):
    """Required Spec 8.2 loader (`load(out_dir, device)`), Inductor-free with fast `meta`-device construction."""
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = MacroTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    model.load_state_dict(sd, assign=True, strict=True)
    # Re-initialize non-persistent DualSurface buffers as None on target device (already folded into saved weights!)
    model.surface_rows = None
    model.head_surface_rows = None
    if dev.type == "cuda":
        model.precast_eval_bf16_()
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
