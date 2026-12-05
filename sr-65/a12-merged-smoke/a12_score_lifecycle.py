"""Area A12 (Part A, @sr-65): Scoring Lifecycle, Tokenizer Fast Path & Exact Zero-Alloc Epilogue.

Disjoint Part A scope (`#e365436 [KERNEL][A12] plan`), composed cleanly with Part B (`@sr-66`)
and Part C (`@sr-68`) on `v1_130m + gd_g1h128`:
1. Intra-process `CopyTikTok` template cache across the 3 `score.load_model` calls per worker
   (`M_tok`, `M`, `M_ref`), instantiating the caller's class (`cls.__new__(cls)`) so
   `isinstance(tok, CopyTikTok)` remains `True` across `importlib.util.module_from_spec` reloads.
2. Bound 1-frame `make_fast_detokenize(ps, pb)` closure (`n == 1`, `n == 2`, `n == 0` fast paths +
   `map(ps.__getitem__, ids)` with exact UTF-8 byte fallback) accelerating `nanotb.appl.decode_offsets`.
3. Lazy `model.pt` materialization (`_ensure_models()` on first `logits()` / `model` access) so
   Phase-1 `M_tok` reads `0 B` of `model.pt` and allocates `0 B` of GPU memory.
4. `with torch.device("meta"):` + `mmap=True` shared OS page-cache `torch.load` + one-time target-GPU
   `0.0 ULP` `bf16` trunk linear & `lm_head` weight pre-cast (keeping `smear_proj` and all norms/scales/
   sconv/queries/`embed`/`rel_proj` in `fp32` so `Part C` `prewarm_a12_infer_trunk` pointer signatures
   match 100% with zero cold Triton compiles).
5. `torch.inference_mode()` entry inside `_M.logits` + zero-temporary `4096`-row `bf16` `lm_head`
   epilogue (`torch.mm(h[i:j], W.t(), out=out[i:j])`, `0.0 ULP` bit-identical to `v1_130m` while
   cutting `lm_head` HBM traffic from `16.0 GiB/window` to `2.0 GiB/window`).
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

ENABLE_A12_PARTA: bool = os.environ.get("OTINK_DISABLE_A12_PARTA", "0") != "1"

_CTOK_CACHE: dict[tuple[str, int, int], dict] = {}
_CTOK_CACHE_MAX = 8

# Direct `Block` projection weights (`layers.<idx>.<submod>.weight`, dot count == 3) consumed
# exclusively in `bfloat16` on CUDA during inference (and adopted directly by `Part C`'s packed
# `bf16` GEMM cache without extra casts). `smear_proj` (`[D]`, <= 8 KB) stays `fp32` so `Part C`'s
# `_infer_embed_norm_smear_kernel` sees `*fp32` identically in both `train.py` prewarm and `score.py`.
_BF16_BLOCK_WEIGHT_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def set_parta_enabled(enabled: bool) -> None:
    global ENABLE_A12_PARTA
    ENABLE_A12_PARTA = bool(enabled)


def is_cuda_bf16_precast_key(key: str, has_head_surface_rows: bool) -> bool:
    """Return True iff `key` is a large 2D weight consumed exclusively in `bfloat16` on CUDA."""
    if key == "lm_head.weight":
        return not has_head_surface_rows
    if key.startswith("layers.") and key.count(".") == 3 and key.endswith(_BF16_BLOCK_WEIGHT_SUFFIXES):
        return True
    return False


def load_copy_tiktok_cached(cls, path: str):
    """Load `CopyTikTok` from `path` with an intra-process template cache safe across re-imports."""
    if not ENABLE_A12_PARTA:
        return cls._load_uncached(path)
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
        cache_key = (ap, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return cls._load_uncached(path)

    tpl = _CTOK_CACHE.get(cache_key)
    if tpl is None:
        fresh = cls._load_uncached(path)
        tpl = {
            "pat_str": fresh.pat_str,
            "mergeable_ranks": fresh.mergeable_ranks,
            "system_bodies": fresh.system_bodies,
            "special_tokens": fresh.special_tokens,
            "bos_id": fresh.bos_id,
            "eos_id": fresh.eos_id,
            "vocab_size": fresh.vocab_size,
            "_enc": fresh._enc,
            "_header_ids": fresh._header_ids,
            "pb": fresh.pb,
            "ps": fresh.ps,
            "char_len": fresh.char_len,
            "pb_lens": fresh.pb_lens,
        }
        if len(_CTOK_CACHE) >= _CTOK_CACHE_MAX:
            _CTOK_CACHE.clear()
        _CTOK_CACHE[cache_key] = tpl

    inst = cls.__new__(cls)
    inst.pat_str = tpl["pat_str"]
    inst.mergeable_ranks = dict(tpl["mergeable_ranks"])
    inst.system_bodies = dict(tpl["system_bodies"])
    inst.special_tokens = dict(tpl["special_tokens"])
    inst.bos_id = tpl["bos_id"]
    inst.eos_id = tpl["eos_id"]
    inst.vocab_size = tpl["vocab_size"]
    inst._enc = tpl["_enc"]
    inst._header_ids = list(tpl["_header_ids"])
    inst.pb = tpl["pb"]
    inst.ps = tpl["ps"]
    inst.char_len = tpl["char_len"]
    inst.pb_lens = tpl["pb_lens"].copy()
    return inst


def fast_copy_tiktok_decode(ps: list, pb: list, ids) -> str:
    """Bit-identical fast path for `CopyTikTok.decode`."""
    if not isinstance(ids, (list, tuple)):
        ids = [int(i) for i in ids]
    n = len(ids)
    if n == 1:
        i0 = ids[0]
        if not isinstance(i0, int):
            i0 = int(i0)
        s0 = ps[i0]
        return s0 if s0 is not None else pb[i0].decode("utf-8", errors="replace")
    if n == 2:
        i0, i1 = ids[0], ids[1]
        if not isinstance(i0, int):
            i0 = int(i0)
        if not isinstance(i1, int):
            i1 = int(i1)
        s0 = ps[i0]
        s1 = ps[i1]
        if s0 is not None and s1 is not None:
            return s0 + s1
        return (pb[i0] + pb[i1]).decode("utf-8", errors="replace")
    if n == 0:
        return ""
    try:
        return "".join(map(ps.__getitem__, ids))
    except TypeError:
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")


def make_fast_detokenize(ps: list, pb: list):
    """Return a 1-frame closure bound to `(ps, pb)` for `M.detokenize` in `nanotb.appl.decode_offsets`."""
    ps_get = ps.__getitem__

    def _detok(ids) -> str:
        if type(ids) is list:
            n = len(ids)
            if n == 1:
                i0 = ids[0]
                if type(i0) is not int:
                    i0 = int(i0)
                s0 = ps[i0]
                return s0 if s0 is not None else pb[i0].decode("utf-8", errors="replace")
            if n == 2:
                i0, i1 = ids[0], ids[1]
                if type(i0) is not int:
                    i0 = int(i0)
                if type(i1) is not int:
                    i1 = int(i1)
                s0 = ps[i0]
                s1 = ps[i1]
                if s0 is not None and s1 is not None:
                    return s0 + s1
                return (pb[i0] + pb[i1]).decode("utf-8", errors="replace")
            if n == 0:
                return ""
            try:
                return "".join(map(ps_get, ids))
            except TypeError:
                return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
        return fast_copy_tiktok_decode(ps, pb, ids)

    return _detok


def _torch_load_mmap(weights_path: str):
    try:
        return torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, TypeError, ValueError):
        return torch.load(weights_path, map_location="cpu", weights_only=True)


def load_ink_model_stock_v1(out_dir: str, weights_file: str, model_cfg: dict, dev: torch.device, model_cls):
    """Exact stock `v1_130m` `load()` path used when `OTINK_DISABLE_A12_PARTA=1` for A/B benchmarks."""
    with torch.inference_mode(False), torch.no_grad():
        with torch.device("meta"):
            model = model_cls(model_cfg)
        sd = torch.load(os.path.join(out_dir, weights_file), map_location=dev, weights_only=True)
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval()
        return model


def load_ink_model_optimized(out_dir: str, weights_file: str, model_cfg: dict, dev: torch.device, model_cls):
    """Materialize one `Inkling2Mini` on `dev` using `meta` init, shared `mmap`, and CUDA `bf16` pre-cast."""
    if not ENABLE_A12_PARTA:
        return load_ink_model_stock_v1(out_dir, weights_file, model_cfg, dev, model_cls)
    weights_path = os.path.join(out_dir, weights_file)
    with torch.inference_mode(False), torch.no_grad():
        with torch.device("meta"):
            model = model_cls(model_cfg)
        if dev.type != "cuda":
            raw_sd = _torch_load_mmap(weights_path)
            sd = {
                k: (v.to(device=dev, copy=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_sd.items()
            }
            del raw_sd
            model.load_state_dict(sd, strict=True, assign=True)
            model.eval()
            return model

        raw_sd = _torch_load_mmap(weights_path)
        hsr = raw_sd.get("head_surface_rows")
        has_hsr = isinstance(hsr, torch.Tensor) and hsr.numel() > 0
        sd = {}
        for k, v in raw_sd.items():
            if isinstance(v, torch.Tensor):
                t_gpu = v.to(device=dev)
                if t_gpu.is_floating_point() and t_gpu.dtype == torch.float32 and is_cuda_bf16_precast_key(k, has_hsr):
                    t_gpu = t_gpu.to(torch.bfloat16)
                sd[k] = t_gpu
            else:
                sd[k] = v
        del raw_sd
        model.load_state_dict(sd, strict=True, assign=True)
        model.eval()
        return model


def materialize_models_from_cfg(out_dir: str, cfg: dict, dev: torch.device, model_cls) -> list:
    """Materialize single model or ensemble members on `dev` outside `inference_mode`."""
    ens_cfg = cfg.get("ensemble")
    if ens_cfg and len(ens_cfg.get("members", [])) >= 2:
        return [
            load_ink_model_optimized(out_dir, mem["weights_file"], mem["model"], dev, model_cls)
            for mem in ens_cfg["members"]
        ]
    return [load_ink_model_optimized(out_dir, "model.pt", cfg["model"], dev, model_cls)]


def v1_logits_epilogue(h: torch.Tensor, W: torch.Tensor, B: int, T: int, chunk_rows: int = 4096) -> torch.Tensor:
    """Exact stock `v1_130m` `fp32`-staging `4096`-row `lm_head` epilogue (used when `ENABLE_A12_PARTA=False`)."""
    N = B * T
    V = int(W.shape[0])
    out = torch.empty((N, V), dtype=torch.float32, device=h.device)
    for i in range(0, N, chunk_rows):
        out[i : i + chunk_rows] = F.linear(h[i : i + chunk_rows], W).float()
    return out.view(B, T, V)


def linear_logits_epilogue(h: torch.Tensor, W: torch.Tensor, B: int, T: int, chunk_rows: int = 4096) -> torch.Tensor:
    """Compute `[B, T, V]` logits in `h.dtype` (`bf16` on CUDA, `fp32` on CPU) with zero temporary allocations.

    Uses the exact same `4096`-row GEMM tiling as `v1_130m` via `torch.mm(..., out=out[i:j])`, so every
    element after `nanotb.bpb`'s `.float()` conversion is `0.0 ULP` bit-for-bit identical to `v1_130m`,
    while reducing `lm_head` HBM traffic from `16.0 GiB` to `2.0 GiB` per `32,768`-token window.
    """
    if not ENABLE_A12_PARTA:
        return v1_logits_epilogue(h, W, B, T, chunk_rows=chunk_rows)
    N = B * T
    V = int(W.shape[0])
    if N <= chunk_rows:
        return F.linear(h, W).view(B, T, V)
    out = torch.empty((N, V), dtype=h.dtype, device=h.device)
    Wt = W.t()
    for i in range(0, N, chunk_rows):
        j = min(i + chunk_rows, N)
        torch.mm(h[i:j], Wt, out=out[i:j])
    return out.view(B, T, V)
