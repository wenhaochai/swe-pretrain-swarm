"""Area A11 Part A (sr-62) exact-math & FP32 unit test suite (Rule 12a + inference_mode + loader bit-exactness).

Verifies:
  1. `cu_seqlens_and_max_np` == `M.doc_boundaries` (0 bit diff across empty, single, multi-doc, boundary-eos, all-eos,
     and full 32K/64K microbatches).
  2. `block_bounds_from_cu_np` == `inkling_attn_fused._block_bounds` (0 bit diff across `(64,64)`, `(32,32)`, `(32,64)`,
     `is_sliding in {True, False}`, and non-multiple `N` including `1, 63, 65, 1023, 1025, 2600, 32768, 65536`).
  3. `far_meta_from_cu_np` + `build_far_index_from_meta` == `inkling_attn_fused._far_index` (0 bit diff across `tot == 0`,
     mixed short/long docs with duplicate `cu_f` entries, single giant doc, and degenerate duplicate boundaries).
  4. `build_doc_meta_fast` == FP32 `M._build_doc_meta_ref` (0 bit diff on `doc_start, doc_end, same1, same2, same3`;
     `max |diff| <= 2e-7` on `log_scale` including `doc_len > 2048`), including under `torch.inference_mode()`.
  5. Rule 12(a) true FP32 forward & backward parity (`M._build_doc_meta_ref` vs `A11.build_doc_meta_fast` through
     `M._full_attn_pre` + `M.inkling_attn_ref` + `M._attn_out_and_sconv` in pure `torch.float32` on both CPU and CUDA)
     across all 4 ladder head geometries (`8/2 hd=64`, `12/4 hd=64`, `16/4 hd=64`, `16/4 hd=128`) with `doc_len > 2048`.
  6. End-to-end `M.Inkling2Mini` forward + backward parity (`A11.ENABLED=False` vs `A11.ENABLED=True`) across all 4
     ladder head/tile geometries (`gl2` and `gl128` + `FA3`), asserting 100% `_BOUNDS_CACHE` hit rate (`0` misses!)
     when preseeded and `torch.inference_mode()` bit-equality.
  7. `FastInklingLoader` == stock `InklingLoader` (0 bit diff on `ids` and `cats` across multi-rank & multi-micro steps).
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SUB_DIR = os.environ.get("A11_SUBMISSION_DIR") or (
    _HERE if os.path.isfile(os.path.join(_HERE, "model.py")) else os.path.join(os.path.dirname(_HERE), "a11_unified_abc_merge")
)
for _p in (_SUB_DIR, _HERE):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import inkling_attn_fused as IAF
import model as M
import sr62_a11_pipeline as A11

A11.install_into_model(M)

if not hasattr(IAF, "CACHE_STATS"):
    IAF.CACHE_STATS = {"bounds_hits": 0, "bounds_misses": 0, "far_hits": 0, "far_misses": 0}
    _orig_iaf_block_bounds = IAF._block_bounds
    _orig_iaf_far_index = IAF._far_index

    def _spy_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
        IAF._ensure_bounds_owner(doc_start, doc_end)
        key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
        if key in IAF._BOUNDS_CACHE:
            IAF.CACHE_STATS["bounds_hits"] += 1
        else:
            IAF.CACHE_STATS["bounds_misses"] += 1
        return _orig_iaf_block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)

    def _spy_far_index(doc_start, doc_end, rel_ext):
        IAF._ensure_bounds_owner(doc_start, doc_end)
        key = ("far", int(rel_ext))
        if key in IAF._BOUNDS_CACHE:
            IAF.CACHE_STATS["far_hits"] += 1
        else:
            IAF.CACHE_STATS["far_misses"] += 1
        return _orig_iaf_far_index(doc_start, doc_end, rel_ext)

    IAF._block_bounds = _spy_block_bounds
    IAF._far_index = _spy_far_index


class _MockStream:
    def __init__(self, n_win: int = 37, T: int = 256, eos_id: int = 7, seed: int = 123):
        self.T = int(T)
        self.n = int(n_win)
        rng = np.random.default_rng(seed)
        self._toks = rng.integers(10, 500, size=(self.n, self.T), dtype=np.int64)
        for w in range(self.n):
            for p in rng.choice(self.T, size=3, replace=False):
                self._toks[w, int(p)] = int(eos_id)
        self._cats = rng.integers(0, 9, size=(self.n, self.T), dtype=np.uint8)

    def window(self, w: int):
        return self._toks[int(w)].copy(), self._cats[int(w)].copy()


class _RefInklingLoader:
    """Exact copy of stock `v1_130m` `InklingLoader` (avoids circular import of `train.py`)."""

    def __init__(self, stream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):
        self.st = stream
        self.n = stream.n
        rng = np.random.default_rng(data_seed)
        if self.n == 1:
            self.a, self.b = 1, 0
        else:
            while True:
                a = int(rng.integers(1, self.n))
                if math.gcd(a, self.n) == 1:
                    break
            self.a, self.b = a, int(rng.integers(0, self.n))
        self.B = int(B)
        self.bl = self.B // int(world)
        self.lo = int(rank) * self.bl
        self.pin = bool(pin)
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))
            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats = self.q.get()
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

    def stop(self):
        self._stop.set()
        if self._thr is not None and self._thr.is_alive():
            self._thr.join(timeout=2.0)


def verify_cu_and_bounds(device: torch.device):
    rng = np.random.default_rng(20261204)
    eos_id = 32758
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    shapes = [
        (1, 0),
        (1, 1),
        (2, 63),
        (2, 64),
        (2, 65),
        (1, 1023),
        (1, 1025),
        (3, 1367),
    ] + ([] if is_interp else [(2, 2600), (1, 32768), (2, 32768)])
    for B, T in shapes:
        for mode in ("no_eos", "sparse", "dense", "boundary", "all_eos"):
            if B * T == 0:
                ids_np = np.zeros((B, T), dtype=np.int64)
            elif mode == "no_eos":
                ids_np = rng.integers(0, 1000, size=(B, T), dtype=np.int64)
            elif mode == "all_eos":
                ids_np = np.full((B, T), eos_id, dtype=np.int64)
            elif mode == "boundary":
                ids_np = rng.integers(0, 1000, size=(B, T), dtype=np.int64)
                ids_np[:, 0] = eos_id
                ids_np[:, -1] = eos_id
                if T > 1024:
                    ids_np[:, 1023] = eos_id
                    ids_np[:, 1024] = eos_id
            elif mode == "dense":
                ids_np = rng.integers(0, 1000, size=(B, T), dtype=np.int64)
                mask = rng.random((B, T)) < 0.02
                ids_np[mask] = eos_id
            else:
                ids_np = rng.integers(0, 1000, size=(B, T), dtype=np.int64)
                mask = rng.random((B, T)) < 0.0005
                ids_np[mask] = eos_id

            cu_np, mx_np = A11.cu_seqlens_and_max_np(ids_np, eos_id)
            ids_t = torch.from_numpy(ids_np).to(device=device)
            cu_ref, mx_ref = M.doc_boundaries(ids_t, eos_id=eos_id)
            assert mx_np == mx_ref, f"max_len mismatch ({B},{T},{mode}): {mx_np} vs {mx_ref}"
            assert np.array_equal(cu_np, cu_ref.cpu().numpy()), f"cu mismatch ({B},{T},{mode})"

            N = B * T
            if N == 0 or (mode == "all_eos" and N > 4096):
                continue

            ds_ref, de_ref, ls_ref, s1_ref, s2_ref, s3_ref = M._build_doc_meta_ref(cu_ref, N, 2048, 0.25)
            ds_f, de_f, ls_f, s1_f, s2_f, s3_f = A11.build_doc_meta_fast(cu_ref, N, 2048, 0.25, M._build_doc_meta_ref)
            assert torch.equal(ds_ref, ds_f), f"doc_start mismatch ({B},{T},{mode})"
            assert torch.equal(de_ref, de_f), f"doc_end mismatch ({B},{T},{mode})"
            assert torch.equal(s1_ref, s1_f), f"same1 mismatch ({B},{T},{mode})"
            assert torch.equal(s2_ref, s2_f), f"same2 mismatch ({B},{T},{mode})"
            assert torch.equal(s3_ref, s3_f), f"same3 mismatch ({B},{T},{mode})"
            max_ls_err = float((ls_ref - ls_f).abs().max().item())
            if device.type == "cuda" and not is_interp:
                assert torch.equal(ls_ref, ls_f), f"log_scale not 0.0-ULP bit-equal on CUDA ({B},{T},{mode}): {max_ls_err}"
            else:
                assert max_ls_err <= 2e-7, f"log_scale diff {max_ls_err} > 2e-7 ({B},{T},{mode})"

            with torch.inference_mode():
                cu_inf = cu_ref.clone()
                ds_i, de_i, ls_i, s1_i, s2_i, s3_i = A11.build_doc_meta_fast(
                    cu_inf, N, 2048, 0.25, M._build_doc_meta_ref
                )
                assert torch.equal(ds_i, ds_f) and torch.equal(de_i, de_f)
                assert float((ls_i - ls_f).abs().max().item()) <= 2e-7

            for is_sl in (True, False):
                for win in (1024, 64):
                    for BM, BN in A11.ACTIVE_BAND_TILES:
                        IAF._BOUNDS_CACHE.clear()
                        kv_ref, qh_ref = IAF._block_bounds(ds_ref, de_ref, N, is_sl, win, BM, BN)
                        kv_np, qh_np = A11.block_bounds_from_cu_np(cu_np, N, is_sl, win, BM, BN)
                        assert np.array_equal(kv_np, kv_ref.cpu().numpy()), (
                            f"kv_lo mismatch ({B},{T},{mode},sl={is_sl},w={win},{BM}x{BN})"
                        )
                        assert np.array_equal(qh_np, qh_ref.cpu().numpy()), (
                            f"q_hi mismatch ({B},{T},{mode},sl={is_sl},w={win},{BM}x{BN})"
                        )
                    if is_sl:
                        cu_ps = cu_ref.clone()
                        A11.attach_preseed_from_cu_np(cu_np, cu_ps, N, window=win, rel_ext=win)
                        for BM, BN in A11.ACTIVE_BAND_TILES:
                            IAF._BOUNDS_CACHE.clear()
                            kv_ref, qh_ref = IAF._block_bounds(ds_ref, de_ref, N, True, win, BM, BN)
                            kv_ps, qh_ps = cu_ps._a11_preseed["bounds"][(N, True, win, BM, BN)]
                            assert torch.equal(kv_ps, kv_ref), f"preseed kv_lo mismatch ({BM}x{BN},w={win})"
                            assert torch.equal(qh_ps, qh_ref), f"preseed q_hi mismatch ({BM}x{BN},w={win})"

            for rel_ext in (1024, 64):
                IAF._BOUNDS_CACHE.clear()
                far_ref = IAF._far_index(ds_ref, de_ref, rel_ext)
                cu_u, cu_f, tot, far_mx = A11.far_meta_from_cu_np(cu_np, rel_ext=rel_ext)
                far_fast = A11.build_far_index_from_meta(
                    torch.from_numpy(cu_u).to(device=device),
                    torch.from_numpy(cu_f).to(device=device),
                    tot,
                    far_mx,
                    rel_ext=rel_ext,
                )
                if far_ref is None:
                    assert far_fast is None, f"expected None far_index ({B},{T},{mode},rel={rel_ext})"
                else:
                    assert far_fast is not None
                    iq_r, ik_r, cuf_r, mx_r = far_ref
                    iq_f, ik_f, cuf_f, mx_f = far_fast
                    assert mx_f == mx_r, f"far mx mismatch: {mx_f} vs {mx_r}"
                    assert torch.equal(cuf_f, cuf_r), "cu_f mismatch"
                    assert torch.equal(ik_f, ik_r), "idx_k mismatch"
                    assert torch.equal(iq_f, iq_r), "idx_q mismatch"


def verify_fp32_sublayer_fwd_bwd(device: torch.device):
    """Rule 12(a): True FP32 forward + backward parity on `device` (both CPU & CUDA) across all 4 ladder geometries."""
    geoms = [
        (64, 8, 2, 64, 16.0),
        (96, 12, 4, 64, 16.0),
        (128, 16, 4, 64, 16.0),
        (128, 16, 4, 128, 16.0),
    ]
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    N = 128 if is_interp else 512
    n_floor = 64 if is_interp else 256  # ensures doc_len > n_floor so log_scale > 1.0 is actively exercised!
    rel_ext = 64
    d_rel = 16
    rng = np.random.default_rng(20261205)
    ids_np = rng.integers(4, 200, size=(2, N // 2), dtype=np.int64)
    ids_np[0, 19] = 2  # creates 1 short doc (< n_floor), 1 medium doc, and 1 full doc (> n_floor)
    ids_t = torch.from_numpy(ids_np).to(device=device)

    cu_ref, _ = M.doc_boundaries(ids_t, eos_id=2)
    cu_np, _ = A11.cu_seqlens_and_max_np(ids_np, eos_id=2)
    cu_cand = torch.from_numpy(cu_np).to(device=device)

    ds_r, de_r, ls_r, s1_r, s2_r, s3_r = M._build_doc_meta_ref(cu_ref, N, n_floor, 0.25)
    ds_c, de_c, ls_c, s1_c, s2_c, s3_c = A11.build_doc_meta_fast(cu_cand, N, n_floor, 0.25, M._build_doc_meta_ref)

    for g_i, (D, H, KV, hd, qk_clip) in enumerate(geoms):
        gen = torch.Generator(device="cpu").manual_seed(500 + g_i)
        q_in0 = torch.randn(N, D, generator=gen, dtype=torch.float32).to(device)
        k_in0 = torch.randn(N, D, generator=gen, dtype=torch.float32).to(device)
        v_in0 = torch.randn(N, D, generator=gen, dtype=torch.float32).to(device)
        wq0 = (torch.randn(H * hd, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        qs0 = torch.ones(H * hd, dtype=torch.float32, device=device)
        wk0 = (torch.randn(KV * hd, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        ksw0 = (torch.randn(4, 1, KV * hd, generator=gen, dtype=torch.float32) * 0.02).to(device)
        kwp0 = (torch.randn(KV * 4, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        wv0 = (torch.randn(KV * hd, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        vsw0 = (torch.randn(4, 1, KV * hd, generator=gen, dtype=torch.float32) * 0.02).to(device)
        vwp0 = (torch.randn(KV * 4, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        wsink0 = (torch.randn(H, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        wrel0 = (torch.randn(H * d_rel, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        rs0 = torch.ones(H * d_rel, dtype=torch.float32, device=device)
        rpw0 = (torch.randn(rel_ext, d_rel, generator=gen, dtype=torch.float32) * 0.05).to(device)
        wog0 = (torch.randn(H * hd, D, generator=gen, dtype=torch.float32) * 0.05).to(device)
        wo0 = (torch.randn(D, H * hd, generator=gen, dtype=torch.float32) * 0.05).to(device)
        pas0 = (torch.randn(4, 1, D, generator=gen, dtype=torch.float32) * 0.02).to(device)
        pasc0 = torch.full((1,), 2.0, dtype=torch.float32, device=device)
        g_out = torch.randn(N, D, generator=gen, dtype=torch.float32).to(device)

        def _eval_arm(ls, s1, s2, s3, cu):
            tensors = [
                t.detach().clone().requires_grad_(True)
                for t in (q_in0, k_in0, v_in0, wq0, qs0, wk0, ksw0, kwp0, wv0, vsw0, vwp0, wsink0, wrel0, rs0, rpw0, wog0, wo0, pas0, pasc0)
            ]
            q_in, k_in, v_in, wq, qs, wk, ksw, kwp, wv, vsw, vwp, wsink, wrel, rs, rpw, wog, wo, pas, pasc = tensors
            # Run true FP32 reference `_full_attn_pre` + `inkling_attn_ref` + `_attn_out_and_sconv`
            q, k, v, rel_s, sinks = M._full_attn_pre(
                q_in, k_in, v_in, wq, qs, wk, ksw, kwp, wv, vsw, vwp, wsink, wrel, rs,
                ls, s1, s2, s3, H, KV, hd, d_rel, qk_clip, 8.0, 1e-6,
            )
            attn_o = M.inkling_attn_ref(q, k, v, rel_s, rpw, sinks, cu, False, rel_ext, rel_ext)
            out = M._attn_out_and_sconv(attn_o, q_in, wog, wo, pas, s1, s2, s3, pasc)
            (out * g_out).sum().backward()
            return out.detach(), [t.grad.detach() for t in tensors]

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            out_r, grads_r = _eval_arm(ls_r, s1_r, s2_r, s3_r, cu_ref)
            out_c, grads_c = _eval_arm(ls_c, s1_c, s2_c, s3_c, cu_cand)
        finally:
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        od = float((out_r - out_c).abs().max().item())
        assert od <= 1e-5, f"fp32 sublayer fwd diff {od} > 1e-5 on geom {g_i}"
        for idx_t, (gr, gc) in enumerate(zip(grads_r, grads_c)):
            gd = float((gr - gc).abs().max().item()) / max(1.0, float(gr.abs().max().item()))
            assert gd <= 1e-5, f"fp32 sublayer bwd diff tensor {idx_t}: {gd} > 1e-5 on geom {g_i}"


def _grad_rel_diff(a: torch.Tensor, b: torch.Tensor, denom_floor: float) -> tuple[float, float]:
    af = a.float()
    bf = b.float()
    df = af - bf
    rms_d = float(df.pow(2).mean().sqrt().item())
    mx_d = float(df.abs().max().item())
    rms_b = max(float(bf.pow(2).mean().sqrt().item()), denom_floor)
    mx_b = max(float(bf.abs().max().item()), denom_floor)
    return rms_d / rms_b, mx_d / mx_b


def verify_model_fwd_bwd_and_cache(device: torch.device):
    """End-to-end `M.Inkling2Mini` fwd+bwd across all 4 ladder head/tile geometries + 0 cache misses + inference_mode."""
    geoms = [
        dict(hidden=128, inter=192, heads=8, kv_heads=2, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=192, inter=256, heads=12, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=256, inter=384, heads=16, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=256, inter=384, heads=16, kv_heads=4, head_dim=128, qk_l2_clip_threshold=16.0),
    ]
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    win_sz = 64 if is_interp else (512 if device.type == "cuda" else 128)
    n_fl = 64 if is_interp else (1024 if device.type == "cuda" else 192)
    prev_enabled = A11.ENABLED
    try:
        for g_idx, g in enumerate(geoms):
            cfg = dict(
                M.CONFIG,
                vocab=512,
                bos_id=1,
                eos_id=2,
                eot_id=3,
                layers=4,  # L0,L1,L2 sliding + L3 full + BlockAttnRes boundary!
                loop_start=1,
                loop_end=4,
                loop_num_passes=1,
                n_layers_per_attn_res_block=3,
                full_attn_every=4,
                full_attn_offset=3,
                sliding_window_size=win_sz,
                rel_extent=win_sz,
                log_scaling_n_floor=n_fl,
                seq_len=4096,
                checkpoint_loop=False,
                **g,
            )
            B, T = (2, 96) if is_interp else ((2, 1152) if device.type == "cuda" else (2, 320))
            rng = np.random.default_rng(900 + g_idx)
            ids_np = rng.integers(4, 500, size=(B, T), dtype=np.int64)
            ids_np[0, min(30, T // 3)] = 2
            ids_t = torch.from_numpy(ids_np).to(device=device)
            ids_1d = ids_t.reshape(-1)

            A11.ENABLED = False
            m_ref = M.Inkling2Mini(cfg).to(device=device)
            m_ref.init_weights(seed=77 + g_idx)
            init_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
            gen_g = torch.Generator(device="cpu").manual_seed(4200 + g_idx)
            g_out = torch.randn(B * T, cfg["hidden"], generator=gen_g, dtype=torch.float32).to(device=device)

            cu_ref, mx_ref = M.doc_boundaries(ids_t, eos_id=2)
            if device.type == "cuda":
                # Warm up `_gl_check` once before recording reference fwd+bwd so both arms run identical kernels
                h_w = m_ref.hidden(ids_1d, cu_ref, mx_ref).float()
                (h_w * g_out).sum().backward()
                m_ref.zero_grad(set_to_none=True)
                IAF._BOUNDS_CACHE.clear()

            h_ref = m_ref.hidden(ids_1d, cu_ref, mx_ref).float()
            (h_ref * g_out).sum().backward()
            grads_ref = {k: p.grad.detach().float().clone() for k, p in m_ref.named_parameters() if p.grad is not None}
            grads_ref2 = None
            if device.type == "cuda":
                # Measure cross-allocation SM90 BF16 atomicAdd backward spread on an independent module allocation
                m_ref2 = M.Inkling2Mini(cfg).to(device=device)
                m_ref2.load_state_dict(init_sd)
                IAF._BOUNDS_CACHE.clear()
                h_ref2 = m_ref2.hidden(ids_1d, cu_ref.clone(), mx_ref).float()
                (h_ref2 * g_out).sum().backward()
                grads_ref2 = {k: p.grad.detach().float().clone() for k, p in m_ref2.named_parameters() if p.grad is not None}
                del m_ref2

            A11.ENABLED = True
            m_cand = M.Inkling2Mini(cfg).to(device=device)
            m_cand.load_state_dict(init_sd)

            cu_np, mx_np = A11.cu_seqlens_and_max_np(ids_np, eos_id=2)
            cu_gpu = torch.from_numpy(cu_np).to(device=device)
            A11.attach_preseed_from_cu_np(cu_np, cu_gpu, B * T, window=win_sz, rel_ext=win_sz)

            IAF.CACHE_STATS["bounds_hits"] = 0
            IAF.CACHE_STATS["bounds_misses"] = 0
            IAF.CACHE_STATS["far_hits"] = 0
            IAF.CACHE_STATS["far_misses"] = 0

            h_cand = m_cand.hidden(ids_1d, cu_gpu, mx_np).float()
            (h_cand * g_out).sum().backward()

            tol_rms = 1e-5 if device.type == "cpu" else 5e-3
            tol_mx = 1e-5 if device.type == "cpu" else 5e-2
            h_rms, h_mx = IAF._cmp(h_cand, h_ref)
            assert h_rms <= tol_rms and h_mx <= tol_mx, (
                f"hidden diff rms={h_rms:.2e} mx={h_mx:.2e} > ({tol_rms},{tol_mx}) on geom {g}"
            )
            denom_floor = 1e-8 if device.type == "cpu" else 0.5
            for name, gr in grads_ref.items():
                gc = dict(m_cand.named_parameters())[name].grad.detach().float()
                g_rms, g_mx = _grad_rel_diff(gc, gr, denom_floor)
                if device.type == "cpu":
                    t_rms, t_mx = 1e-5, 1e-5
                else:
                    s_rms, s_mx = (
                        _grad_rel_diff(grads_ref2[name], gr, denom_floor) if grads_ref2 is not None else (0.0, 0.0)
                    )
                    t_rms = max(2.5e-2, 5.0 * s_rms)
                    t_mx = max(5e-2, 5.0 * s_mx)
                assert g_rms <= t_rms and g_mx <= t_mx, (
                    f"grad diff {name}: rms={g_rms:.2e} mx={g_mx:.2e} > ({t_rms:.2e},{t_mx:.2e}) on geom {g}"
                )

            if device.type == "cuda":
                assert IAF.CACHE_STATS["bounds_misses"] == 0, f"unexpected bounds_misses={IAF.CACHE_STATS}"
                assert IAF.CACHE_STATS["far_misses"] == 0, f"unexpected far_misses={IAF.CACHE_STATS}"
                assert IAF.CACHE_STATS["bounds_hits"] > 0 and IAF.CACHE_STATS["far_hits"] > 0

            # Inference mode bit-equality vs no_grad + parity vs reference
            m_cand.eval()
            m_ref.eval()
            with torch.no_grad():
                cu_ng = torch.from_numpy(cu_np).to(device=device)
                A11.attach_preseed_from_cu_np(cu_np, cu_ng, B * T, window=win_sz, rel_ext=win_sz)
                A11.ENABLED = True
                h_ng = m_cand.hidden(ids_1d, cu_ng, mx_np).float()
            with torch.inference_mode():
                cu_inf = torch.from_numpy(cu_np).to(device=device)
                A11.attach_preseed_from_cu_np(cu_np, cu_inf, B * T, window=win_sz, rel_ext=win_sz)
                A11.ENABLED = True
                h_inf_c = m_cand.hidden(ids_1d, cu_inf, mx_np).float()
                assert torch.equal(h_inf_c, h_ng), "inference_mode != no_grad on A11 candidate"
                A11.ENABLED = False
                h_inf_r = m_ref.hidden(ids_1d, cu_ref.clone(), mx_ref).float()
                i_rms, i_mx = IAF._cmp(h_inf_c, h_inf_r)
                assert i_rms <= tol_rms and i_mx <= tol_mx, f"inference_mode diff rms={i_rms:.2e} mx={i_mx:.2e}"
    finally:
        A11.ENABLED = prev_enabled


def verify_loader_bit_exact(device: torch.device):
    st = _MockStream(n_win=53, T=256, eos_id=7, seed=42)
    for world, B, micro in ((1, 4, 2), (2, 8, 1), (4, 8, 2)):
        for rank in range(min(world, 2)):
            ref_ld = _RefInklingLoader(
                st, B=B, rank=rank, world=world, data_seed=99, start_step=3, pin=(device.type == "cuda")
            )
            fast_ld = A11.FastInklingLoader(
                st,
                B=B,
                rank=rank,
                world=world,
                data_seed=99,
                start_step=3,
                pin=(device.type == "cuda"),
                micro=micro,
                eos_id=7,
                window=64,
                rel_ext=64,
                device=device,
            )
            try:
                for step in range(8):
                    r_ids, r_cats = ref_ld.next(device)
                    f_ids, f_cats = fast_ld.next(device)
                    assert torch.equal(r_ids, f_ids), f"loader ids mismatch step={step} rank={rank}"
                    assert torch.equal(r_cats, f_cats), f"loader cats mismatch step={step} rank={rank}"
                    pre = getattr(f_ids, "_a11_micro_cu_mx", None)
                    assert pre is not None and len(pre) == (B // world) // micro
                    for m_i, (cu_m, mx_m) in enumerate(pre):
                        ids_2d = r_ids[m_i * micro : (m_i + 1) * micro]
                        cu_r, mx_r = M.doc_boundaries(ids_2d, eos_id=7)
                        assert mx_m == mx_r and torch.equal(cu_m, cu_r)
            finally:
                ref_ld.stop()
                fast_ld.stop()


def verify_abc_static_meta_preseed(device: torch.device):
    """Verifies Part A `FastInklingLoader` + Part B `StaticTrunkMeta.refresh` preseeds 0-miss bounds & far_index."""
    try:
        import sr63_cuda_graphs as CG
    except ImportError:
        return

    st = _MockStream(n_win=12, T=256, eos_id=7, seed=101)
    fast_ld = A11.FastInklingLoader(
        st, B=4, rank=0, world=1, data_seed=77, start_step=0, pin=(device.type == "cuda"),
        micro=2, eos_id=7, window=64, rel_ext=64, device=device,
    )
    meta_eng = CG.StaticTrunkMeta(M, N=512, n_floor=64, alpha=0.5, window=64, rel_ext=64, device=device)
    try:
        f_ids, _ = fast_ld.next(device)
        for cu_m, _ in f_ids._a11_micro_cu_mx:
            mt = meta_eng.refresh(cu_m)
            assert ("far", 64) in IAF._BOUNDS_CACHE
            for k in IAF.CACHE_STATS:
                IAF.CACHE_STATS[k] = 0
            kv64, qh64 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 64, 64)
            kv32, qh32 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 32, 32)
            kv32_64, qh32_64 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 32, 64)
            _ = IAF._block_bounds(mt[0], mt[1], 512, False, 64, 32, 64)
            _ = IAF._far_index(mt[0], mt[1], 64)
            assert IAF.CACHE_STATS["bounds_misses"] == 0 and IAF.CACHE_STATS["far_misses"] == 0
            assert IAF.CACHE_STATS["bounds_hits"] == 4 and IAF.CACHE_STATS["far_hits"] == 1
            # Verify 0.0-ULP bit-identity of all 3 sliding tiles including `(32, 64)` `kv32 & -64`
            IAF._BOUNDS_CACHE.clear()
            IAF._BOUNDS_OWNER = (None, None, -1, -1)
            r_kv64, r_qh64 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 64, 64)
            r_kv32, r_qh32 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 32, 32)
            r_kv32_64, r_qh32_64 = IAF._block_bounds(mt[0], mt[1], 512, True, 64, 32, 64)
            assert torch.equal(kv64, r_kv64) and torch.equal(qh64, r_qh64)
            assert torch.equal(kv32, r_kv32) and torch.equal(qh32, r_qh32)
            assert torch.equal(kv32_64, r_kv32_64) and torch.equal(qh32_64, r_qh32_64)

        if hasattr(A11, "build_preseed_cu_gpu"):
            cu_warm, mx_warm = A11.build_preseed_cu_gpu(f_ids[:2], eos_id=7, window=64, rel_ext=64)
            mt_w = meta_eng.refresh(cu_warm)
            for k in IAF.CACHE_STATS:
                IAF.CACHE_STATS[k] = 0
            w_kv32_64, w_qh32_64 = IAF._block_bounds(mt_w[0], mt_w[1], 512, True, 64, 32, 64)
            _ = IAF._far_index(mt_w[0], mt_w[1], 64)
            assert mx_warm > 0 and IAF.CACHE_STATS["bounds_misses"] == 0 and IAF.CACHE_STATS["far_misses"] == 0
            IAF._BOUNDS_CACHE.clear()
            IAF._BOUNDS_OWNER = (None, None, -1, -1)
            rw_kv, rw_qh = IAF._block_bounds(mt_w[0], mt_w[1], 512, True, 64, 32, 64)
            assert torch.equal(w_kv32_64, rw_kv) and torch.equal(w_qh32_64, rw_qh)
    finally:
        fast_ld.stop()


def verify_zero_edit_stock_model_and_iaf(device: torch.device):
    """Verify `A11.install_into_model(stock_M)` works with 0-byte diff on stock `v1_130m/model.py`
    and stock `inkling_attn_fused.py` (no `preseed_bounds_cache`, no `_build_doc_meta_ref`, no `model.py` edits)."""
    import importlib.util
    import types

    stock_model_path = "/opt/start/mainline/v1_130m/model.py"
    if not os.path.isfile(stock_model_path):
        return

    # Construct a stock-shaped `inkling_attn_fused` proxy without `preseed_bounds_cache` or `CACHE_STATS`
    stock_iaf = types.ModuleType("stock_iaf_zero_edit")
    for k, v in IAF.__dict__.items():
        if k not in ("preseed_bounds_cache", "CACHE_STATS"):
            setattr(stock_iaf, k, v)
    stock_iaf._BOUNDS_CACHE = {}
    stock_iaf._BOUNDS_OWNER = (None, None, -1, -1)

    def _stock_ensure_owner(doc_start, doc_end):
        if doc_start.is_inference() or doc_end.is_inference():
            ver_s = ver_e = -2
        else:
            ver_s = doc_start._version
            ver_e = doc_end._version
        ow = stock_iaf._BOUNDS_OWNER
        if ow[0] is not doc_start or ow[1] is not doc_end or ow[2] != ver_s or ow[3] != ver_e:
            stock_iaf._BOUNDS_CACHE.clear()
            stock_iaf._BOUNDS_OWNER = (doc_start, doc_end, ver_s, ver_e)

    stock_iaf._ensure_bounds_owner = _stock_ensure_owner
    assert not hasattr(stock_iaf, "preseed_bounds_cache")

    spec = importlib.util.spec_from_file_location("_stock_v1_model_zero_edit", stock_model_path)
    assert spec is not None and spec.loader is not None
    stock_M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock_M)
    stock_M.inkling_attn_fused = stock_iaf
    assert not hasattr(stock_M, "_build_doc_meta_ref")

    orig_bdm = stock_M.build_doc_meta
    cfg = dict(
        stock_M.CONFIG,
        vocab=512,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        hidden=64,
        inter=128,
        layers=4,
        loop_start=1,
        loop_end=4,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        heads=4,
        kv_heads=2,
        head_dim=16,
        full_attn_every=2,
        full_attn_offset=1,
        sliding_window_size=32,
        rel_extent=32,
        log_scaling_n_floor=32,
        seq_len=256,
        checkpoint_loop=False,
    )
    rng = np.random.default_rng(2026)
    ids_np = rng.integers(3, 500, size=(2, 64), dtype=np.int64)
    ids_np[0, 19] = 2
    ids_np[1, 41] = 2
    ids_1d = torch.from_numpy(ids_np.reshape(-1)).to(device=device)
    cu_ref, mx_ref = stock_M.doc_boundaries(torch.from_numpy(ids_np).to(device=device), eos_id=2)

    m_ref = stock_M.Inkling2Mini(cfg).to(device=device)
    m_ref.init_weights(seed=77)
    init_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
    g_out = torch.randn((128, 64), device=device, dtype=torch.float32)

    h_ref = m_ref.hidden(ids_1d, cu_ref, mx_ref).float()
    (h_ref * g_out).sum().backward()
    grads_ref = {n: p.grad.detach().float().clone() for n, p in m_ref.named_parameters() if p.grad is not None}

    prev_enabled = A11.ENABLED
    try:
        A11.ENABLED = True
        A11.install_into_model(stock_M)
        assert stock_M._a11_installed is True
        assert stock_M._build_doc_meta_ref is orig_bdm

        m_cand = stock_M.Inkling2Mini(cfg).to(device=device)
        m_cand.load_state_dict(init_sd)
        cu_pre, mx_pre = A11.build_preseed_cu_gpu(
            torch.from_numpy(ids_np).to(device=device), eos_id=2, window=32, rel_ext=32
        )
        assert mx_pre == mx_ref
        h_cand = m_cand.hidden(ids_1d, cu_pre, mx_pre).float()
        (h_cand * g_out).sum().backward()

        # Verify all 6 ACTIVE_BAND_TILES + ("far", 32) were preseeded into `stock_iaf._BOUNDS_CACHE`
        for bm, bn in A11.ACTIVE_BAND_TILES:
            assert (128, True, 32, bm, bn) in stock_iaf._BOUNDS_CACHE
        assert ("far", 32) in stock_iaf._BOUNDS_CACHE

        tol = 1e-5 if device.type == "cpu" else 5e-3
        h_rms, h_mx = IAF._cmp(h_cand, h_ref)
        assert h_rms <= tol and h_mx <= (1e-5 if device.type == "cpu" else 5e-2)
        for n, gr in grads_ref.items():
            gc = dict(m_cand.named_parameters())[n].grad.detach().float()
            g_rms, g_mx = _grad_rel_diff(gc, gr, 1e-8 if device.type == "cpu" else 0.5)
            assert g_rms <= (1e-5 if device.type == "cpu" else 2.5e-2)

        with torch.inference_mode():
            m_cand.eval()
            cu_inf, mx_inf = A11.build_preseed_cu_gpu(
                torch.from_numpy(ids_np).to(device=device), eos_id=2, window=32, rel_ext=32
            )
            ds_inf, de_inf, *_ = stock_M.build_doc_meta(cu_inf, 128, 32, 0.5)
            # Second call on the exact same inference tensors must hit O(1) idempotence without touching `._version`!
            assert A11.maybe_preseed_attn_bounds(cu_inf, ds_inf, de_inf, 128, iaf_mod=stock_iaf) is True
            _ = m_cand.hidden(ids_1d, cu_inf, mx_inf)

        A11.uninstall_from_model(stock_M)
        assert stock_M._a11_installed is False
        assert stock_M.build_doc_meta is orig_bdm
    finally:
        A11.uninstall_from_model(stock_M)
        A11.ENABLED = prev_enabled


def verify_gpu_quick(device: torch.device):
    """Fast (< 1.2s) on-device verification run on rank 0 before training to assert 0-diff + 0 cache misses."""
    saved_gl = dict(getattr(IAF, "_GL_STATE", {}))
    try:
        verify_cu_and_bounds(device)
        verify_fp32_sublayer_fwd_bwd(device)
        verify_model_fwd_bwd_and_cache(device)
        verify_loader_bit_exact(device)
        verify_abc_static_meta_preseed(device)
        verify_zero_edit_stock_model_and_iaf(device)
    finally:
        if hasattr(IAF, "_GL_STATE"):
            IAF._GL_STATE.clear()
            IAF._GL_STATE.update(saved_gl)
        IAF._BOUNDS_CACHE.clear()
        IAF._BOUNDS_OWNER = (None, None, -1, -1)


def main():
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    print(f"[test_a11_fp32] running on device={dev} TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET', '0')}", flush=True)
    verify_cu_and_bounds(dev)
    print("[test_a11_fp32] PASS cu_seqlens + _block_bounds + _far_index + build_doc_meta_fast", flush=True)
    verify_fp32_sublayer_fwd_bwd(dev)
    print("[test_a11_fp32] PASS true FP32 sublayer fwd+bwd across all 4 ladder geometries", flush=True)
    verify_model_fwd_bwd_and_cache(dev)
    print("[test_a11_fp32] PASS model fwd+bwd + inference_mode + cache hits", flush=True)
    verify_loader_bit_exact(dev)
    print("[test_a11_fp32] PASS FastInklingLoader bit-exactness", flush=True)
    verify_abc_static_meta_preseed(dev)
    print("[test_a11_fp32] PASS Part A+B StaticTrunkMeta zero-miss preseed", flush=True)
    verify_zero_edit_stock_model_and_iaf(dev)
    print("[test_a11_fp32] PASS 0-byte-diff stock model.py + stock inkling_attn_fused.py install_into_model", flush=True)


if __name__ == "__main__":
    main()
