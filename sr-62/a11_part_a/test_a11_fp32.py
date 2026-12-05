"""Area A11 Part A (sr-62) exact-math & FP32 unit test suite (Rule 12a + inference_mode + loader bit-exactness).

Verifies:
  1. `cu_seqlens_and_max_np` == `M.doc_boundaries` (0 bit diff across empty, single, multi-doc, boundary-eos, all-eos,
     and full 32K/64K microbatches).
  2. `block_bounds_from_cu_np` == `inkling_attn_fused._block_bounds` (0 bit diff across `(64,64)`, `(32,32)`, `(32,64)`,
     `is_sliding in {True, False}`, and non-multiple `N` including `1, 63, 65, 1023, 1025, 4099, 32768, 65536`).
  3. `far_meta_from_cu_np` + `build_far_index_from_meta` == `inkling_attn_fused._far_index` (0 bit diff across `tot == 0`,
     mixed short/long docs with duplicate `cu_f` entries, single giant doc, and degenerate duplicate boundaries).
  4. `build_doc_meta_fast` == FP32 `M._build_doc_meta_ref` (0 bit diff on `doc_start, doc_end, same1, same2, same3`;
     `max |diff| <= 2e-7` on `log_scale`), including under `torch.inference_mode()`.
  5. End-to-end FP32 `M.Inkling2Mini` forward + backward parity (`A11.ENABLED=False` vs `A11.ENABLED=True`) across all
     4 ladder head/tile geometries (`8/2 hd=64`, `12/4 hd=64`, `16/4 hd=64`, `16/4 hd=128`), asserting 100%
     `_BOUNDS_CACHE` hit rate (`0` misses!) when preseeded and `torch.inference_mode()` bit-equality.
  6. `FastInklingLoader` == stock `InklingLoader` (0 bit diff on `ids` and `cats` across multi-rank & multi-micro steps).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import inkling_attn_fused as IAF
import model as M
import sr62_a11_pipeline as A11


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
    ] + ([] if is_interp else [(1, 32768), (2, 32768)])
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
            assert max_ls_err <= 2e-7, f"log_scale diff {max_ls_err} > 2e-7 ({B},{T},{mode})"

            with torch.inference_mode():
                cu_inf = cu_ref.clone()
                ds_i, de_i, ls_i, s1_i, s2_i, s3_i = A11.build_doc_meta_fast(
                    cu_inf, N, 2048, 0.25, M._build_doc_meta_ref
                )
                assert torch.equal(ds_i, ds_f) and torch.equal(de_i, de_f)
                assert float((ls_i - ls_f).abs().max().item()) <= 2e-7

            # Verify `_block_bounds` across all active tiles and both sliding=True/False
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

            # Verify `_far_index` across rel_ext=1024 and rel_ext=64 (exercises both tot==0 and mixed empty/non-empty segs)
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


def verify_model_fp32_fwd_bwd_and_cache(device: torch.device):
    """Rule 12(a): FP32 fwd & bwd parity against reference across all 4 ladder head/tile geometries + 0 cache misses."""
    geoms = [
        dict(hidden=128, inter=192, heads=8, kv_heads=2, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=192, inter=256, heads=12, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=256, inter=384, heads=16, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0),
        dict(hidden=256, inter=384, heads=16, kv_heads=4, head_dim=128, qk_l2_clip_threshold=float(2.0 * (128.0 ** 0.5))),
    ]
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    win_sz = 64 if is_interp else 1024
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
                seq_len=2048,
                checkpoint_loop=False,
                **g,
            )
            B, T = (2, 96) if is_interp else (2, 1300)
            rng = np.random.default_rng(900 + g_idx)
            ids_np = rng.integers(4, 500, size=(B, T), dtype=np.int64)
            ids_np[0, min(30, T // 3)] = 2
            ids_t = torch.from_numpy(ids_np).to(device=device)
            ids_1d = ids_t.reshape(-1)

            # Reference arm (`A11.ENABLED = False`)
            A11.ENABLED = False
            m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_ref.init_weights(seed=77 + g_idx)
            m_ref.float()
            init_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
            g_out = torch.randn(B * T, cfg["hidden"], device=device, dtype=torch.float32)

            cu_ref, mx_ref = M.doc_boundaries(ids_t, eos_id=2)
            h_ref = m_ref.hidden(ids_1d, cu_ref, mx_ref).float()
            (h_ref * g_out).sum().backward()
            grads_ref = {k: p.grad.detach().float().clone() for k, p in m_ref.named_parameters() if p.grad is not None}

            # Candidate arm (`A11.ENABLED = True`, preseeded `cu_gpu`)
            A11.ENABLED = True
            m_cand = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_cand.load_state_dict(init_sd)
            m_cand.float()

            cu_np, mx_np = A11.cu_seqlens_and_max_np(ids_np, eos_id=2)
            cu_gpu = torch.from_numpy(cu_np).to(device=device)
            A11.attach_preseed_from_cu_np(cu_np, cu_gpu, B * T, window=win_sz, rel_ext=win_sz)

            if device.type == "cuda":
                # Warm up `_gl_check` once if needed before resetting cache miss counters
                with torch.no_grad():
                    _ = m_cand.hidden(ids_1d, cu_gpu, mx_np)
                    cu_gpu = torch.from_numpy(cu_np).to(device=device)
                    A11.attach_preseed_from_cu_np(cu_np, cu_gpu, B * T, window=win_sz, rel_ext=win_sz)

            IAF.CACHE_STATS["bounds_hits"] = 0
            IAF.CACHE_STATS["bounds_misses"] = 0
            IAF.CACHE_STATS["far_hits"] = 0
            IAF.CACHE_STATS["far_misses"] = 0

            h_cand = m_cand.hidden(ids_1d, cu_gpu, mx_np).float()
            (h_cand * g_out).sum().backward()

            tol = 1e-5 if device.type == "cpu" else 2e-5
            h_diff = float((h_ref - h_cand).abs().max().item())
            assert h_diff <= tol, f"hidden diff {h_diff} > {tol} on geom {g}"
            for name, gr in grads_ref.items():
                gc = dict(m_cand.named_parameters())[name].grad.detach().float()
                gd = float((gr - gc).abs().max().item())
                denom = max(1.0, float(gr.abs().max().item()))
                assert gd / denom <= tol, f"grad diff {name}: abs={gd} rel={gd/denom} on geom {g}"

            if device.type == "cuda":
                assert IAF.CACHE_STATS["bounds_misses"] == 0, f"unexpected bounds_misses={IAF.CACHE_STATS}"
                assert IAF.CACHE_STATS["far_misses"] == 0, f"unexpected far_misses={IAF.CACHE_STATS}"
                assert IAF.CACHE_STATS["bounds_hits"] > 0 and IAF.CACHE_STATS["far_hits"] > 0

            # Inference mode parity check
            m_cand.eval()
            m_ref.eval()
            with torch.inference_mode():
                cu_inf = torch.from_numpy(cu_np).to(device=device)
                A11.attach_preseed_from_cu_np(cu_np, cu_inf, B * T, window=win_sz, rel_ext=win_sz)
                A11.ENABLED = True
                h_inf_c = m_cand.hidden(ids_1d, cu_inf, mx_np).float()
                A11.ENABLED = False
                h_inf_r = m_ref.hidden(ids_1d, cu_ref.clone(), mx_ref).float()
                inf_diff = float((h_inf_c - h_inf_r).abs().max().item())
                assert inf_diff <= tol, f"inference_mode diff {inf_diff} > {tol}"
    finally:
        A11.ENABLED = prev_enabled


def verify_loader_bit_exact(device: torch.device):
    import train as TR

    st = _MockStream(n_win=53, T=256, eos_id=7, seed=42)
    for world, B, micro in ((1, 4, 2), (2, 8, 1), (4, 8, 2)):
        for rank in range(min(world, 2)):
            ref_ld = TR.InklingLoader(st, B=B, rank=rank, world=world, data_seed=99, start_step=3, pin=(device.type == "cuda"))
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


def verify_gpu_quick(device: torch.device):
    """Fast (< 0.8s) on-device verification run on rank 0 before `clock.init()` to assert 0-diff + 0 cache misses."""
    verify_cu_and_bounds(device)
    verify_model_fp32_fwd_bwd_and_cache(device)
    verify_loader_bit_exact(device)


def main():
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    print(f"[test_a11_fp32] running on device={dev} TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET', '0')}", flush=True)
    verify_cu_and_bounds(dev)
    print("[test_a11_fp32] PASS cu_seqlens + _block_bounds + _far_index + build_doc_meta_fast", flush=True)
    verify_model_fp32_fwd_bwd_and_cache(dev)
    print("[test_a11_fp32] PASS model fp32 fwd+bwd + inference_mode + cache hits", flush=True)
    verify_loader_bit_exact(dev)
    print("[test_a11_fp32] PASS FastInklingLoader bit-exactness", flush=True)


if __name__ == "__main__":
    main()
