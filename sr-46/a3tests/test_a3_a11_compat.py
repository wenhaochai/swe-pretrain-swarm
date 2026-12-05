#!/usr/bin/env python3
"""Verify A3 (Part A + Part B v1/v2 + Part C) drop-in compatibility with Area A11 hooks."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import torch


def run_check(prod_dir: str) -> None:
    sys.path.insert(0, prod_dir)
    try:
        for mod_name in (
            "inkling_attn_fused",
            "sr46_a3_inplace_fusions",
            "sr20_full_attn_bwd",
            "model",
        ):
            sys.modules.pop(mod_name, None)

        import inkling_attn_fused as iaf
        import model as M

        assert hasattr(iaf, "CACHE_STATS"), "missing CACHE_STATS"
        assert callable(getattr(iaf, "preseed_bounds_cache", None)), "missing preseed_bounds_cache"

        N = 256
        rel_ext = 64

        # 1. preseed_bounds_cache hits _block_bounds without misses
        cu1 = np.array([0, 48, 200, 256], dtype=np.int32)
        cu1_t = torch.from_numpy(cu1)
        ds1, de1, _, _, _, _ = M.build_doc_meta(cu1_t, N, 1024, 0.1)

        nb64 = (N + 63) // 64
        kv64 = torch.zeros(nb64, dtype=torch.int32)
        qh64 = torch.full((nb64,), N, dtype=torch.int32)
        iaf.CACHE_STATS["bounds_hits"] = 0
        iaf.CACHE_STATS["bounds_misses"] = 0
        iaf.preseed_bounds_cache(ds1, de1, {(N, True, rel_ext, 64, 64): (kv64, qh64)})
        got_kv, got_qh = iaf._block_bounds(ds1, de1, N, True, rel_ext, 64, 64)
        assert got_kv is kv64 and got_qh is qh64
        assert iaf.CACHE_STATS["bounds_hits"] == 1 and iaf.CACHE_STATS["bounds_misses"] == 0

        # 2. _a11_preseed with tot > 0 recovers exact far_mx when max_seqlen=None
        cu1_t._a11_preseed = {
            "N": N,
            "window": rel_ext,
            "rel_ext": rel_ext,
            "tot": int(200 - 48 - rel_ext),  # 88
            "far_mx": int(200 - 48 - rel_ext),  # 88
        }
        desc = iaf._far_desc(ds1, de1, cu1_t, N, rel_ext, max_seqlen=None)
        assert desc is not None
        _, _, _, mx, _ = desc
        assert mx == 88, f"expected mx=88 from _a11_preseed, got {mx}"

        # 3. _a11_preseed with tot == 0 returns None (skips FA3 completely) even when max_seqlen=None
        cu_short = np.array([0, 40, 80, 120, 180, 220, 256], dtype=np.int32)
        cu_short_t = torch.from_numpy(cu_short)
        ds_s, de_s, _, _, _, _ = M.build_doc_meta(cu_short_t, N, 1024, 0.1)
        cu_short_t._a11_preseed = {
            "N": N,
            "window": rel_ext,
            "rel_ext": rel_ext,
            "tot": 0,
            "far_mx": 0,
        }
        desc_s = iaf._far_desc(ds_s, de_s, cu_short_t, N, rel_ext, max_seqlen=None)
        assert desc_s is None, f"expected None when tot==0, got {desc_s}"

        # 4. StaticTrunkMeta-style view refresh invalidates stale _far_desc across microbatches
        static_ds = ds1.clone()
        static_de = de1.clone()
        v_ds1, v_de1 = static_ds.view(N), static_de.view(N)
        iaf._BOUNDS_CACHE.clear()
        iaf._BOUNDS_OWNER = (v_ds1, v_de1, v_ds1._version, v_de1._version)
        d_step1 = iaf._far_desc(v_ds1, v_de1, cu1_t, N, rel_ext, max_seqlen=None)
        assert d_step1 is not None and d_step1[3] == 88

        # Simulate CUDAGraph replay mutating storage without bumping _version, followed by fresh .view(N)
        v_ds2, v_de2 = static_ds.view(N), static_de.view(N)
        iaf._BOUNDS_CACHE.clear()
        iaf._BOUNDS_OWNER = (v_ds2, v_de2, v_ds2._version, v_de2._version)
        d_step2 = iaf._far_desc(v_ds2, v_de2, cu_short_t, N, rel_ext, max_seqlen=None)
        assert d_step2 is None

        print(f"[PASS] {prod_dir}: A3 + A11 compatibility hooks verified")
    finally:
        sys.path.remove(prod_dir)


if __name__ == "__main__":
    run_check("/workspace/a3_abc_prod")
    run_check("/workspace/a3_abc_v2_prod")
