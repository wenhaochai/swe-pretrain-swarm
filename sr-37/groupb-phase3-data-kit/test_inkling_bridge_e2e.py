"""End-to-end compatibility test verifying InklingRefDataBridge plugs directly into stock
`/opt/start/arch/inkling_2_mini/{model,train}.py` (`doc_boundaries`, `ChunkedCE`, `sparse_embed_reduce`).

Zero `/data/dev` access: reads only `/data/train/` and `/data/tokenizer/tokenizer.json`.
"""

import json
import os
import sys
import tempfile
import time
import numpy as np
import torch

sys.path.insert(0, "/workspace/group_b_phase3")
sys.path.insert(0, "/opt/start/arch/inkling_2_mini")

import inkling_ref_data_bridge as B
import extra_stream_v6 as ES6
import model as M_ink
import train as T_ink


def test_doc_boundaries_and_chunked_ce_parity():
    t0 = time.perf_counter()
    br = B.InklingRefDataBridge(
        tokens_bin_path="/data/train/tokens.bin",
        tok_json_path="/data/tokenizer/tokenizer.json",
        B=2,
        T=4096,
        rank=0,
        world_size=1,
        extra_base_prob=0.0,
        enable_r1safe_meta=False,
        prefetch_depth=2,
        seed=123,
    )
    init_s = time.perf_counter() - t0
    assert br.bos_id == M_ink.BOS_ID, f"BOS mismatch {br.bos_id} vs {M_ink.BOS_ID}"
    assert br.eos_id == M_ink.EOS_ID, f"EOS mismatch {br.eos_id} vs {M_ink.EOS_ID}"

    # Verify bit-for-bit parity of precomputed (cu, mx) vs stock M_ink.doc_boundaries(x)
    for step in range(3):
        ids_flat, cu, mx, w_flat = br.next_inkling(torch.device("cpu"))
        x_2d = ids_flat.view(2, 4096)
        cu_ref, mx_ref = M_ink.doc_boundaries(x_2d)
        assert torch.equal(cu, cu_ref), f"cu mismatch at step {step}"
        assert mx == mx_ref, f"mx mismatch at step {step}: {mx} vs {mx_ref}"
        w_2d = w_flat.view(2, 4096)
        assert torch.all(w_2d[:, -1] == 0.0), "final column must be masked to 0.0"
        eos_mask = (x_2d == M_ink.EOS_ID)
        if eos_mask.any():
            assert torch.all(w_2d[eos_mask] == 0.0), "EOS->BOS transitions must be masked to 0.0"
        assert br.uniq is not None and br.uniq.ndim == 1 and len(br.uniq) > 0
        # Verify stock ChunkedCE accepts (h, W32, tgt, w_flat) cleanly on a small head slice
        if step == 0:
            N_s, D_s, V_s = 128, 32, 256
            h = torch.randn(N_s, D_s, dtype=torch.bfloat16, requires_grad=True)
            W = torch.randn(V_s, D_s, dtype=torch.float32)
            tgt = (torch.roll(ids_flat[:N_s], -1) % V_s).long()
            ws = w_flat[:N_s].clone()
            ws[-1] = 0.0
            gW = torch.zeros_like(W, dtype=torch.bfloat16)
            loss = T_ink.ChunkedCE.apply(h, W, tgt, ws, 64, gW)
            loss.backward()
            assert torch.isfinite(loss) and h.grad is not None and torch.isfinite(h.grad).all()
            assert torch.isfinite(gW).all()
    br.close()
    print(f"[PASS] doc_boundaries + ChunkedCE + EOS masking parity (init={init_s:.2f}s)")


def test_atomic_primary_meta_hotswap():
    # Verify synthetic primary_meta.npz hot-swap updates CDFs atomically with 0 GPU stall
    offs = np.load("/data/train/offsets.npy")
    N = len(offs)
    p_b = np.full(N, 1.0 / N, dtype=np.float64)
    p_c = np.zeros(N, dtype=np.float64)
    p_c[:10] = 0.1  # Concentrate cooldown strictly on first 10 sessions

    br = B.InklingRefDataBridge(
        tokens_bin_path="/data/train/tokens.bin",
        tok_json_path="/data/tokenizer/tokenizer.json",
        B=1,
        T=1024,
        rank=0,
        world_size=1,
        extra_base_prob=0.0,
        enable_r1safe_meta=False,
        prefetch_depth=2,
        seed=99,
    )
    d = tempfile.mkdtemp(prefix="test_hotswap_", dir="/dev/shm")
    npz_p = os.path.join(d, "primary_meta.npz")
    try:
        br._meta_npz_path = npz_p
        np.savez(
            npz_p,
            p_body=p_b,
            p_cool=p_c,
            stats_json=np.frombuffer(json.dumps({"n_sessions": N}).encode("utf-8"), dtype=np.uint8),
        )
        br._poll_mount_shards()
        assert br._prim_meta_mounted is True
        assert br._prim_meta_stats["n_sessions"] == N
        assert abs(float(br._prim_cdf_cool[9]) - 1.0) < 1e-9
        # Verify rebuilt cooldown deck ONLY yields active indices [0..9] (zero p==0 leakage)
        cool_draws = {br._deck_cool.pop_one() for _ in range(10)}
        assert cool_draws == set(range(10)), f"Expected exact 0..9 cooldown deck, got {cool_draws}"
        print(f"[PASS] atomic primary_meta.npz hot-swap + cooldown deck isolation (N={N})")
    finally:
        br.close()
        if os.path.isdir(d):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)


def test_global_ddp_weighted_deck_disjointness():
    # Verify 8 ranks partition 100% of active sessions with 0 cross-rank collisions in epoch 0
    N = 1000
    probs = np.linspace(1.0, 5.0, N, dtype=np.float64)
    probs[:100] = 0.0  # 900 active sessions
    probs /= probs.sum()
    decks = [B._WeightedEpochDeck(probs, seed=42, rank=r, world_size=8) for r in range(8)]
    seen = set()
    for r, dk in enumerate(decks):
        cnt = len(dk._buf)
        for _ in range(cnt):
            idx = dk.pop_one()
            assert idx >= 100, f"Inactive session {idx} leaked!"
            assert idx not in seen, f"Duplicate session {idx} across ranks!"
            seen.add(idx)
    assert len(seen) == 900, f"Expected full 900 active coverage, got {len(seen)}"
    print("[PASS] 8-GPU global WeightedEpochDeck 100% disjointness & active filtering")


def test_extra_pool_intra_doc_argdense():
    # Verify ExtraShardPool intra_doc_argdense=True (O(1) arg_cs intra-doc best-of-3 + mid-doc retag)
    d = tempfile.mkdtemp(prefix="test_ex_intra_", dir="/dev/shm")
    try:
        stem = os.path.join(d, "sub0_0000")
        # 2 long docs (length 4096 each), second half dense with cat=7
        L = 4096
        toks = np.arange(10, 10 + 2 * L, dtype=np.uint32) % 1000 + 10
        cats = np.full(2 * L, 2, dtype=np.uint8)
        cats[2500:3900] = 7
        cats[L + 2500 : L + 3900] = 7
        offs = np.array([0, L, 2 * L], dtype=np.int64)
        toks.tofile(stem + ".toks.u32")
        cats.tofile(stem + ".cats.u8")
        offs.tofile(stem + ".offs.i64")
        pool = ES6.ExtraShardPool(bos_id=1, eos_id=2, seed=7, argdense_k=3, intra_doc_argdense=True)
        added = pool.mount_shards([{"stem": stem, "subset": "a", "tok_dtype": "u32"}])
        assert added == 1
        ids, c_out, elig = pool.sample_bin_arrays(1024, argdense_k=3)
        assert len(ids) == 1024 and elig.all()
        assert ((c_out == 6) | (c_out == 7)).mean() > 0.20, "Intra-doc best-of-3 should pick dense region"
        print("[PASS] ExtraShardPool intra_doc_argdense=True + mid-doc retag")
    finally:
        if os.path.isdir(d):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)


def test_extra_pool_8gpu_disjointness():
    # Verify 8 ranks partition 100% of extra shard documents with 0 cross-rank collisions in epoch 0
    d = tempfile.mkdtemp(prefix="test_ex_ddp_", dir="/dev/shm")
    try:
        stem = os.path.join(d, "sub0_0000")
        n_docs = 64
        L = 128
        toks = np.arange(n_docs * L, dtype=np.uint32) + 10
        cats = np.full(n_docs * L, 2, dtype=np.uint8)
        offs = np.arange(0, (n_docs + 1) * L, L, dtype=np.int64)
        toks.tofile(stem + ".toks.u32")
        cats.tofile(stem + ".cats.u8")
        offs.tofile(stem + ".offs.i64")
        pools = [
            ES6.ExtraShardPool(
                bos_id=1,
                eos_id=2,
                seed=777 + 31337 * r,
                rank=r,
                world_size=8,
                deck_seed=777,
            )
            for r in range(8)
        ]
        for p in pools:
            assert p.mount_shards([{"stem": stem, "subset": "a", "tok_dtype": "u32"}]) == 1
        seen = set()
        for r, p in enumerate(pools):
            shards = p._by_sub["a"]
            for _ in range(n_docs // 8):
                _, a, b = p._pop_shard_doc(shards)
                doc_id = a // L
                assert b - a == L
                assert doc_id not in seen, f"Rank {r} collided on extra doc {doc_id}!"
                seen.add(doc_id)
        assert len(seen) == n_docs, f"Expected full {n_docs} extra doc coverage, got {len(seen)}"
        print(f"[PASS] ExtraShardPool 8-GPU global per-shard epoch disjointness ({n_docs}/{n_docs} docs, 0 collisions)")
    finally:
        if os.path.isdir(d):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)


def test_gold7_auto_discovery():
    # Verify default allow_single_tool=False, allow_split_tool=False discovers exact Gold-7
    # using strided sampling across all 48,035 sessions (covering both Python and MultiLang halves)
    tok_p = "/data/tokenizer/tokenizer.json"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_p)
    data = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r")
    offs = np.load("/data/train/offsets.npy")
    samp_idxs = np.linspace(0, len(offs) - 1, min(48, len(offs)), dtype=np.int64)
    txts = [
        tok.decode(data[int(offs[i, 0]) : min(int(offs[i, 1]), int(offs[i, 0]) + 16384)].tolist(), skip_special_tokens=False)
        for i in samp_idxs
    ]
    sig = ES6.extract_primary_signature(txts)
    specs = ES6.discover_extra_subsets(
        extra_root="/data/train/extra",
        target_sig=sig,
        explicit_subsets=["auto"],
        allow_single_tool=False,
        allow_split_tool=False,
    )
    subs = sorted(sp["subset"] for sp in specs)
    expected = ["a", "b1", "b3", "b4", "c11", "c12", "c8"]
    assert subs == expected, f"Gold-7 mismatch: got {subs}, expected {expected}"
    print(f"[PASS] Gold-7 zero-hardcoding auto-discovery (strided full-corpus sig): {subs}")


def test_args_logodds_lse0_prior():
    # Synthetic unit test: args-enriched token gets higher prior than non-arg token, exact LSE == 0.0
    V = 64
    toks = np.array([1, 2, 3, 4] * 100 + [5, 5, 5, 5] * 25, dtype=np.int64)
    cats = np.array([2, 2, 2, 2] * 100 + [6, 7, 6, 7] * 25, dtype=np.uint8)
    b = B.compute_args_logodds_lse0_from_arrays(toks, cats, vocab_size=V, scale=0.25, alpha=1.0)
    assert b.shape == (V,) and b.dtype == torch.float32 and torch.isfinite(b).all()
    lse = float(torch.logsumexp(b.double(), dim=0).item())
    assert abs(lse) < 1e-5, f"Expected logsumexp == 0.0, got {lse}"
    assert float(b[5]) > float(b[1]) + 0.5, f"Expected arg-enriched tok 5 > non-arg tok 1: {b[5]:.4f} vs {b[1]:.4f}"

    # Real `/data/train/tokens.bin` test (strided 32 sessions, zero `/data/dev` access)
    t0 = time.perf_counter()
    b_real = B.compute_args_logodds_lse0_prior(
        tokens_bin_path="/data/train/tokens.bin",
        tok_json_path="/data/tokenizer/tokenizer.json",
        scale=0.25,
        alpha=1.0,
        max_sessions=32,
        win_len=8192,
    )
    dt = time.perf_counter() - t0
    lse_real = float(torch.logsumexp(b_real.double(), dim=0).item())
    assert b_real.shape == (128256,) and torch.isfinite(b_real).all()
    assert abs(lse_real) < 1e-4, f"Expected real logsumexp == 0.0, got {lse_real}"
    print(
        f"[PASS] ArgsLogOdds-LSE0 prior (V={len(b_real)}, lse={lse_real:+.2e}, "
        f"min={float(b_real.min()):.3f}, max={float(b_real.max()):.3f}, {dt:.2f}s)"
    )


if __name__ == "__main__":
    test_doc_boundaries_and_chunked_ce_parity()
    test_atomic_primary_meta_hotswap()
    test_global_ddp_weighted_deck_disjointness()
    test_extra_pool_intra_doc_argdense()
    test_extra_pool_8gpu_disjointness()
    test_gold7_auto_discovery()
    test_args_logodds_lse0_prior()
    print("ALL PHASE-3 INKLING BRIDGE E2E TESTS PASSED!")
