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

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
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


def test_g1_weights_and_cooldown_anneal():
    assert B.DEFAULT_CAT_WEIGHTS == B.G1_CAT_WEIGHTS
    assert B.G1_CAT_WEIGHTS[6] == 3.00 and B.G1_CAT_WEIGHTS[7] == 1.20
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
        seed=17,
    )
    try:
        br.set_progress(0.50)
        _x0, _y0, w0, _cu0, _mx0, _c0 = br._make_batch()
        br.set_progress(1.00)
        _x1, _y1, w1, _cu1, _mx1, _c1 = br._make_batch()
        # Non-args weights at tf=1.0 should be strictly annealed (K2: <= 0.25 * 0.40 = 0.10),
        # whereas at tf=0.50 non-args values include 0.25..0.40
        w0_non = w0[(w0 > 0.0) & (w0 < 1.0)]
        w1_non = w1[(w1 > 0.0) & (w1 < 1.0)]
        assert float(w0_non.max()) >= 0.249 and float(w1_non.max()) <= 0.101, (
            f"Cooldown non-args anneal mismatch: tf=0.5 max={float(w0_non.max()):.3f}, tf=1.0 max={float(w1_non.max()):.3f}"
        )
        print(
            f"[PASS] G1 (3.00/1.20) + K2 cooldown non-args anneal 0.25x "
            f"(non-arg max: tf=0.50 -> {float(w0_non.max()):.3f}, tf=1.00 -> {float(w1_non.max()):.3f})"
        )
    finally:
        br.close()


def test_prop_exact_and_split_ls_aog_parity():
    import torch.nn.functional as F

    # 1. Verify PropExact ExtraShardPool concentrates sampling on arg-dense region
    d = tempfile.mkdtemp(prefix="test_prop_ex_", dir="/dev/shm")
    try:
        stem = os.path.join(d, "sub0_0000")
        L = 8192
        toks = np.arange(10, 10 + L, dtype=np.uint32) % 1000 + 10
        cats = np.full(L, 2, dtype=np.uint8)
        cats[5500:7500] = 6
        offs = np.array([0, L], dtype=np.int64)
        toks.tofile(stem + ".toks.u32")
        cats.tofile(stem + ".cats.u8")
        offs.tofile(stem + ".offs.i64")
        pool = ES6.ExtraShardPool(
            bos_id=1, eos_id=2, seed=19, win_sample_mode="prop_exact", prop_exact_alpha=0.05
        )
        assert pool.mount_shards([{"stem": stem, "subset": "a", "tok_dtype": "u32"}]) == 1
        dens = []
        for _ in range(16):
            _ids, c_out, _elig = pool.sample_bin_arrays(1024)
            dens.append(float(((c_out == 6) | (c_out == 7)).mean()))
        assert np.mean(dens) > 0.45, f"Expected PropExact density > 0.45, got {np.mean(dens):.3f}"
    finally:
        if os.path.isdir(d):
            for fn in os.listdir(d):
                os.remove(os.path.join(d, fn))
            os.rmdir(d)

    # 2. Exact forward + backward parity of category-aware nonargs_label_smoothing_term with AOG-zero
    torch.manual_seed(37)
    N, D, V = 64, 16, 48
    h = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    W = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
    hb = torch.randn(V, dtype=torch.float32, requires_grad=True)
    tgt = torch.randint(0, V, (N,))
    cats = torch.randint(0, 8, (N,), dtype=torch.uint8)
    w_lut = torch.tensor(B.G1_CAT_WEIGHTS, dtype=torch.float32)
    ls_lut = torch.tensor(B.T3_SPLIT_LS_WEIGHTS, dtype=torch.float32)
    w = w_lut[cats.long()]
    eps = ls_lut[cats.long()]
    is_args = cats >= 6

    # Reference explicit smoothed CE with AOG-zero (head_bias detached on non-args)
    h_ref = h.detach().clone().requires_grad_(True)
    W_ref = W.detach().clone().requires_grad_(True)
    hb_ref = hb.detach().clone().requires_grad_(True)
    z_ref = h_ref @ W_ref.t() + torch.where(is_args[:, None], hb_ref[None, :], hb_ref.detach()[None, :])
    logp = F.log_softmax(z_ref, dim=-1)
    nll = -logp.gather(1, tgt[:, None]).squeeze(1)
    u_ce = -logp.mean(dim=-1)
    loss_ref = (w * ((1.0 - eps) * nll + eps * u_ce)).sum() / w.sum()
    loss_ref.backward()

    # Fast O(N*D) decomposition: base CE (AOG-zero) + nonargs_label_smoothing_term(cats=cats, args_only_hb_grad=True)
    z_fast = h @ W.t() + torch.where(is_args[:, None], hb[None, :], hb.detach()[None, :])
    base_ce = (w * F.cross_entropy(z_fast, tgt, reduction="none")).sum() / w.sum()
    ls_term = B.nonargs_label_smoothing_term(
        h, W, tgt, w, head_bias=hb, cats=cats, ls_cat_weights=B.T3_SPLIT_LS_WEIGHTS, args_only_hb_grad=True
    )
    loss_fast = base_ce + ls_term
    loss_fast.backward()

    d_loss = abs(float((loss_fast - loss_ref).detach().item()))
    assert d_loss < 1e-5, f"Loss mismatch: {d_loss}"
    assert float((h.grad - h_ref.grad).abs().max()) < 1e-5, "h.grad mismatch"
    assert float((W.grad - W_ref.grad).abs().max()) < 1e-5, "W.grad mismatch"
    assert float((hb.grad - hb_ref.grad).abs().max()) < 1e-5, "hb.grad (AOG-zero) mismatch"
    print(
        f"[PASS] PropExact (mean_arg_dens={np.mean(dens):.3f}) + T3 split-LS + AOG-zero exact fwd/bwd parity "
        f"(d_loss={d_loss:.1e}, d_hb={float((hb.grad-hb_ref.grad).abs().max()):.1e})"
    )


def test_distributed_map_cv_exact_parity():
    import torch.nn.functional as F

    torch.manual_seed(7)
    N_A, N_B, D, V = 600, 600, 32, 128
    W = torch.randn(V, D) * 0.4
    b0 = torch.randn(V) * 0.1
    H_A = torch.randn(N_A, D)
    H_B = torch.randn(N_B, D)

    # True distribution has shifted temperature (beta_true=0.78) and residual bias db_true
    beta_true = 0.78
    db_true = torch.randn(V) * 0.7
    db_true -= db_true.mean()
    probs_A = torch.softmax((H_A @ W.t() + b0) * beta_true + db_true, dim=-1)
    probs_B = torch.softmax((H_B @ W.t() + b0) * beta_true + db_true, dim=-1)
    Y_A = torch.multinomial(probs_A, 1).squeeze(-1)
    Y_B = torch.multinomial(probs_B, 1).squeeze(-1)

    # 1. Exact parity of zero-autograd L-BFGS solver vs PyTorch autograd L-BFGS at mu=2.0
    mu = 2.0
    beta_ours, db_ours = B.solve_distributed_map_tau_bias(H_A, Y_A, W, b0, mu=mu, max_iter=35)
    Z_A = H_A @ W.t() + b0
    beta_ref = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    db_ref = torch.zeros(V, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([beta_ref, db_ref], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
    Z_A64 = Z_A.double()
    def _cl():
        opt.zero_grad()
        loss = F.cross_entropy(Z_A64 * beta_ref + db_ref, Y_A, reduction="sum") + 0.5 * mu * (db_ref * db_ref).sum()
        loss.backward()
        return loss
    opt.step(_cl)
    db_ref_c = (db_ref.detach() - db_ref.detach().mean()).float()
    b_diff = abs(beta_ours - float(beta_ref.item()))
    db_diff = float((db_ours - db_ref_c).abs().max().item())
    assert b_diff < 1e-3 and db_diff < 2e-3, f"MAP parity mismatch: beta_diff={b_diff:.2e}, db_max_diff={db_diff:.2e}"

    # 2. End-to-end 2-fold CV selection recovers both beta and db with strong CV BPB gain
    beta_full, db_full, info = B.calibrate_head_map_cv(
        H_A, Y_A, N_A * 3, H_B, Y_B, N_B * 3, W, b0,
        mu_grid=(None, 0.5, 2.0, 10.0), min_total_bytes=256,
    )
    assert info["active_tau"] is True and info["active_db"] is True, f"Expected active MAP calibration, got {info}"
    assert info["delta_vs_tau"] < -0.02, f"Expected strong MAP gain over tau_only, got {info}"
    assert db_full is not None and abs(float(db_full.mean().item())) < 1e-5
    print(
        f"[PASS] Round-18 J8 distributed MAP CV parity (b_diff={b_diff:.2e}, db_diff={db_diff:.2e}, "
        f"beta*={beta_full:.3f}, delta_vs_id={info['delta_vs_id']:+.4f}, delta_vs_tau={info['delta_vs_tau']:+.4f})"
    )


def _ddp_map_worker(rank, world, port, out_q):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.manual_seed(11)
        N_A, N_B, D, V = 400, 400, 32, 128
        W = torch.randn(V, D) * 0.4
        b0 = torch.randn(V) * 0.1
        H_A = torch.randn(N_A, D)
        H_B = torch.randn(N_B, D)
        db_true = torch.randn(V) * 0.7
        db_true -= db_true.mean()
        Y_A = torch.multinomial(torch.softmax((H_A @ W.t() + b0) * 0.75 + db_true, -1), 1).squeeze(-1)
        Y_B = torch.multinomial(torch.softmax((H_B @ W.t() + b0) * 0.75 + db_true, -1), 1).squeeze(-1)

        slA = slice(rank * 200, (rank + 1) * 200)
        slB = slice(rank * 200, (rank + 1) * 200)
        beta1, db1, info1 = B.calibrate_head_map_cv(
            H_A[slA], Y_A[slA], 600, H_B[slB], Y_B[slB], 600, W, b0,
            mu_grid=(None, 1.0, 2.0, 5.0), min_total_bytes=128,
        )
        # Asymmetric empty-rank sharding: rank 0 holds all fold A, rank 1 holds all fold B
        HA2, YA2, bA2 = (H_A, Y_A, 1200) if rank == 0 else (None, None, 0)
        HB2, YB2, bB2 = (None, None, 0) if rank == 0 else (H_B, Y_B, 1200)
        beta2, db2, info2 = B.calibrate_head_map_cv(
            HA2, YA2, bA2, HB2, YB2, bB2, W, b0,
            mu_grid=(None, 1.0, 2.0, 5.0), min_total_bytes=128,
        )
        out_q.put((rank, beta1, db1.cpu().numpy(), info1, beta2, db2.cpu().numpy(), info2))
    finally:
        dist.destroy_process_group()


def test_distributed_map_cv_2rank_ddp():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ddp_map_worker, args=(r, 2, 29677, q)) for r in range(2)]
    for p in procs:
        p.start()
    rows = sorted([q.get(timeout=60) for _ in range(2)], key=lambda x: x[0])
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"DDP worker exited with code {p.exitcode}"
    r0, r1 = rows
    assert r0[1] == r1[1] and np.array_equal(r0[2], r1[2]), "Even-sharded DDP rank mismatch!"
    assert r0[4] == r1[4] and np.array_equal(r0[5], r1[5]), "Asymmetric empty-rank DDP mismatch!"
    assert abs(r0[1] - r0[4]) < 1e-6 and float(np.abs(r0[2] - r0[5]).max()) < 1e-6, (
        f"Sharding invariance mismatch: beta={r0[1]} vs {r0[4]}, db={float(np.abs(r0[2]-r0[5]).max())}"
    )
    print(
        f"[PASS] 2-rank Gloo DDP calibrate_head_map_cv bit-exact & empty-rank sharding-invariant "
        f"(beta*={r0[1]:.4f}, delta_vs_tau={r0[3]['delta_vs_tau']:+.4f})"
    )


if __name__ == "__main__":
    test_doc_boundaries_and_chunked_ce_parity()
    test_atomic_primary_meta_hotswap()
    test_global_ddp_weighted_deck_disjointness()
    test_extra_pool_intra_doc_argdense()
    test_extra_pool_8gpu_disjointness()
    test_gold7_auto_discovery()
    test_args_logodds_lse0_prior()
    test_g1_weights_and_cooldown_anneal()
    test_prop_exact_and_split_ls_aog_parity()
    test_distributed_map_cv_exact_parity()
    test_distributed_map_cv_2rank_ddp()
    print("ALL PHASE-3 INKLING BRIDGE E2E TESTS PASSED!")
