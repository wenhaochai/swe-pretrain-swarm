"""End-to-end 8-rank DDP + unit + scorer verification for exp12 1-pass Inkling 2 Mini + Group B."""
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import numpy as np
import torch
import torch.nn.functional as F

RECIPE_DIR = "/workspace/exp12_dsir_domain_match/recipe"
sys.path.insert(0, RECIPE_DIR)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_shelved_and_dev_hygiene():
    shelved_re = re.compile(
        r"rendercopy|fit_pointer|copy_mixer|copy_engine|copysam|suffix_prior|dyneval|dynamic_eval|\bpointer\w*",
        re.IGNORECASE,
    )
    bad = []
    for fn in sorted(os.listdir(RECIPE_DIR)):
        p = os.path.join(RECIPE_DIR, fn)
        if not os.path.isfile(p):
            continue
        txt = open(p, "r", encoding="utf-8", errors="ignore").read()
        for m in shelved_re.finditer(txt):
            # Ignore generic English words or C-pointer phrases if any; check strictly!
            bad.append((fn, m.group(0)))
        if "/data/dev" in txt:
            bad.append((fn, "/data/dev"))
        if "sys.modules[__name__]" in txt and fn == "model.py":
            bad.append((fn, "sys.modules[__name__]"))
    assert not bad, f"Hygiene failures: {bad}"
    print("[PASS] 1. Hygiene: 0 shelved matches, 0 /data/dev refs, 0 sys.modules[__name__] in model.py")


def test_fused_ce_with_bias():
    import cuda_kernels as CK

    torch.manual_seed(42)
    N, D, V = 37, 64, 128
    for mode in ("none", "frozen", "learnable"):
        h1 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
        W1 = torch.randn(V, D, dtype=torch.float32, requires_grad=True)
        b1 = None if mode == "none" else torch.randn(V, dtype=torch.float32, requires_grad=(mode == "learnable"))
        tgt = torch.randint(0, V, (N,), dtype=torch.long)
        w = torch.rand(N, dtype=torch.float32)
        w[0] = 0.0
        amask = torch.zeros(N, dtype=torch.float32)
        amask[1:10] = 1.0
        w_sum = w.sum()
        ws = CK.DenseBF16CEWorkspace(16, V, D, torch.device("cpu"))

        # Reference eager
        h2 = h1.detach().clone().requires_grad_(True)
        W2 = W1.detach().clone().requires_grad_(True)
        b2 = None if b1 is None else b1.detach().clone().requires_grad_(mode == "learnable")
        logits_ref = F.linear(h2, W2, b2)
        ce_ref = F.cross_entropy(logits_ref, tgt, reduction="none")
        loss_ref = (ce_ref * w).sum() / w_sum
        loss_ref.backward()

        # FusedDenseBF16CE (CPU path)
        loss_f = CK.FusedDenseBF16CE.apply(
            h1, W1, tgt, w, amask, w_sum, None, 1.0, ws, None, None, None, None, 0.0, True, b1
        )
        loss_f.backward()

        err_l = abs(float(loss_f.item()) - float(loss_ref.item()))
        err_h = float((h1.grad - h2.grad).abs().max().item())
        err_W = float((ws.gW_fp32 - W2.grad).abs().max().item())
        assert err_l < 1e-5, f"mode={mode} loss err={err_l}"
        assert err_h < 1e-5, f"mode={mode} dh err={err_h}"
        assert err_W < 1e-5, f"mode={mode} dW err={err_W}"
        if mode == "frozen":
            assert b1.grad is None, "frozen bias should have grad=None"
        elif mode == "learnable":
            err_b = float((b1.grad - b2.grad).abs().max().item())
            assert err_b < 1e-5, f"mode={mode} db err={err_b}"
    print("[PASS] 2. FusedDenseBF16CE bias parity (none / frozen / learnable) < 1e-5")


def test_extra_pass_gate_and_optimizer():
    import groupb_data as GB
    import model as M
    import optim_zero1 as OZ

    # Pass gate math
    pool = GB.ExtraShardPool(
        mode="curated", rank=0, world=1, seed=0,
        body_p=0.45, t0_share=0.75, anneal_start=0.72, zero_frac=0.78,
        pass_gate_full=0.80, pass_gate_width=0.15,
    )
    pool._shards[0].append(("dummy_t0",))
    pool._shards[1].append(("dummy_t1",))
    pool.set_t_frac(0.30)
    pool.set_prim_pass_frac(0.50)
    assert pool.pass_gate_mult() == 0.0 and pool.current_probs() == (0.0, 0.0)
    pool.set_prim_pass_frac(0.65)
    assert abs(pool.pass_gate_mult() - 0.0) < 1e-9
    pool.set_prim_pass_frac(0.725)
    assert abs(pool.pass_gate_mult() - 0.5) < 1e-6
    p0, p1 = pool.current_probs()
    assert abs((p0 + p1) - 0.225) < 1e-6
    pool.set_prim_pass_frac(0.85)
    assert abs(pool.pass_gate_mult() - 1.0) < 1e-9
    p0, p1 = pool.current_probs()
    assert abs((p0 + p1) - 0.45) < 1e-6
    pool.set_t_frac(0.78)
    assert pool.current_probs() == (0.0, 0.0)

    # Exact micro-averaged proportional window sampling (alpha=0.15) unit checks
    scores = [0, 50, 200, 750]
    mean_sc = sum(scores) / len(scores)
    wts = np.array([s + 0.15 * mean_sc for s in scores], dtype=np.float64)
    p_exact = wts / wts.sum()
    counts = np.zeros(len(scores), dtype=np.int64)
    N_draw = 40000
    for i in range(N_draw):
        w = GB._sample_prop_window(scores, 0.15, GB._splitmix64_u01(12345, i))
        counts[w] += 1
    p_emp = counts / float(N_draw)
    max_err = float(np.max(np.abs(p_emp - p_exact)))
    assert max_err < 0.006, f"prop window distribution mismatch: emp={p_emp} exact={p_exact} err={max_err}"
    # Edge cases: all-zero fallback to uniform, single window
    z_cnt = np.zeros(4, dtype=np.int64)
    for i in range(4000):
        z_cnt[GB._sample_prop_window([0, 0, 0, 0], 0.15, GB._splitmix64_u01(77, i))] += 1
    assert np.all(z_cnt > 800), f"all-zero fallback not uniform: {z_cnt}"
    assert GB._sample_prop_window([123], 0.15, 0.5) == 0

    # Primary build_block_arg_cs + build_eval_aligned_bins_golden proportional sampling check
    T_p = 1024
    # 1 long doc of length 3072 -> n_win=5 (w=0:[0,1024), w=1:[512,1536), w=2:[1024,2048), w=3:[1536,2560), w=4:[2048,3072))
    cats_p = np.zeros(3072, dtype=np.uint8)
    cats_p[2304:3072] = 7  # concentrate <tool_args> in final window (w=4)
    offs_p = np.array([[0, 3072]], dtype=np.int64)
    blk_cs = GB.build_block_arg_cs(cats_p, block=256)
    win_hits = [0] * 5
    for ep in range(400):
        bins_p = GB.build_eval_aligned_bins_golden(
            offs_p, T_p, one_win_per_sess=True, sess_hashes=np.array([99], dtype=np.int64),
            ctx_warmup=256, epoch=ep, golden_part_tile=False,
            arg_blk_cs=blk_cs, arg_blk=256, prop_alpha=0.15,
        )
        _, a_lo, a_hi, _ = bins_p[0][0]
        assert a_hi - a_lo == T_p
        win_hits[a_lo // 512] += 1
    assert win_hits[4] > 3 * win_hits[0], f"primary prop sampling failed to upweight dense window: {win_hits}"
    assert win_hits[0] > 0, f"primary prop sampling collapsed sparse window to 0: {win_hits}"

    # ExtraShardPool exact proportional sampling across body + cooldown
    with tempfile.TemporaryDirectory(prefix="exp12_prop_") as ptmp:
        tok_p = os.path.join(ptmp, "s.tok.bin")
        cat_p = os.path.join(ptmp, "s.cat.bin")
        off_p = os.path.join(ptmp, "s.off.npy")
        np.full(3072, 10, dtype=np.uint16).tofile(tok_p)
        cats_p.tofile(cat_p)
        np.save(off_p, offs_p)
        epool = GB.ExtraShardPool(
            mode="curated_anneal", rank=0, world=1, seed=7,
            body_p=0.45, t0_share=0.55, anneal_start=0.72, zero_frac=0.78,
            ctx_warmup=256, argdense_k=1, prop_alpha=0.15,
        )
        added = epool.add_shards([{
            "prefix": "p0", "tier": 0, "shard_idx": 0,
            "tok_path": tok_p, "cat_path": cat_p, "off_path": off_p,
            "n_toks": 3072, "tok_dtype": "u16",
        }])
        assert added == 1 and epool._shards[0][0]["arg_cs"] is not None
        for tf in (0.30, 0.80):  # active in both body and cooldown
            epool.set_t_frac(tf)
            dense_draws = 0
            for _ in range(200):
                _, c_bin, el_bin = epool.sample_bin(0, T_p, bos_id=1, eos_id=2)
                if int(((c_bin == 7) & el_bin).sum()) > 200:
                    dense_draws += 1
            assert dense_draws > 110, f"extra prop sampling at t_frac={tf} too few dense draws: {dense_draws}/200"

    # WSD 78% linear LR+momentum decay check (`stable_end = 1 - wsd_decay = 0.22`, matching nanotb/399 0.14028 & 415 0.14274)
    import train as T
    lr_early, _, mcd_early = T.clock_wsd_schedule(step=500, t_frac=0.15, peak_lr=0.01)
    lr_mid, _, mcd_mid = T.clock_wsd_schedule(step=500, t_frac=0.61, peak_lr=0.01)
    lr_end, _, mcd_end = T.clock_wsd_schedule(step=500, t_frac=0.95, peak_lr=0.01)
    assert abs(lr_early - 0.01) < 1e-9 and mcd_early == 0.0, f"WSD early wrong! t=0.15 lr={lr_early} mcd={mcd_early}"
    assert 0.0045 < lr_mid < 0.0056 and abs(mcd_mid - 0.5) < 0.02, f"WSD mid wrong! t=0.61 lr={lr_mid} mcd={mcd_mid}"
    assert 0.0005 < lr_end < 0.0012 and mcd_end > 0.90, f"WSD end wrong! t=0.95 lr={lr_end} mcd={mcd_end}"

    # Group B StageLoader primary cursor-skip fix (#fba50d8, #45d917c):
    # Verify that extra/ draws NEVER skip primary bins on a rank (100% consecutive primary coverage).
    T_sl, B_sl, world_sl, n_bins_sl = 32, 2, 1, 16
    toks_sl = np.empty(n_bins_sl * T_sl, dtype=np.int32)
    for bi in range(n_bins_sl):
        toks_sl[bi * T_sl: (bi + 1) * T_sl] = 100 + bi  # unique tag token per primary bin
    cats_sl = np.full(n_bins_sl * T_sl, 7, dtype=np.uint8)
    bins_sl = [[(bi, bi * T_sl, (bi + 1) * T_sl, 0)] for bi in range(n_bins_sl)]
    sbounds_sl = [0, n_bins_sl]
    costs_sl = np.ones(n_bins_sl, dtype=np.float64)
    ep_cache_sl = {(T_sl, 0): (bins_sl, sbounds_sl, costs_sl)}

    class _DummyExtraPool:
        def current_probs(self):
            return (0.45, 0.0)
        def sample_bin(self, tier, T_b, bos_id, eos_id):
            return (
                np.full(T_b, 999, dtype=np.int64),
                np.full(T_b, 7, dtype=np.uint8),
                np.ones(T_b, dtype=bool),
            )

    sl_dev = torch.device("cpu")
    loader_sl = T.StageLoader(
        toks_sl, cats_sl, T=T_sl, B=B_sl, rank=0, world=world_sl, data_seed=77,
        bos_id=1, eos_id=2, work_match_block=4, epoch_cache=ep_cache_sl,
        pack_fn=lambda T_, ep_: (bins_sl, sbounds_sl, costs_sl),
        extra_pool=_DummyExtraPool(),
    )
    expected_order = [100 + int(b) for b in loader_sl._perm]
    seen_prim_tags = []
    seen_extra = 0
    for _ in range(25):  # 50 bins drawn (~55% primary -> ~27 primary bins, wraps >1 epoch cleanly)
        ids_b, _, _, _, _, _ = loader_sl.next(sl_dev)
        ids_2d = ids_b.view(B_sl, T_sl).numpy()
        for r in range(B_sl):
            tag = int(ids_2d[r, 0])
            if tag == 999:
                seen_extra += 1
            else:
                seen_prim_tags.append(tag)
    loader_sl.stop()
    assert seen_extra >= 10 and len(seen_prim_tags) >= len(expected_order), (
        f"StageLoader test mix bad: prim={len(seen_prim_tags)} extra={seen_extra}"
    )
    assert seen_prim_tags[:len(expected_order)] == expected_order, (
        f"StageLoader skipped primary bins! got {seen_prim_tags[:len(expected_order)]} vs {expected_order}"
    )

    # Optimizer accounting with frozen vs learnable lm_head.bias + BoundaryLexMixV ve_proj bucketing
    for learnable_hb in (False, True):
        cfg = dict(
            M.CONFIG,
            vocab=512, hidden=128, inter=256, layers=6, heads=4, kv_heads=2, head_dim=32,
            seq_len=64, sliding_window_size=16, d_rel=8, rel_extent=8,
            loop_num_passes=1, loop_start=0, loop_end=6, n_layers_per_attn_res_block=3,
            full_attn_every=6, full_attn_offset=3,
            sublayer_scale=True, use_smear=True, use_blexmixv=True, blex_every=3, blex_gate_dim=16,
            emb_sqrtD=False, indep_head=True, use_head_bias=True,
        )
        m = M.Inkling2Mini(cfg)
        m.init_weights(42)
        m.lm_head.bias.requires_grad_(learnable_hb)
        opt = OZ.ShardedInklingMuonH(m, rank=0, world=1, horizon_b2=True)
        # ve_proj has shape (KV*hd, D) = (64, 128), matching k_proj and v_proj!
        kv_bucket_len = len(opt.groups[(64, 128)])
        # 6 layers * (k_proj + v_proj) + 1 blex layer (L3; L0 already sees x0 directly) * ve_proj = 13
        assert kv_bucket_len == 13, f"Expected 13 matrices in (64,128) bucket, got {kv_bucket_len}"
        hb_in_adam = any(p is m.lm_head.bias for p in opt.non_2d)
        assert hb_in_adam == learnable_hb, f"learnable_hb={learnable_hb} but hb_in_adam={hb_in_adam}"
    print("[PASS] 3. ExtraShardPool pass-gate + ShardedInklingMuonH bucketing & frozen/learnable head_bias")


def test_fourier_split_band_parity():
    import inkling_attn_fourier as IAF
    import model as M

    torch.manual_seed(77)
    N, H, KV, hd, d_rel = 48, 4, 2, 16, 8
    rel_ext, near_win, nfreq, window = 16, 6, 4, 16
    cu = torch.tensor([0, 19, 31, N], dtype=torch.int32)
    doc_start, doc_end, _, _, _, _ = M.build_doc_meta(cu, N, 8192, 0.1)

    for is_sliding in (True, False):
        q1 = torch.randn(N, H, hd, dtype=torch.float32, requires_grad=True)
        k1 = torch.randn(N, KV, hd, dtype=torch.float32, requires_grad=True)
        v1 = torch.randn(N, KV, hd, dtype=torch.float32, requires_grad=True)
        r1 = torch.randn(N, H, d_rel, dtype=torch.float32, requires_grad=True)
        w1 = torch.randn(rel_ext, d_rel, dtype=torch.float32, requires_grad=True)
        s1 = torch.randn(N, H, dtype=torch.float32, requires_grad=True)

        q2, k2, v2, r2, w2, s2 = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, r1, w1, s1)]
        doc_start._split_band_pack = {}
        out_f = IAF.inkling_attn_fourier(
            q1, k1, v1, r1, w1, s1, doc_start, doc_end,
            is_sliding=is_sliding, window=window, rel_ext=rel_ext, near_win=near_win, nfreq=nfreq,
        )
        w_proj = IAF.projected_rel_proj(w2, near_win, nfreq)
        out_ref = M.inkling_attn_ref(q2, k2, v2, r2, w_proj, s2, cu, is_sliding, window, rel_ext)

        dout = torch.randn_like(out_f)
        out_f.backward(dout)
        out_ref.backward(dout)

        err_o = float((out_f - out_ref).abs().max().item())
        err_g = max(
            float((a.grad - b.grad).abs().max().item())
            for a, b in ((q1, q2), (k1, k2), (v1, v2), (r1, r2), (w1, w2), (s1, s2))
        )
        assert err_o < 1e-4, f"sliding={is_sliding} fwd err={err_o}"
        assert err_g < 1e-4, f"sliding={is_sliding} bwd err={err_g}"
    print("[PASS] 4. Orthonormal DCT-II Split-Band Fourier attention fwd+bwd parity (sliding & full, multi-doc) < 1e-4")


def test_8rank_ddp_and_scorer_isolation():
    # Build tiny synthetic dataset strictly under /tmp (never touches /data/dev!)
    with tempfile.TemporaryDirectory(prefix="exp12_verify_") as tmp:
        data_dir = os.path.join(tmp, "data")
        train_dir = os.path.join(data_dir, "train")
        out_dir = os.path.join(tmp, "out")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        os.symlink("/data/tokenizer", os.path.join(data_dir, "tokenizer"))

        # Encode 48 synthetic agentic trajectories into train/tokens.bin + train/offsets.npy
        from tokenizers import Tokenizer
        src_tok = Tokenizer.from_file("/data/tokenizer/tokenizer.json")
        all_ids = []
        offs = []
        cur = 0
        for i in range(48):
            repo = f"org/repo_{i % 6}"
            sys_body = (
                "You are a careful, thorough coding assistant. Always inspect repository files, "
                "reproduce bugs with targeted tests, verify every patch cleanly, and keep edits minimal "
                "and idiomatic. Use bash tools responsibly and verify exit codes after every command. "
                "Never modify unrelated modules or skip regression suites."
            )
            txt = (
                f"<|start_header_id|>system<|end_header_id|>\n\n{sys_body}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\nFix bug #{i} in {repo} src/mod_{i % 5}.py and run tests.<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n<think>\nInspecting src/mod_{i % 5}.py now.\n</think>\n"
                f"<tool_call>\n{{\"name\": \"bash\", \"arguments\": {{\"command\": \"python3 -m pytest tests/test_{i % 5}.py -k case_{i}\"}}}}\n</tool_call><|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\nPASSED tests/test_{i % 5}.py::case_{i}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\nDone fixing bug #{i} in {repo}.<|eot_id|>"
            ) * 2
            ids_i = src_tok.encode(txt, add_special_tokens=False).ids
            all_ids.extend(ids_i)
            offs.append((cur, cur + len(ids_i)))
            cur += len(ids_i)
        np.array(all_ids, dtype=np.uint32).tofile(os.path.join(train_dir, "tokens.bin"))
        np.save(os.path.join(train_dir, "offsets.npy"), np.array(offs, dtype=np.int64))

        port = find_free_port()
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=8",
            "--rdzv_backend=static",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir,
            "--out", out_dir,
            "--target_train_wall", "120",
            "--max_steps", "4",
            "--target_vocab", "512",
            "--hidden", "128",
            "--mlp_dim", "256",
            "--layers", "6",
            "--loop_start", "0",
            "--loop_end", "6",
            "--loop_passes", "1",
            "--attn_res_block", "3",
            "--heads", "4",
            "--kv_heads", "2",
            "--head_dim", "32",
            "--d_rel", "8",
            "--rel_extent", "8",
            "--fourier_rel_near", "4",
            "--fourier_rel_freqs", "2",
            "--sliding_window", "16",
            "--full_attn_every", "6",
            "--full_attn_offset", "3",
            "--sublayer_scale", "1",
            "--use_smear", "1",
            "--use_blexmixv", "1",
            "--blex_every", "3",
            "--blex_gate_dim", "16",
            "--emb_sqrtD", "0",
            "--indep_head", "1",
            "--head_bias_mode", "sqrt_repo_frozen",
            "--seq_len", "64",
            "--prog_3stage", "0",
            "--batch", "8",
            "--stage3_double_batch", "0",
            "--extra_mode", "off",
            "--compile", "0",
            "--preflight", "0",
            "--swa_k", "2",
            "--temp_cal", "1",
            "--holdout_docs", "12",
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["GLOO_SOCKET_IFNAME"] = "lo"
        env["MASTER_ADDR"] = "127.0.0.1"
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
        except subprocess.TimeoutExpired as e:
            print("TIMEOUT STDOUT:\n", (e.stdout or b"").decode("utf-8", "ignore")[-3000:] if isinstance(e.stdout, bytes) else str(e.stdout or "")[-3000:])
            print("TIMEOUT STDERR:\n", (e.stderr or b"").decode("utf-8", "ignore")[-3000:] if isinstance(e.stderr, bytes) else str(e.stderr or "")[-3000:])
            raise
        if res.returncode != 0:
            print("STDOUT:\n", res.stdout[-3000:])
            print("STDERR:\n", res.stderr[-3000:])
            raise RuntimeError(f"8-rank DDP smoke run failed with rc={res.returncode}")

        assert os.path.exists(os.path.join(out_dir, "model.pt")), "model.pt missing"
        assert os.path.exists(os.path.join(out_dir, "config.json")), "config.json missing"
        cfg = json.load(open(os.path.join(out_dir, "config.json")))
        ts = cfg["train_summary"]
        assert ts["steps"] == 4, f"Expected 4 steps, got {ts['steps']}"
        assert ts["head_bias_mode"] == "sqrt_repo_frozen"
        assert cfg["model"]["full_attn_offset"] == 3
        assert cfg["model"]["use_blexmixv"] is True
        assert cfg["model"]["use_smear"] is True
        assert cfg["model"]["sublayer_scale"] is True
        assert cfg["model"]["emb_sqrtD"] is False
        assert cfg["model"]["indep_head"] is True
        assert cfg["model"]["use_head_bias"] is True
        assert cfg["model"]["fourier_rel_near"] == 4
        assert cfg["model"]["fourier_rel_freqs"] == 2
        assert ts["fourier_rel_near"] == 4
        assert ts["fourier_rel_freqs"] == 2

        # Scorer Import Rule: load model.py strictly via spec_from_file_location('x', ...)
        spec = importlib.util.spec_from_file_location("x", os.path.join(RECIPE_DIR, "model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        M_loaded = mod.load(out_dir, torch.device("cpu"))

        sample = (
            "<|start_header_id|>system<|end_header_id|>\n\n"
            "You are a careful, thorough coding assistant. Always inspect repository files, "
            "reproduce bugs with targeted tests, verify every patch cleanly, and keep edits minimal "
            "and idiomatic. Use bash tools responsibly and verify exit codes after every command. "
            "Never modify unrelated modules or skip regression suites.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nRun pytest<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"pytest\"}}\n</tool_call><|eot_id|>"
        )
        ids = M_loaded.tokenize(sample)
        assert M_loaded.detokenize(ids) == sample, "detokenize roundtrip failed"
        offs = M_loaded.token_offsets(sample)
        assert len(offs) == len(ids), "token_offsets length mismatch"
        assert any(len(k) >= 256 for k in M_loaded.tok.special_tokens), "SystemBodyMacro did not discover >=256-char recurring system body!"

        # Statelessness check across repeated, intervening & inference_mode calls (Spec 8.2: ids shape [B, T])
        t1 = torch.tensor([ids], dtype=torch.long)
        t2 = torch.tensor([ids[: max(4, len(ids) // 2)]], dtype=torch.long)
        with torch.inference_mode():
            lg1_inf = M_loaded.logits(t1).clone()
        lg1 = M_loaded.logits(t1)
        _ = M_loaded.logits(t2)
        lg1_again = M_loaded.logits(t1)
        stateless_err = max(
            float((lg1 - lg1_again).abs().max().item()),
            float((lg1 - lg1_inf).abs().max().item()),
        )
        assert stateless_err == 0.0, f"stateless_err={stateless_err}"

        # Causality check: mutate last token, earlier logits must be bit-identical
        t1_mut = t1.clone()
        t1_mut[0, -1] = (int(t1_mut[0, -1]) + 1) % 512
        lg_mut = M_loaded.logits(t1_mut)
        causal_err = float((lg1[:, :-1] - lg_mut[:, :-1]).abs().max().item())
        assert causal_err <= 1e-5, f"causal_err={causal_err}"

        # Verify tau_star folding math with head bias
        tau = 1.15
        sd = M_loaded.model.state_dict()
        assert "lm_head.bias" in sd
        lg_before = M_loaded.logits(t1).float()
        with torch.no_grad():
            M_loaded.model.lm_head.weight.mul_(1.0 / tau)
            M_loaded.model.lm_head.bias.mul_(1.0 / tau)
        lg_after = M_loaded.logits(t1).float()
        fold_err = float((lg_after - lg_before / tau).abs().max().item())
        assert fold_err < 1e-4, f"tau folding err with bias={fold_err}"

        print(
            f"[PASS] 5. 8-rank Gloo DDP teardown + isolated scorer load (incl. inference_mode): "
            f"steps={ts['steps']} prim_pass={ts['prim_pass_frac']} "
            f"stateless={stateless_err:.1e} causal={causal_err:.1e} tau_fold={fold_err:.1e}"
        )

        # Test 6 (RECENT_FAILURES N2): exercise exact `--max_steps 0` wall-clock production branch (2 ranks)
        out_dir2 = os.path.join(tmp, "out_wall")
        os.makedirs(out_dir2, exist_ok=True)
        port2 = find_free_port()
        cmd2 = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=2",
            "--rdzv_backend=static",
            "--master_addr=127.0.0.1",
            f"--master_port={port2}",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir,
            "--out", out_dir2,
            "--target_train_wall", "22",
            "--post_reserve_s", "2",
            "--max_steps", "0",
            "--target_vocab", "512",
            "--hidden", "64",
            "--mlp_dim", "128",
            "--layers", "6",
            "--loop_start", "0",
            "--loop_end", "6",
            "--loop_passes", "1",
            "--attn_res_block", "3",
            "--heads", "4",
            "--kv_heads", "2",
            "--head_dim", "16",
            "--d_rel", "8",
            "--rel_extent", "8",
            "--fourier_rel_near", "4",
            "--fourier_rel_freqs", "2",
            "--sliding_window", "16",
            "--full_attn_every", "6",
            "--full_attn_offset", "3",
            "--sublayer_scale", "1",
            "--use_smear", "1",
            "--use_blexmixv", "1",
            "--blex_every", "3",
            "--blex_gate_dim", "16",
            "--blex_gate_bias", "-4.0",
            "--emb_sqrtD", "0",
            "--indep_head", "1",
            "--head_bias_mode", "sqrt_repo_frozen",
            "--seq_len", "64",
            "--prog_3stage", "0",
            "--batch", "4",
            "--stage3_double_batch", "0",
            "--extra_mode", "off",
            "--compile", "0",
            "--preflight", "0",
            "--swa_k", "2",
            "--temp_cal", "1",
            "--holdout_docs", "12",
        ]
        res2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=240, env=env)
        if res2.returncode != 0:
            print("WALL STDOUT:\n", res2.stdout[-3000:])
            print("WALL STDERR:\n", res2.stderr[-3000:])
            raise RuntimeError(f"2-rank max_steps=0 wall-clock preflight failed with rc={res2.returncode}")
        cfg2 = json.load(open(os.path.join(out_dir2, "config.json")))
        ts2 = cfg2["train_summary"]
        assert ts2["steps"] >= 1, f"Expected >=1 step in wall-clock mode, got {ts2['steps']}"
        assert os.path.exists(os.path.join(out_dir2, "model.pt"))
        print(
            f"[PASS] 6. 2-rank Gloo DDP `--max_steps 0` wall-clock branch (RECENT_FAILURES N2): "
            f"steps={ts2['steps']} wall_s={ts2['wall_s']}"
        )


if __name__ == "__main__":
    test_shelved_and_dev_hygiene()
    test_fused_ce_with_bias()
    test_extra_pass_gate_and_optimizer()
    test_fourier_split_band_parity()
    test_8rank_ddp_and_scorer_isolation()
    print("ALL EXP12 VERIFICATION TESTS PASSED!")
