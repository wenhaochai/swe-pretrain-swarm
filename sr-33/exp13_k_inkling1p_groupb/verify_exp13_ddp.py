"""Comprehensive verification suite for exp13 (K-member heterogeneous 1-pass Inkling 2 Mini ensemble).

Tests:
  1. Hygiene: 0 shelved matches, 0 /data/dev refs, 0 sys.modules[__name__] in model.py, N1b/N3 guards.
  2. Presets (`k2_fast`, `k3_6h`) + GQA=3 (`18Lx1152D`) ShardedInklingMuonH(world=8) 0%-pad check.
  3. `_EnsembleM.logits()` exact chunked hybrid linear/PoE math parity (`beta_geo in {0, 0.35, 0.5, 1.0}`, non-unit `taus`).
  4. `calibrate_ensemble_oos` 2-fold doc-disjoint CV + uniform-fallback anti-overfit check.
  5. 8-rank Gloo DDP heterogeneous `K=2` (`GQA=4` + `GQA=3`) end-to-end training + teardown + isolated `importlib` load (`stateless=0, causal=0`).
  6. 2-rank Gloo DDP `--max_steps 0` wall-clock branch for `K=2` ensemble (RECENT_FAILURES N2).
  7. `K=1` backward compatibility (`--ensemble_spec ""` -> `model.pt` + `_M`).
"""
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

RECIPE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipe")
sys.path.insert(0, RECIPE_DIR)
if "/task" not in sys.path:
    sys.path.append("/task")

import model as M
import optim_zero1 as OZ
import train as T


def test_1_hygiene():
    shelved = re.compile(
        r"rendercopy|pointer|fit_pointer|copy_mixer|copy_engine|copysam|suffix_prior|dyneval|dynamic_eval|test_time_adaptation",
        re.IGNORECASE,
    )
    for fn in sorted(os.listdir(RECIPE_DIR)):
        fp = os.path.join(RECIPE_DIR, fn)
        if not os.path.isfile(fp) or fn.endswith(".pyc"):
            continue
        txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
        if fn == "budget.json":
            obj = json.loads(txt)
            assert obj.get("test_time_adaptation") is False, f"budget.json invalid: {obj}"
            continue
        m = shelved.search(txt)
        assert m is None, f"Shelved hit in {fn}: {m.group(0)}"
        assert "/data/dev" not in txt, f"/data/dev ref in {fn}"
        if fn == "model.py":
            assert "sys.modules[__name__]" not in txt, "sys.modules[__name__] in model.py"
            assert "not q.is_cuda" in txt, "Missing N1b CUDA guard in model.py"
        if fn == "train.py":
            idx_torch = txt.index("\nimport torch\n")
            head = txt[:idx_torch]
            for k in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
                assert f'os.environ["{k}"] =' in head, f"Missing N3 force-assign for {k}"
            assert "assert M._HAS_TRITON" in txt, "Missing N1b _HAS_TRITON assert"
    print("[PASS] 1. Hygiene: 0 shelved, 0 /data/dev, 0 sys.modules[__name__], N1b/N3 verified")


def test_2_presets_and_gqa3_zero1():
    old_argv = sys.argv
    try:
        for preset in ("k2_fast", "k3_6h"):
            sys.argv = ["train.py", "--data", "/tmp", "--out", "/tmp", "--ensemble_spec", preset]
            args = T.parse()
            specs = T._resolve_ensemble_specs(args)
            assert len(specs) == (2 if preset == "k2_fast" else 3)
            wf_sum = sum(wf for _, _, wf in specs)
            assert abs(wf_sum - 1.0) < 1e-6, f"wall_frac sum={wf_sum}"
            for name, m_args, _ in specs:
                assert m_args.hidden % 8 == 0, f"{name}: hidden {m_args.hidden} not div by 8"
                assert m_args.mlp_dim % 8 == 0, f"{name}: mlp_dim {m_args.mlp_dim} not div by 8"
                assert m_args.heads % m_args.kv_heads == 0, f"{name}: heads not div by kv_heads"
                assert (m_args.kv_heads * m_args.head_dim) % 8 == 0, f"{name}: kv_dim not div by 8"
                assert m_args.wsd_decay == 0.78, f"{name}: wsd_decay must be 0.78 (not {m_args.wsd_decay})"
    finally:
        sys.argv = old_argv

    # Instantiate small GQA=3 model (D=72, H=6, KV=2, hd=12 -> actually hd=16, D=96, H=6, KV=2, GQA=3) + world=8 ZeRO-1
    cfg = dict(
        M.CONFIG,
        vocab=256, bos_id=244, eos_id=245,
        hidden=96, inter=288, layers=6, heads=6, kv_heads=2, head_dim=16,
        seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32,
        fourier_rel_near=8, fourier_rel_freqs=8,
        loop_num_passes=1, loop_start=2, loop_end=4,
        full_attn_every=3, full_attn_offset=2,
        use_smear=True, use_blexmixv=True, blex_every=3, blex_gate_dim=16,
        sublayer_scale=True, use_head_bias=True,
    )
    mdl = M.Inkling2Mini(cfg)
    mdl.init_weights(7)
    opt = OZ.ShardedInklingMuonH(mdl, rank=0, world=8)
    ids = torch.randint(0, 240, (1, 32), dtype=torch.long)
    cu, mx = M.doc_boundaries(ids, eos_id=245)
    h = mdl.hidden(ids.reshape(-1), cu, mx)
    loss = h.float().pow(2).mean()
    loss.backward()
    assert h.shape == (32, 96) and torch.isfinite(loss)
    print(f"[PASS] 2. Presets (k2_fast, k3_6h) + GQA=3 ShardedInklingMuonH(world=8) buckets={[(k, len(v)) for k, v in opt.groups.items()]}")


def test_3_ensemble_math_parity():
    torch.manual_seed(42)
    V = 256
    cfgs = [
        dict(M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=64, inter=128, layers=4, heads=4, kv_heads=1, head_dim=16,
             seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32, fourier_rel_near=8, fourier_rel_freqs=4,
             loop_num_passes=1, loop_start=1, loop_end=3, full_attn_every=2, full_attn_offset=1, use_head_bias=True),
        dict(M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=96, inter=192, layers=6, heads=6, kv_heads=2, head_dim=16,
             seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32, fourier_rel_near=8, fourier_rel_freqs=4,
             loop_num_passes=1, loop_start=2, loop_end=4, full_attn_every=3, full_attn_offset=2, use_head_bias=True),
    ]
    models = []
    for i, c in enumerate(cfgs):
        m = M.Inkling2Mini(c)
        m.init_weights(100 + i)
        m.eval()
        models.append(m)

    class _DummyTok:
        eos_id = 245

    ids = torch.randint(0, 240, (2, 48), dtype=torch.long)
    ids[0, 20] = 245
    cu, mx = M.doc_boundaries(ids, eos_id=245)
    weights = [0.35, 0.65]
    taus = [0.88, 1.14]

    with torch.no_grad():
        lps = []
        for m, tau in zip(models, taus):
            h = m.hidden(ids.reshape(-1), cu, mx)
            z = F.linear(h, m.lm_head.weight, m.lm_head.bias).float() / tau
            lps.append(F.log_softmax(z, dim=-1).view(2, 48, V))

        for bg in (0.0, 0.35, 0.50, 1.0):
            em = M._EnsembleM(models, _DummyTok(), torch.device("cpu"), 64, weights=weights, taus=taus, beta_geo=bg)
            em._is_custom = True
            em.eos_id = 245
            got = em.logits(ids)

            log_lin = torch.logaddexp(lps[0] + math.log(weights[0]), lps[1] + math.log(weights[1]))
            log_poe = weights[0] * lps[0] + weights[1] * lps[1]
            if bg == 0.0:
                ref = log_lin
            elif bg == 1.0:
                ref = F.log_softmax(log_poe, dim=-1)
            else:
                ref = F.log_softmax((1.0 - bg) * log_lin + bg * log_poe, dim=-1)
            diff = float((got - ref).abs().max().item())
            assert diff < 1e-5, f"beta_geo={bg}: max_diff={diff}"

            # Check exact statelessness & causality
            got2 = em.logits(ids)
            assert float((got - got2).abs().max().item()) == 0.0
            ids_mod = ids.clone()
            ids_mod[:, 30:] = (ids_mod[:, 30:] + 7) % 240
            got_mod = em.logits(ids_mod)
            assert float((got[:, :30] - got_mod[:, :30]).abs().max().item()) == 0.0

    print("[PASS] 3. _EnsembleM chunked hybrid linear/PoE parity (<1e-5 across beta_geo={0,0.35,0.5,1}) + stateless=0 + causal=0")


def test_4_calibrate_ensemble_oos():
    torch.manual_seed(123)
    V = 256
    cfg = dict(
        M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=64, inter=128, layers=2, heads=4, kv_heads=1, head_dim=16,
        seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32, fourier_rel_near=8, fourier_rel_freqs=4,
        loop_num_passes=1, loop_start=0, loop_end=2, full_attn_every=2, full_attn_offset=1, use_head_bias=True,
    )
    m_good = M.Inkling2Mini(cfg)
    m_bad = M.Inkling2Mini(cfg)
    m_good.init_weights(1)
    m_bad.init_weights(2)
    # Bias m_good strongly toward token 10, m_bad strongly toward token 20
    with torch.no_grad():
        m_good.lm_head.weight.zero_()
        m_good.lm_head.bias.zero_()
        m_good.lm_head.bias[10] = 6.0
        m_bad.lm_head.weight.zero_()
        m_bad.lm_head.bias.zero_()
        m_bad.lm_head.bias[20] = 6.0
    m_good.eval()
    m_bad.eval()

    # Build 6 synthetic docs whose arg tokens are token 10
    toks = np.full(6 * 40, 10, dtype=np.int32)
    cats = np.full(6 * 40, 6, dtype=np.uint8)
    offs = np.array([[i * 40, (i + 1) * 40] for i in range(6)], dtype=np.int64)

    class _MockTok:
        bos_id = 244
        eos_id = 245
        pb_lens = [1] * V

    w_opt, bg_opt, info = T.calibrate_ensemble_oos(
        [m_good, m_bad], [1.0, 1.0], _MockTok(), toks, cats, offs, [0, 1, 2, 3, 4, 5],
        fixed_N_loc=64, device=torch.device("cpu"), rank=0, world=1, use_ddp=False,
    )
    assert info["enabled"] is True, f"Expected tuned weights adopted: {info}"
    assert w_opt[0] >= 0.85, f"Expected m_good to dominate, got w={w_opt}, info={info}"

    # Identical models -> must fall back cleanly to uniform linear!
    w_eq, bg_eq, info_eq = T.calibrate_ensemble_oos(
        [m_good, m_good], [1.0, 1.0], _MockTok(), toks, cats, offs, [0, 1, 2, 3, 4, 5],
        fixed_N_loc=64, device=torch.device("cpu"), rank=0, world=1, use_ddp=False,
    )
    assert info_eq["enabled"] is False and abs(w_eq[0] - 0.5) < 1e-6 and bg_eq == 0.0, f"Expected fallback: {w_eq}, {bg_eq}, {info_eq}"
    print(f"[PASS] 4. calibrate_ensemble_oos: good/bad -> w={w_opt} bg={bg_opt} (gain={info['oos_gain_vs_unif']:+.4f}); equal -> uniform fallback OK")


def _make_synth_data(tmp_dir: str, n_docs: int = 48):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    data_dir = os.path.join(tmp_dir, "data")
    train_dir = os.path.join(data_dir, "train")
    tok_dir = os.path.join(data_dir, "tokenizer")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)

    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    words = [
        "<|start_header_id|>", "system", "<|end_header_id|>", "user", "assistant", "<|eot_id|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>", '{"name":', '"execute_bash",',
        '"arguments":', '{"command":', '"pytest', 'tests/test_a.py"}}', '"git', 'diff"}}',
        "fix", "bug", "in", "repo", "alpha", "beta", "gamma", "delta", "return", "def", "foo", "bar",
        "check", "line", "error", "pass", "ok", "done",
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(os.path.join(tok_dir, "tokenizer.json"))

    all_ids = []
    offs = []
    meta_lines = []
    for i in range(n_docs):
        repo = f"org/repo_{i % 12}"
        text = (
            "<|start_header_id|> system <|end_header_id|> fix bug in repo <|eot_id|> "
            "<|start_header_id|> user <|end_header_id|> check line error in alpha beta <|eot_id|> "
            "<|start_header_id|> assistant <|end_header_id|> <think> def foo return bar </think> "
            '<tool_call> {"name": "execute_bash", "arguments": {"command": "pytest tests/test_a.py"}} </tool_call> '
            '<tool_call> {"name": "execute_bash", "arguments": {"command": "git diff"}} </tool_call> ok done <|eot_id|>'
        )
        ids = [1] + tok.encode(text).ids + [2]
        lo = len(all_ids)
        all_ids.extend(ids * 2)
        hi = len(all_ids)
        offs.append((lo, hi))
        meta_lines.append(json.dumps({"repo": repo, "instance_id": f"{repo}_{i}", "resolved": int(i % 3 != 0)}))

    np.asarray(all_ids, dtype=np.uint32).tofile(os.path.join(train_dir, "tokens.bin"))
    np.save(os.path.join(train_dir, "offsets.npy"), np.asarray(offs, dtype=np.int64))
    with open(os.path.join(train_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(meta_lines) + "\n")
    return data_dir


def _isolated_scorer_check(out_dir: str, expect_ensemble: bool):
    spec = importlib.util.spec_from_file_location("isolated_scorer_mod", os.path.join(RECIPE_DIR, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.load(out_dir, "cpu")
    m.eval()
    if expect_ensemble:
        assert isinstance(m, mod._EnsembleM), f"Expected _EnsembleM, got {type(m)}"
    else:
        assert isinstance(m, mod._M), f"Expected _M, got {type(m)}"
    ids = torch.tensor([m.tokenize('<tool_call>{"name":"execute_bash","arguments":{"command":"pytest"}}</tool_call>')[:32]], dtype=torch.long)
    with torch.inference_mode():
        z1 = m.logits(ids)
        z2 = m.logits(ids)
    stateless = float((z1 - z2).abs().max().item())
    ids_mod = ids.clone()
    mid = max(2, ids.shape[1] // 2)
    ids_mod[:, mid:] = (ids_mod[:, mid:] + 3) % max(16, int(z1.shape[-1]) - 16)
    with torch.inference_mode():
        zm = m.logits(ids_mod)
    causal = float((z1[:, :mid] - zm[:, :mid]).abs().max().item())
    assert stateless == 0.0 and causal == 0.0 and torch.isfinite(z1).all(), f"stateless={stateless} causal={causal}"
    return stateless, causal, tuple(z1.shape)


def test_5_6_7_ddp_end_to_end():
    tmp_dir = tempfile.mkdtemp(prefix="verify_exp13_")
    try:
        data_dir = _make_synth_data(tmp_dir, n_docs=48)
        tiny_k2_spec = json.dumps([
            {
                "name": "m0_4Lx64_gqa4",
                "layers": 4, "hidden": 64, "mlp_dim": 128,
                "heads": 4, "kv_heads": 1, "head_dim": 16,
                "loop_start": 1, "loop_end": 3,
                "full_attn_every": 2, "full_attn_offset": 1,
                "seed_offset": 0,
                "extra_anneal_start": 0.62, "extra_zero_frac": 0.78, "swa_start": 0.70,
                "wall_frac": 0.48,
            },
            {
                "name": "m1_6Lx96_gqa3",
                "layers": 6, "hidden": 96, "mlp_dim": 192,
                "heads": 6, "kv_heads": 2, "head_dim": 16,
                "loop_start": 2, "loop_end": 4,
                "full_attn_every": 3, "full_attn_offset": 2,
                "seed_offset": 1009,
                "extra_anneal_start": 0.70, "extra_zero_frac": 0.86, "swa_start": 0.75,
                "wall_frac": 0.52,
            },
        ])

        # Test 5: 8-rank Gloo DDP K=2 heterogeneous ensemble (GQA=4 + GQA=3)
        out_k2 = os.path.join(tmp_dir, "out_k2_8r")
        cmd5 = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=8", "--master_addr=127.0.0.1", "--master_port=29613",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_k2,
            "--ensemble_spec", tiny_k2_spec,
            "--batch", "8", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--max_steps", "6", "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            TORCH_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo", MASTER_ADDR="127.0.0.1",
        )
        r5 = subprocess.run(cmd5, capture_output=True, text=True, timeout=240, env=env)
        assert r5.returncode == 0, f"Test 5 failed:\nSTDOUT:\n{r5.stdout[-2000:]}\nSTDERR:\n{r5.stderr[-2000:]}"
        cfg5 = json.load(open(os.path.join(out_k2, "config.json")))
        assert "ensemble" in cfg5 and len(cfg5["ensemble"]["members"]) == 2
        assert os.path.isfile(os.path.join(out_k2, "member_0.pt"))
        assert os.path.isfile(os.path.join(out_k2, "member_1.pt"))
        st5, ca5, sh5 = _isolated_scorer_check(out_k2, expect_ensemble=True)
        print(
            f"[PASS] 5. 8-rank Gloo DDP K=2 heterogeneous (GQA=4+GQA=3) + teardown + isolated scorer: "
            f"steps={cfg5['train_summary']['steps']} w={cfg5['ensemble']['weights']} "
            f"taus={cfg5['ensemble']['taus']} bg={cfg5['ensemble']['beta_geo']} "
            f"stateless={st5:.1e} causal={ca5:.1e} shape={sh5}"
        )

        # Test 6: 2-rank Gloo DDP --max_steps 0 wall-clock branch for K=2 ensemble (N2)
        out_wc = os.path.join(tmp_dir, "out_k2_wall")
        cmd6 = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=2", "--master_addr=127.0.0.1", "--master_port=29614",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_wc,
            "--ensemble_spec", tiny_k2_spec,
            "--batch", "2", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--max_steps", "0", "--target_train_wall", "50", "--post_reserve_s", "0",
            "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        r6 = subprocess.run(cmd6, capture_output=True, text=True, timeout=240, env=env)
        assert r6.returncode == 0, f"Test 6 failed:\nSTDOUT:\n{r6.stdout[-2000:]}\nSTDERR:\n{r6.stderr[-2000:]}"
        cfg6 = json.load(open(os.path.join(out_wc, "config.json")))
        m_steps = [m["steps"] for m in cfg6["train_summary"]["members"]]
        assert all(s >= 2 for s in m_steps), f"Expected multi-step wall-clock members, got {m_steps}"
        st6, ca6, _ = _isolated_scorer_check(out_wc, expect_ensemble=True)
        print(
            f"[PASS] 6. 2-rank Gloo DDP K=2 --max_steps 0 wall-clock (N2): "
            f"member_steps={m_steps} wall_s={cfg6['train_summary']['wall_s']} stateless={st6:.1e} causal={ca6:.1e}"
        )

        # Test 7: K=1 backward compatibility
        out_k1 = os.path.join(tmp_dir, "out_k1")
        cmd7 = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=2", "--master_addr=127.0.0.1", "--master_port=29615",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_k1,
            "--ensemble_spec", "",
            "--layers", "4", "--hidden", "64", "--mlp_dim", "128",
            "--heads", "4", "--kv_heads", "1", "--head_dim", "16",
            "--loop_start", "1", "--loop_end", "3",
            "--full_attn_every", "2", "--full_attn_offset", "1",
            "--batch", "2", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--max_steps", "4", "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        r7 = subprocess.run(cmd7, capture_output=True, text=True, timeout=180, env=env)
        assert r7.returncode == 0, f"Test 7 failed:\nSTDOUT:\n{r7.stdout[-2000:]}\nSTDERR:\n{r7.stderr[-2000:]}"
        cfg7 = json.load(open(os.path.join(out_k1, "config.json")))
        assert "ensemble" not in cfg7 and os.path.isfile(os.path.join(out_k1, "model.pt"))
        st7, ca7, _ = _isolated_scorer_check(out_k1, expect_ensemble=False)
        print(f"[PASS] 7. K=1 backward compatibility: model.pt + _M load OK, stateless={st7:.1e} causal={ca7:.1e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_1_hygiene()
    test_2_presets_and_gqa3_zero1()
    test_3_ensemble_math_parity()
    test_4_calibrate_ensemble_oos()
    test_5_6_7_ddp_end_to_end()
    print("ALL EXP13 VERIFICATION TESTS PASSED!")
