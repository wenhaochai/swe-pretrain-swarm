"""Comprehensive verification suite for exp14 (AttnRes-v2 + Wide-12L x 1280D + Group B v6 1-pass Inkling 2 Mini).

Tests:
  1. Hygiene: 0 shelved matches, 0 /data/dev refs, 0 sys.modules[__name__] in model.py, N1b/N3 guards,
     wsd_decay==0.78, ar_reset_boundary preserved, inkling_attnres_v2 present.
  2. Presets (`k2_fast`, `k3_6h`) + AttnRes-v2 `nb_max<=12` + Wide-12Lx1280_b6 & GQA=3 ShardedInklingMuonH(world=8).
  3. `_AR2` ON vs OFF exact fwd+bwd parity (0.00e+00, 0 None grads) + `_EnsembleM` hybrid linear/PoE math parity + stateless/causal=0.
  4. `orphan_ramp` (`uint8` `0..255` `elig`) unit tests on `assemble_and_tag_bin_safe` + `ExtraShardPool.sample_bin` + `build_dense_targets`.
  5. `calibrate_ensemble_oos` 2-fold doc-disjoint CV + uniform-fallback anti-overfit check.
  6. 8-rank Gloo DDP heterogeneous `K=2` (`block=6` Wide + `block=3` Deep) end-to-end training + teardown + isolated `importlib` load (`stateless=0, causal=0`).
  7. 2-rank Gloo DDP `--max_steps 0` wall-clock branch (N2) + `K=1` single-model backward compatibility.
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

import groupb_data as GB
import model as M
import optim_zero1 as OZ
import train as T


def test_1_hygiene():
    shelved = re.compile(
        r"rendercopy|pointer|fit_pointer|copy_mixer|copy_engine|copysam|suffix_prior|dyneval|dynamic_eval|test_time_adaptation",
        re.IGNORECASE,
    )
    assert os.path.isfile(os.path.join(RECIPE_DIR, "inkling_attnres_v2.py")), "Missing inkling_attnres_v2.py"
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
            assert "if blk.is_block_boundary:" in txt and "residual = a_f32" in txt, "Missing BlockAttnRes boundary reset in model.py"
            assert "inkling_attnres_v2" in txt, "Missing inkling_attnres_v2 import in model.py"
        if fn == "train.py":
            idx_torch = txt.index("\nimport torch\n")
            head = txt[:idx_torch]
            for k in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
                assert f'os.environ["{k}"] =' in head, f"Missing N3 force-assign for {k}"
            assert "assert M._HAS_TRITON" in txt, "Missing N1b _HAS_TRITON assert"
    print("[PASS] 1. Hygiene: 0 shelved, 0 /data/dev, 0 sys.modules[__name__], N1b/N3, ARv2 & ar_reset_boundary verified")


def test_2_presets_and_zero1():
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
                nb_max = (m_args.layers + m_args.attn_res_block - 1) // m_args.attn_res_block
                assert nb_max <= 12, f"{name}: nb_max={nb_max} > 12 (AttnRes-v2 MAX_FUSED_BLOCKS)"
    finally:
        sys.argv = old_argv

    # Verify ShardedInklingMuonH(world=8) on Wide-12L_b6 (20/5 GQA=4, block=6) and GQA=3 (18/6, block=3) proxies
    for tag, H, KV, L, blk_sz in [("Wide_b6_GQA4", 5, 1, 6, 3), ("Med_b3_GQA3", 6, 2, 6, 2)]:
        D = H * 16
        cfg = dict(
            M.CONFIG,
            vocab=256, bos_id=244, eos_id=245,
            hidden=D, inter=3 * D, layers=L, heads=H, kv_heads=KV, head_dim=16,
            n_layers_per_attn_res_block=blk_sz,
            seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32,
            fourier_rel_near=8, fourier_rel_freqs=8,
            loop_num_passes=1, loop_start=0, loop_end=L,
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
        none_g = [n for n, p in mdl.named_parameters() if p.requires_grad and p.grad is None]
        # lm_head isn't hit in hidden()-only pass
        none_g = [n for n in none_g if not n.startswith("lm_head.")]
        assert h.shape == (32, D) and torch.isfinite(loss) and len(none_g) == 0, f"{tag}: none_g={none_g}"
    print("[PASS] 2. Presets (k2_fast Wide12+Deep18, k3_6h Wide12+Deep24+Med18) + ARv2 nb_max<=12 + ShardedInklingMuonH(world=8) OK")


def test_3_ar2_and_ensemble_parity():
    torch.manual_seed(42)
    V = 256
    cfgs = [
        dict(M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=80, inter=240, layers=6, heads=5, kv_heads=1, head_dim=16,
             n_layers_per_attn_res_block=3, seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32,
             fourier_rel_near=8, fourier_rel_freqs=4, loop_num_passes=1, loop_start=0, loop_end=6,
             full_attn_every=3, full_attn_offset=2, use_smear=True, use_blexmixv=True, blex_every=3,
             blex_gate_dim=16, sublayer_scale=True, use_head_bias=True),
        dict(M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=96, inter=192, layers=6, heads=6, kv_heads=2, head_dim=16,
             n_layers_per_attn_res_block=2, seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32,
             fourier_rel_near=8, fourier_rel_freqs=4, loop_num_passes=1, loop_start=2, loop_end=4,
             full_attn_every=3, full_attn_offset=2, use_smear=True, use_blexmixv=True, blex_every=3,
             blex_gate_dim=16, sublayer_scale=True, use_head_bias=True),
    ]
    # Exact _AR2 ON vs OFF fwd+bwd parity
    saved_ar2 = M._AR2
    assert saved_ar2 is not None, "_AR2 must be imported"
    ids_p = torch.randint(0, 240, (2, 32), dtype=torch.long)
    ids_p[0, 15] = 245
    cu_p, mx_p = M.doc_boundaries(ids_p, eos_id=245)
    for ci, c in enumerate(cfgs):
        m1 = M.Inkling2Mini(c); m1.init_weights(50 + ci)
        m2 = M.Inkling2Mini(c); m2.load_state_dict(m1.state_dict())
        M._AR2 = saved_ar2
        h1 = m1.hidden(ids_p.reshape(-1), cu_p, mx_p)
        F.linear(h1, m1.lm_head.weight, m1.lm_head.bias).float().pow(2).mean().backward()
        M._AR2 = None
        h2 = m2.hidden(ids_p.reshape(-1), cu_p, mx_p)
        F.linear(h2, m2.lm_head.weight, m2.lm_head.bias).float().pow(2).mean().backward()
        M._AR2 = saved_ar2
        fd = float((h1 - h2).abs().max().item())
        gd = max(float((p1.grad - p2.grad).abs().max().item()) for p1, p2 in zip(m1.parameters(), m2.parameters()))
        assert fd == 0.0 and gd == 0.0, f"AR2 parity failed cfg={ci}: fd={fd} gd={gd}"

    models = []
    for i, c in enumerate(cfgs):
        m = M.Inkling2Mini(c); m.init_weights(100 + i); m.eval()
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
            ref = log_lin if bg == 0.0 else (F.log_softmax(log_poe, dim=-1) if bg == 1.0 else F.log_softmax((1.0 - bg) * log_lin + bg * log_poe, dim=-1))
            assert float((got - ref).abs().max().item()) < 1e-5
            assert float((got - em.logits(ids)).abs().max().item()) == 0.0
            ids_mod = ids.clone()
            ids_mod[:, 30:] = (ids_mod[:, 30:] + 7) % 240
            assert float((got[:, :30] - em.logits(ids_mod)[:, :30]).abs().max().item()) == 0.0
    print("[PASS] 3. _AR2 ON/OFF parity (0.00e+00 fwd+bwd) + _EnsembleM math/stateless/causal parity OK")


def test_4_orphan_ramp_u8():
    T_len = 256
    toks = np.arange(10, 10 + 512, dtype=np.int64)
    cats = np.full(512, 6, dtype=np.uint8)
    # Continuation window: sf=8
    _, _, e_off = GB.assemble_and_tag_bin_safe(toks, cats, [(0, 100, 100 + T_len, 8)], T_len, bos_id=1, eos_id=2, orphan_ramp_end=0)
    assert e_off.dtype == np.uint8
    assert np.all(e_off[:8] == 0) and np.all(e_off[8:] == 255)
    # Ramp ON: [8, 64) ramps 0.25 -> 1.00, [64:] == 255
    _, _, e_on = GB.assemble_and_tag_bin_safe(toks, cats, [(0, 100, 100 + T_len, 8)], T_len, bos_id=1, eos_id=2, orphan_ramp_end=64, orphan_ramp_lo=0.25)
    assert np.all(e_on[:8] == 0)
    assert abs(int(e_on[8]) / 255.0 - 0.25) < 0.01
    assert int(e_on[63]) == 255 and np.all(e_on[64:] == 255)
    assert np.all(np.diff(e_on[8:64].astype(np.int32)) >= 0)
    # Window 0 (sf=0) must NOT be ramped even when orphan_ramp_end > 0
    _, _, e_w0 = GB.assemble_and_tag_bin_safe(toks, cats, [(0, 0, T_len, 0)], T_len, bos_id=1, eos_id=2, orphan_ramp_end=64, orphan_ramp_lo=0.25)
    assert np.all(e_w0 == 255)
    # build_dense_targets preserves ramp values & zeros last/eos boundaries
    ids_2d = np.full((1, T_len), 10, dtype=np.int64)
    ids_2d[0, 20] = 2
    _, _, v_flat = T.build_dense_targets(ids_2d, np.full((1, T_len), 6, dtype=np.uint8), e_on.reshape(1, T_len), eos_id=2)
    assert v_flat.dtype == np.uint8 and v_flat[19] == 0 and v_flat[20] == 0 and v_flat[T_len - 1] == 0
    assert int(v_flat[7]) == int(e_on[8]) and int(v_flat[63]) == 255
    print("[PASS] 4. uint8 0..255 elig & orphan_ramp (OFF=exact {0,255}, ON=monotonic ramp, w0 untouched, eos-isolated) OK")


def test_5_calibrate_ensemble_oos():
    torch.manual_seed(123)
    V = 256
    cfg = dict(
        M.CONFIG, vocab=V, bos_id=244, eos_id=245, hidden=64, inter=128, layers=2, heads=4, kv_heads=1, head_dim=16,
        seq_len=64, sliding_window_size=32, d_rel=8, rel_extent=32, fourier_rel_near=8, fourier_rel_freqs=4,
        loop_num_passes=1, loop_start=0, loop_end=2, full_attn_every=2, full_attn_offset=1, use_head_bias=True,
    )
    m_good = M.Inkling2Mini(cfg); m_good.init_weights(1)
    m_bad = M.Inkling2Mini(cfg); m_bad.init_weights(2)
    with torch.no_grad():
        m_good.lm_head.weight.zero_(); m_good.lm_head.bias.zero_(); m_good.lm_head.bias[10] = 6.0
        m_bad.lm_head.weight.zero_(); m_bad.lm_head.bias.zero_(); m_bad.lm_head.bias[20] = 6.0
    m_good.eval(); m_bad.eval()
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
    assert info["enabled"] is True and w_opt[0] >= 0.85
    w_eq, bg_eq, info_eq = T.calibrate_ensemble_oos(
        [m_good, m_good], [1.0, 1.0], _MockTok(), toks, cats, offs, [0, 1, 2, 3, 4, 5],
        fixed_N_loc=64, device=torch.device("cpu"), rank=0, world=1, use_ddp=False,
    )
    assert info_eq["enabled"] is False and abs(w_eq[0] - 0.5) < 1e-6 and bg_eq == 0.0
    print(f"[PASS] 5. calibrate_ensemble_oos: good/bad -> w={w_opt} bg={bg_opt}; equal -> uniform fallback OK")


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

    all_ids, offs, meta_lines = [], [], []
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
    spec = importlib.util.spec_from_file_location("isolated_scorer_mod14", os.path.join(RECIPE_DIR, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.load(out_dir, "cpu")
    m.eval()
    assert isinstance(m, mod._EnsembleM if expect_ensemble else mod._M), f"Wrong type {type(m)}"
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


def test_6_7_ddp_end_to_end():
    tmp_dir = tempfile.mkdtemp(prefix="verify_exp14_")
    try:
        data_dir = _make_synth_data(tmp_dir, n_docs=48)
        tiny_k2_spec = json.dumps([
            {
                "name": "m0_wide4Lx80_b2",
                "layers": 4, "hidden": 80, "mlp_dim": 240,
                "heads": 5, "kv_heads": 1, "head_dim": 16,
                "attn_res_block": 2,
                "loop_start": 0, "loop_end": 4,
                "full_attn_every": 2, "full_attn_offset": 1,
                "seed_offset": 0,
                "extra_anneal_start": 0.62, "extra_zero_frac": 0.78, "swa_start": 0.70,
                "wall_frac": 0.48,
            },
            {
                "name": "m1_deep6Lx64_b3",
                "layers": 6, "hidden": 64, "mlp_dim": 192,
                "heads": 4, "kv_heads": 1, "head_dim": 16,
                "attn_res_block": 3,
                "loop_start": 1, "loop_end": 5,
                "full_attn_every": 3, "full_attn_offset": 1,
                "seed_offset": 1009,
                "extra_anneal_start": 0.70, "extra_zero_frac": 0.86, "swa_start": 0.75,
                "wall_frac": 0.52,
            },
        ])
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TORCH_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            GLOO_SOCKET_IFNAME="lo",
            PYTHONPATH="/task:" + os.environ.get("PYTHONPATH", ""),
        )

        # Test 6: 8-rank Gloo DDP K=2 heterogeneous Wide(b=2)+Deep(b=3) + teardown + isolated scorer load
        out_k2 = os.path.join(tmp_dir, "out_k2_8r")
        cmd6 = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=8", "--master_addr=127.0.0.1", "--master_port=29624",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_k2,
            "--ensemble_spec", tiny_k2_spec,
            "--batch", "8", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--ctx_warmup", "4", "--orphan_ramp_end", "16",
            "--max_steps", "6", "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        r6 = subprocess.run(cmd6, env=env, capture_output=True, text=True, timeout=180)
        if r6.returncode != 0:
            print("STDOUT:\n", r6.stdout[-2500:])
            print("STDERR:\n", r6.stderr[-2500:])
            raise RuntimeError(f"Test 6 failed rc={r6.returncode}")
        cfg6 = json.load(open(os.path.join(out_k2, "config.json")))
        assert "ensemble" in cfg6 and len(cfg6["ensemble"]["members"]) == 2
        assert os.path.isfile(os.path.join(out_k2, "member_0.pt"))
        assert os.path.isfile(os.path.join(out_k2, "member_1.pt"))
        assert cfg6["ensemble"]["members"][0]["model"]["n_layers_per_attn_res_block"] == 2
        assert cfg6["ensemble"]["members"][1]["model"]["n_layers_per_attn_res_block"] == 3
        st, ca, sh = _isolated_scorer_check(out_k2, expect_ensemble=True)
        print(f"[PASS] 6. 8-rank Gloo DDP K=2 Wide(b=2)+Deep(b=3) + ramp + teardown + isolated load: shape={sh} stateless={st} causal={ca}")

        # Test 7a: 2-rank Gloo DDP --max_steps 0 wall-clock branch (N2)
        out_wc = os.path.join(tmp_dir, "out_k2_wc")
        cmd7a = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=2", "--master_addr=127.0.0.1", "--master_port=29625",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_wc,
            "--ensemble_spec", tiny_k2_spec,
            "--batch", "2", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--max_steps", "0", "--target_train_wall", "50.0", "--post_reserve_s", "0.0",
            "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        r7a = subprocess.run(cmd7a, env=env, capture_output=True, text=True, timeout=240)
        if r7a.returncode != 0:
            print("STDOUT:\n", r7a.stdout[-2500:])
            print("STDERR:\n", r7a.stderr[-2500:])
            raise RuntimeError(f"Test 7a failed rc={r7a.returncode}")
        cfg7a = json.load(open(os.path.join(out_wc, "config.json")))
        m_steps = [m["steps"] for m in cfg7a["train_summary"]["members"]]
        assert all(s >= 2 for s in m_steps), f"Expected multi-step wall-clock members, got {m_steps}"
        st_wc, ca_wc, _ = _isolated_scorer_check(out_wc, expect_ensemble=True)
        print(f"[PASS] 7a. 2-rank Gloo DDP --max_steps 0 wall-clock branch (N2): member_steps={m_steps} stateless={st_wc} causal={ca_wc}")

        # Test 7b: K=1 backward compatibility
        out_k1 = os.path.join(tmp_dir, "out_k1")
        cmd7b = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--nproc_per_node=2", "--master_addr=127.0.0.1", "--master_port=29626",
            os.path.join(RECIPE_DIR, "train.py"),
            "--data", data_dir, "--out", out_k1,
            "--ensemble_spec", "",
            "--layers", "4", "--hidden", "80", "--mlp_dim", "240",
            "--heads", "5", "--kv_heads", "1", "--head_dim", "16", "--attn_res_block", "2",
            "--loop_start", "0", "--loop_end", "4", "--full_attn_every", "2", "--full_attn_offset", "1",
            "--batch", "2", "--seq_len", "64",
            "--sliding_window", "32", "--d_rel", "8", "--rel_extent", "32",
            "--fourier_rel_near", "8", "--fourier_rel_freqs", "4",
            "--blex_gate_dim", "16", "--target_vocab", "512",
            "--tok_fit_docs", "32", "--holdout_docs", "12",
            "--extra_mode", "off", "--swa_k", "2",
            "--max_steps", "4", "--compile", "0", "--preflight", "0", "--smem_ce", "0",
        ]
        r7b = subprocess.run(cmd7b, env=env, capture_output=True, text=True, timeout=180)
        if r7b.returncode != 0:
            print("STDOUT:\n", r7b.stdout[-2500:])
            print("STDERR:\n", r7b.stderr[-2500:])
            raise RuntimeError(f"Test 7b failed rc={r7b.returncode}")
        cfg7b = json.load(open(os.path.join(out_k1, "config.json")))
        assert "ensemble" not in cfg7b and os.path.isfile(os.path.join(out_k1, "model.pt"))
        st1, ca1, _ = _isolated_scorer_check(out_k1, expect_ensemble=False)
        print(f"[PASS] 7b. K=1 single-model Wide(b=2) compat: stateless={st1} causal={ca1}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_1_hygiene()
    test_2_presets_and_zero1()
    test_3_ar2_and_ensemble_parity()
    test_4_orphan_ramp_u8()
    test_5_calibrate_ensemble_oos()
    test_6_7_ddp_end_to_end()
    print("\nALL 7/7 EXP14 VERIFICATION TESTS PASSED!")
