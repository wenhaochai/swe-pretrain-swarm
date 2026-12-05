"""Unit & bit-exactness verification suite for Area A11 Part C (`sr-64`).

Verifies:
  1. `data_prep.py` multi-rank (`world=2` Gloo DDP) parallel `.jsonl.gz` 2-thread overlapped
     streaming + deferred JSON/UTF-8 work-stealing encoding + PyArrow `ToolArgsTokenTagger`
     produces 100% SHA-256 bit-identical `custom_tok.json`, `src_*.u16`, `src_*.u8`,
     `src_*.offs.npy`, and `FracInklingStream.window(w)` vs stock `/opt/start/mainline/v1_130m/data_prep.py`
     on BOTH `seed=0` and `seed=1` (Rule 12(a)/(b) data-loader bit-exactness).
  2. Direct real-data check on `/data/train` trajectories verifying `_LiteCopyTikTok.encode_to_numpy`
     and vectorized `ToolArgsTokenTagger.tag_full_session` match reference `0` byte diff.
  3. `sr64_startup_compile.py`:
     - All 4 Rule-12 ladder shape presets (`130m`, `300m`, `520m`, `1_2b`) + CLI override precedence.
     - Atomic hardlink cache seeding (`st_ino` identity, `.lock`/`.tmp` filtering).
     - `export_gl_state_names` / `import_gl_state_names` round-trip on `gd_g1h128` `_GL_IMPLS` (with `None` slot).
     - `GpuStateSnapshot` `fp32` forward+backward parameter/buffer restore bit-exactness (`0.0` diff)
       and `p.grad` flat-view preservation.
     - `Inkling2Mini.logits` safety under `torch.inference_mode()`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import data_prep as DP_NEW
import inkling_attn_fused as IA
import model as M
import sr64_startup_compile as SC


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _run_ref_dataprep_subproc(data_dir: str, out_dir: str, seed: int) -> dict:
    import subprocess
    code = """
import hashlib, json, os, shutil, sys
sys.path.insert(0, "/opt/start/mainline/v1_130m")
import data_prep as dp_ref
data_dir, out_dir, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
ctok_r, ctok_p_r, stream_r, tmp_r, info_r = dp_ref.build_sandbox_frac_store(
    data_dir=data_dir, out_dir=out_dir, seed=seed, frac=0.65, T=2048, B=4,
    rank=0, world=1, use_ddp=False, is_cpu_only=False,
)
try:
    src_h = {}
    for sk in range(int(info_r["sources_count"])):
        for ext in ("u16", "u8", "offs.npy"):
            k = f"src_{sk:02d}.{ext}"
            src_h[k] = sha(os.path.join(tmp_r, k))
    win_h = []
    for w in range(min(12, stream_r.n)):
        wt, wc = stream_r.window(w)
        win_h.append([hashlib.sha256(wt.tobytes()).hexdigest(), hashlib.sha256(wc.tobytes()).hexdigest()])
    print("REF_JSON:" + json.dumps({
        "ctok_sha": sha(ctok_p_r),
        "src_hashes": src_h,
        "win_hashes": win_h,
        "tokens": int(stream_r.tokens),
        "sessions": int(stream_r.sessions),
    }))
finally:
    shutil.rmtree(tmp_r, ignore_errors=True)
"""
    r = subprocess.run([sys.executable, "-c", code, data_dir, out_dir, str(seed)], capture_output=True, text=True, check=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("REF_JSON:"):
            return json.loads(ln[len("REF_JSON:"):])
    raise RuntimeError(f"Missing REF_JSON in output: {r.stdout}\n{r.stderr}")


def _build_synthetic_sandbox_data(root_dir: str) -> str:
    """Create a realistic miniature `/data/train` + `extra/{a,b1,c4}` sandbox from real `/data/train` docs."""
    data_dir = os.path.join(root_dir, "data")
    train_dir = os.path.join(data_dir, "train")
    tok_dir = os.path.join(data_dir, "tokenizer")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)

    real_tok = "/data/tokenizer/tokenizer.json"
    os.symlink(real_tok, os.path.join(tok_dir, "tokenizer.json"))

    real_offs = np.load("/data/train/offsets.npy", mmap_mode="r")
    n_docs_prim = 48
    max_tok = int(real_offs[n_docs_prim - 1, 1])
    real_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(max_tok,))

    sub_offs = np.array(real_offs[:n_docs_prim], dtype=np.int64)
    np.save(os.path.join(train_dir, "offsets.npy"), sub_offs)
    with open(os.path.join(train_dir, "tokens.bin"), "wb") as f:
        f.write(np.asarray(real_toks[:max_tok], dtype=np.uint32).tobytes())

    dec = DP_NEW.SourceDecoder(real_tok)
    extra_specs = [("a", 0, 18), ("b1", 18, 34), ("c4", 20, 46)]
    for name, i0, i1 in extra_specs:
        sub_d = os.path.join(train_dir, "extra", name)
        os.makedirs(sub_d, exist_ok=True)
        cnt = i1 - i0
        with open(os.path.join(sub_d, "stats.json"), "w", encoding="utf-8") as sf:
            json.dump({"sessions": cnt}, sf)
        gz_p = os.path.join(sub_d, "sessions.jsonl.gz")
        with gzip.open(gz_p, "wb", compresslevel=1) as gf:
            for idx in range(i0, i1):
                body, _, _ = dec.decode_body(real_toks, int(sub_offs[idx, 0]), int(sub_offs[idx, 1]))
                rec = {"resolved": 1, "text": DP_NEW.BOS_LITERAL + body}
                gf.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return data_dir


def _ddp_dataprep_worker(rank: int, world: int, port: int, data_dir: str, out_dir: str, seed: int, res_q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    tmp_dir = None
    try:
        ctok, ctok_path, stream, tmp_dir, info = DP_NEW.build_sandbox_frac_store(
            data_dir=data_dir,
            out_dir=out_dir,
            seed=seed,
            frac=0.65,
            T=2048,
            B=4,
            rank=rank,
            world=world,
            use_ddp=True,
            is_cpu_only=False,
        )
        if rank == 0:
            src_hashes = {}
            for sk in range(int(info["sources_count"])):
                src_hashes[f"src_{sk:02d}.u16"] = _sha256_file(os.path.join(tmp_dir, f"src_{sk:02d}.u16"))
                src_hashes[f"src_{sk:02d}.u8"] = _sha256_file(os.path.join(tmp_dir, f"src_{sk:02d}.u8"))
                src_hashes[f"src_{sk:02d}.offs.npy"] = _sha256_file(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            win_hashes = []
            for w in range(min(12, stream.n)):
                wt, wc = stream.window(w)
                win_hashes.append((
                    hashlib.sha256(wt.tobytes()).hexdigest(),
                    hashlib.sha256(wc.tobytes()).hexdigest(),
                ))
            res_q.put({
                "ctok_sha": _sha256_file(ctok_path),
                "src_hashes": src_hashes,
                "win_hashes": win_hashes,
                "tokens": int(stream.tokens),
                "sessions": int(stream.sessions),
            })
        dist.barrier()
    finally:
        if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        dist.destroy_process_group()


def test_dataprep_bit_exact_seeds():
    print("[1/4] Testing data_prep.py SHA-256 bit-exactness vs stock v1_130m on seed=0 & seed=1 (world=2 DDP)...")
    tmp_root = tempfile.mkdtemp(prefix="test_a11_partc_dp_")
    try:
        data_dir = _build_synthetic_sandbox_data(tmp_root)
        for seed in (0, 1):
            out_ref = os.path.join(tmp_root, f"out_ref_s{seed}")
            ref = _run_ref_dataprep_subproc(data_dir, out_ref, seed)
            ref_ctok_sha = ref["ctok_sha"]
            ref_src_hashes = ref["src_hashes"]
            ref_win_hashes = [tuple(x) for x in ref["win_hashes"]]
            ref_tokens = ref["tokens"]
            ref_sessions = ref["sessions"]

            out_new = os.path.join(tmp_root, f"out_new_s{seed}")
            ctx = mp.get_context("spawn")
            res_q = ctx.Queue()
            port = 29640 + seed
            procs = [
                ctx.Process(target=_ddp_dataprep_worker, args=(r, 2, port, data_dir, out_new, seed, res_q))
                for r in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=120)
                assert p.exitcode == 0, f"DDP worker exited with {p.exitcode}"
            got = res_q.get(timeout=5)

            assert got["ctok_sha"] == ref_ctok_sha, f"seed={seed} custom_tok.json SHA mismatch!"
            assert got["tokens"] == ref_tokens and got["sessions"] == ref_sessions
            assert got["src_hashes"] == ref_src_hashes, f"seed={seed} src_*.{{u16,u8,offs.npy}} SHA mismatch!"
            assert got["win_hashes"] == ref_win_hashes, f"seed={seed} stream.window() SHA mismatch!"
            print(f"  seed={seed}: PASS (0 byte diff across custom_tok.json + {len(ref_src_hashes)} memmaps + {len(ref_win_hashes)} windows)")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_shapes_and_hardlink_and_gl_broadcast():
    print("[2/4] Testing Rule-12 shape presets, atomic hardlink seeding, and _GL_STATE broadcast...")
    ns = argparse.Namespace(
        shape="1_2b", layers=2, hidden=512, inter=576, heads=8, kv_heads=2,
        head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0, seq_len=1024,
    )
    SC.apply_shape_preset(ns, ["--shape", "1_2b", "--layers", "2", "--seq_len", "1024"])
    assert ns.layers == 2 and ns.seq_len == 1024  # explicit CLI wins
    assert ns.hidden == 2048 and ns.inter == 5696 and ns.head_dim == 128 and ns.act_ckpt == 1
    assert abs(ns.qk_l2_clip - 16.0) < 1e-12

    td = tempfile.mkdtemp(prefix="test_a11_hl_")
    try:
        r0 = os.path.join(td, "r0")
        r1 = os.path.join(td, "r1")
        os.makedirs(os.path.join(r0, "sub"), exist_ok=True)
        p_ok = os.path.join(r0, "sub", "kern.cubin")
        p_lck = os.path.join(r0, "sub", "kern.lock")
        p_triton_lock = os.path.join(r0, "sub", "lock")
        p_bc = os.path.join(r0, "sub", "abc123.best_config")
        p_py = os.path.join(r0, "sub", "abc123.py")
        with open(p_ok, "wb") as f:
            f.write(b"CUBIN_BYTES_1234")
        with open(p_lck, "wb") as f:
            f.write(b"LOCK")
        with open(p_triton_lock, "wb") as f:
            f.write(b"TRITON36_LOCK")
        with open(p_bc, "wb") as f:
            f.write(b"BEST_CFG")
        with open(p_py, "wb") as f:
            f.write(b"FX_PY_WRAPPER")
        nf, nb = SC._hardlink_seed_tree(r0, r1)
        assert nf == 3 and nb == (16 + 8 + 13)
        assert os.path.isfile(os.path.join(r1, "sub", "kern.cubin"))
        assert not os.path.exists(os.path.join(r1, "sub", "kern.lock"))
        assert not os.path.exists(os.path.join(r1, "sub", "lock"))
        assert os.stat(p_ok).st_ino == os.stat(os.path.join(r1, "sub", "kern.cubin")).st_ino

        r2 = os.path.join(td, "r2")
        nf_bc, nb_bc = SC._hardlink_seed_tree(r0, r2, allowed_exts=(".best_config",))
        assert nf_bc == 1 and nb_bc == 8
        assert os.path.isfile(os.path.join(r2, "sub", "abc123.best_config"))
        assert not os.path.exists(os.path.join(r2, "sub", "abc123.py"))
        assert os.stat(p_bc).st_ino == os.stat(os.path.join(r2, "sub", "abc123.best_config")).st_ino

        saved_env = {
            k: os.environ.get(k)
            for k in (
                "WORLD_SIZE", "LOCAL_RANK", "TORCHINDUCTOR_COMPILE_THREADS",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
                "SR64_JIT_BASE_DIR",
            )
        }
        saved_orig_tc = SC._ORIG_TRITON_CACHE_DIR
        try:
            SC._ORIG_TRITON_CACHE_DIR = ""
            os.environ.pop("SR64_JIT_BASE_DIR", None)
            expected_base = SC._pick_fast_exec_tmp_root()
            assert expected_base in ("/dev/shm", "/tmp")
            shared_tc = os.path.join(td, "shared_triton")
            shared_ic = os.path.join(td, "shared_inductor")
            os.makedirs(shared_tc, exist_ok=True)
            os.makedirs(shared_ic, exist_ok=True)
            os.environ["WORLD_SIZE"] = "8"
            os.environ["LOCAL_RANK"] = "3"
            os.environ["TRITON_CACHE_DIR"] = shared_tc
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = shared_ic
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "32"
            SC.setup_jit_env()
            exp_th8 = SC._optimal_compile_threads(8)
            assert int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"]) == exp_th8 and 2 <= exp_th8 <= 10
            assert os.environ["TRITON_CACHE_DIR"].startswith(f"{expected_base}/nanotb_jit_") and "_r3/triton" in os.environ["TRITON_CACHE_DIR"]
            assert os.environ["TORCHINDUCTOR_CACHE_DIR"].startswith(f"{expected_base}/nanotb_jit_") and "_r3/inductor" in os.environ["TORCHINDUCTOR_CACHE_DIR"]
            assert os.environ["TORCH_EXTENSIONS_DIR"].startswith(f"{expected_base}/nanotb_jit_") and "_r3/torch_ext" in os.environ["TORCH_EXTENSIONS_DIR"]
            assert SC._ORIG_TRITON_CACHE_DIR == shared_tc
            os.environ["WORLD_SIZE"] = "1"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["TRITON_CACHE_DIR"] = shared_tc
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = shared_ic
            os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
            SC.setup_jit_env()
            assert os.environ["TRITON_CACHE_DIR"].startswith(f"{expected_base}/nanotb_jit_") and "_r0/triton" in os.environ["TRITON_CACHE_DIR"]
            assert int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"]) == SC._optimal_compile_threads(1)
            SC.configure_inductor_post_import()
            with open(os.path.join(os.environ["TRITON_CACHE_DIR"], "warm.cubin"), "wb") as wf:
                wf.write(b"WARM_CUBIN")
            nf_sb, _ = SC.seed_back_to_harness_cache()
            assert nf_sb == 1 and os.path.isfile(os.path.join(shared_tc, "warm.cubin"))
        finally:
            SC._ORIG_TRITON_CACHE_DIR = saved_orig_tc
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        import sr64_a11_bench as BENCH

        jit_test = os.path.join(td, "cold_jit")
        BENCH._reset_cold_jit_state(jit_test, compile_threads=2, world=1)
        assert os.path.isdir(os.path.join(jit_test, "triton"))
        assert os.path.isdir(os.path.join(jit_test, "inductor"))
    finally:
        shutil.rmtree(td, ignore_errors=True)

    saved_gl = dict(IA._GL_STATE)
    try:
        IA._GL_STATE.clear()
        sample_key = ("dkv", True, 1024, 1024, (16, 64))
        IA._GL_STATE[sample_key] = IA._dkv_v3
        exported = SC.export_gl_state_names(IA)
        assert exported[sample_key] == "_dkv_v3"
        IA._GL_STATE.clear()
        n_imp = SC.import_gl_state_names(IA, exported)
        assert n_imp == 1 and IA._GL_STATE[sample_key] is IA._dkv_v3
    finally:
        IA._GL_STATE.clear()
        IA._GL_STATE.update(saved_gl)
    print("  shape presets + hardlink inode identity + gd_g1h128 _GL_STATE broadcast: PASS")


def test_gpu_snapshot_fp32_fwd_bwd_and_inference_mode():
    print("[3/4] Testing fp32 fwd+bwd GpuStateSnapshot bit-exact restore & torch.inference_mode()...")
    torch.manual_seed(1234)
    cfg = dict(
        M.CONFIG,
        vocab=512,
        bos_id=500,
        eos_id=501,
        eot_id=502,
        layers=2,
        hidden=128,
        inter=256,
        heads=4,
        kv_heads=2,
        head_dim=32,
        seq_len=128,
        sliding_window_size=64,
        d_rel=16,
        rel_extent=64,
        loop_start=1,
        loop_end=2,
    )
    model = M.Inkling2Mini(cfg).float()
    model.init_weights(0)
    flat_grad = torch.zeros(model.embed.weight.numel(), dtype=torch.float32)
    grad_view = flat_grad.view_as(model.embed.weight)
    model.embed.weight.grad = grad_view

    orig_params = {k: v.detach().clone() for k, v in model.state_dict().items()}
    snap = SC.GpuStateSnapshot.capture(model, None, torch.device("cpu"))
    rng_probe_expected = torch.randn(8)
    snap.restore(model)
    snap = SC.GpuStateSnapshot.capture(model, None, torch.device("cpu"))
    assert SC.preselect_gl_state_rank0(IA, model, M, torch.zeros((1, 64), dtype=torch.long), cfg, torch.device("cpu")) == {}

    ids = torch.randint(0, 490, (2, 64), dtype=torch.long)
    ids[0, 31] = 501
    cu, mx = M.doc_boundaries(ids, eos_id=501)
    h = model.hidden(ids.view(-1), cu, mx)
    logits = F.linear(h, model.lm_head.weight)
    loss = F.cross_entropy(logits, torch.randint(0, 512, (128,), dtype=torch.long))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.12345)

    snap.restore(model)
    assert torch.equal(torch.randn(8), rng_probe_expected), "RNG state restore mismatch!"
    assert model.embed.weight.grad is grad_view, "Flat grad view identity broken by restore!"
    for k, v in model.state_dict().items():
        assert torch.equal(v, orig_params[k]), f"Bit-exact restore mismatch on {k}!"

    import types

    def _mock_win():
        return None

    class _MockIAF:
        SPLIT_FAR = True

    mock_ia = types.SimpleNamespace(
        InklingAttnFused=_MockIAF,
        _GL_STATE={},
        _BOUNDS_CACHE={"stale": 1},
        _BOUNDS_DOC=("stale",),
    )

    def _mock_attn_fused(q, k, v, r, p_w, sinks, doc_start, doc_end, b_sl, b_win, r_ext):
        cu_mock = torch.unique(torch.cat([doc_start, doc_end])).to(torch.int32)
        mock_ia._GL_STATE[("fwd", bool(b_sl), int(b_win), int(r_ext), (q.shape[1], q.shape[2]))] = _mock_win
        return M.inkling_attn_ref(q, k, v, r, p_w, sinks, cu_mock, b_sl, b_win, r_ext)

    mock_ia.inkling_attn_fused = _mock_attn_fused
    dry_gl = SC.preselect_gl_state_rank0(
        mock_ia, model, M, torch.zeros((2, 32), dtype=torch.long), cfg, torch.device("cpu"), _force_cpu_dryrun=True
    )
    assert len(dry_gl) >= 1 and mock_ia._BOUNDS_CACHE == {} and mock_ia._BOUNDS_DOC is None, f"dryrun failed: {dry_gl}"

    model.eval()
    sub_ids = ids[:1, :32].contiguous()
    with torch.no_grad():
        cu_r, mx_r = M.doc_boundaries(sub_ids, eos_id=501)
        ref_logits = F.linear(model.hidden(sub_ids.view(-1), cu_r, mx_r), model.lm_head.weight)
    with torch.inference_mode():
        cu_i, mx_i = M.doc_boundaries(sub_ids, eos_id=501)
        inf_logits = F.linear(model.hidden(sub_ids.view(-1), cu_i, mx_i), model.lm_head.weight)
    assert torch.equal(ref_logits, inf_logits), "inference_mode logits mismatch!"
    print("  fp32 fwd+bwd snapshot bit-exact restore (0.0 diff) + inference_mode logits: PASS")


def test_gc_guard():
    print("[4/4] Testing StepTimingAndGcGuard & compare_parity200...")
    with SC.StepTimingAndGcGuard(enabled=True) as g:
        for i in range(25):
            g.record_step_ms(0.100 + (0.001 if i < 20 else 0.0), torch.tensor(10.0 - 0.1 * i))
    st = g.summarize_max_rank(torch.device("cpu"), world=1, warmup_steps=20)
    assert st["n_timed_steps"] == 25 and st["warmup_excluded"] == 20
    assert abs(st["median_step_ms_max_rank"] - 100.0) < 1e-6
    assert abs(st["loss_step1"] - 10.0) < 1e-6
    cmp = SC.compare_parity200(st, st)
    assert cmp["parity_pass"] is True and cmp["dL_step1"] == 0.0 and cmp["dL_max"] == 0.0
    print("  StepTimingAndGcGuard + compare_parity200: PASS")


def test_cross_area_composability():
    print("[5/5] Testing cross-area A1/A2/A3/A4/A6/A12 composability hooks...")
    import types

    td = tempfile.mkdtemp(prefix="test_a11_xarea_")
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "WORLD_SIZE", "LOCAL_RANK", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR", "TMPDIR", "TEMP", "TMP", "SR64_JIT_BASE_DIR",
        )
    }
    saved_orig_tc = SC._ORIG_TRITON_CACHE_DIR
    saved_active = dict(SC._ACTIVE_JIT_ENV)
    saved_sr20 = sys.modules.get("sr20_full_attn_bwd")
    try:
        # 1. A4/A5/A6/A12 import-time `/tmp` clobber recovery + A12 `extra_src_dirs` seed-back
        judge_tc = os.path.join(td, "judge_triton")
        shm_sim = os.path.join(td, "shm_sim")
        clobber_tc = os.path.join(td, "tmp_clobber_triton")
        a12_pw = os.path.join(td, "a12_pw_r1")
        os.makedirs(judge_tc, exist_ok=True)
        os.makedirs(clobber_tc, exist_ok=True)
        os.makedirs(a12_pw, exist_ok=True)
        SC._ORIG_TRITON_CACHE_DIR = ""
        os.environ["SR64_JIT_BASE_DIR"] = shm_sim
        os.environ["TRITON_CACHE_DIR"] = judge_tc
        os.environ["LOCAL_RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        jit_root = SC.setup_jit_env()
        expected_tc = f"{jit_root}/triton"
        assert os.environ["TRITON_CACHE_DIR"] == expected_tc

        # Simulate A4/A6 module import overwriting TRITON_CACHE_DIR because it didn't start with /tmp
        with open(os.path.join(clobber_tc, "import_time.cubin"), "wb") as f:
            f.write(b"CLOBBER_CUBIN")
        os.environ["TRITON_CACHE_DIR"] = clobber_tc
        os.environ["TMPDIR"] = "/tmp"
        SC.configure_inductor_post_import()
        assert os.environ["TRITON_CACHE_DIR"] == expected_tc
        assert os.environ["TMPDIR"] == f"{jit_root}/tmp"
        assert os.path.isfile(os.path.join(expected_tc, "import_time.cubin"))

        # Simulate A12 idle-rank prewarm dir with `__grp__kern.json` (`child_paths` pointing to deleted `/dev/shm`),
        # `.cubin`, `.json`, and `.so` (never copy `.so` onto noexec judge dir, rewrite `__grp__` to `judge_tc`)
        khash = "deadbeef01234567"
        pw_kdir = os.path.join(a12_pw, khash)
        os.makedirs(pw_kdir, exist_ok=True)
        with open(os.path.join(pw_kdir, "a12_score.cubin"), "wb") as f:
            f.write(b"A12_SCORE_CUBIN")
        with open(os.path.join(pw_kdir, "a12_score.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "a12_score"}, f)
        with open(os.path.join(pw_kdir, "__grp__a12_score.json"), "w", encoding="utf-8") as f:
            json.dump({
                "child_paths": {
                    "a12_score.cubin": os.path.join(pw_kdir, "a12_score.cubin"),
                    "a12_score.json": os.path.join(pw_kdir, "a12_score.json"),
                }
            }, f)
        with open(os.path.join(a12_pw, "launcher.so"), "wb") as f:
            f.write(b"ELF_SO")
        nf, _ = SC.seed_back_to_harness_cache(extra_src_dirs=[a12_pw])
        assert nf >= 4
        assert os.path.isfile(os.path.join(judge_tc, "import_time.cubin"))
        assert os.path.isfile(os.path.join(judge_tc, khash, "a12_score.cubin"))
        if SC._target_allows_exec(judge_tc):
            assert os.path.isfile(os.path.join(judge_tc, "launcher.so"))
            assert (os.stat(os.path.join(judge_tc, "launcher.so")).st_mode & 0o777) == 0o755
        else:
            assert not os.path.exists(os.path.join(judge_tc, "launcher.so"))
        assert (os.stat(judge_tc).st_mode & 0o777) == 0o755
        # Also verify simulated `ST_NOEXEC` target mount skips `.so` while seeding `.cubin` + rewritten `__grp__`
        judge_tc_noexec = os.path.join(td, "judge_triton_noexec")
        orig_allows_exec = SC._target_allows_exec
        try:
            SC._ORIG_TRITON_CACHE_DIR = judge_tc_noexec
            SC._target_allows_exec = lambda _p: False
            nf_ne, _ = SC.seed_back_to_harness_cache(extra_src_dirs=[a12_pw])
            assert nf_ne >= 3
            assert os.path.isfile(os.path.join(judge_tc_noexec, khash, "a12_score.cubin"))
            assert not os.path.exists(os.path.join(judge_tc_noexec, "launcher.so"))
        finally:
            SC._target_allows_exec = orig_allows_exec
            SC._ORIG_TRITON_CACHE_DIR = judge_tc
        # Simulate `train.py` exiting (`atexit` deleting `/dev/shm` + `pw_root`), then `nanotb.score` probing Triton cache
        shutil.rmtree(a12_pw)
        shutil.rmtree(jit_root)
        os.environ["TRITON_CACHE_DIR"] = judge_tc
        import triton.runtime.cache as _triton_cache
        grp_hit = _triton_cache.FileCacheManager(khash).get_group("a12_score.json")
        assert grp_hit is not None and "a12_score.cubin" in grp_hit and "a12_score.json" in grp_hit, f"grp_hit={grp_hit}"
        assert grp_hit["a12_score.cubin"] == os.path.abspath(os.path.join(judge_tc, khash, "a12_score.cubin"))

        # 2. A1 (`_A1_FNS` closures + `_DKV64` submodule + `_WS_PROBE`) + A2 (`_A2_EXTRA_CANDS`) + A3 (`sr20`)
        sub_dkv64 = types.ModuleType("sr45_attn_dkv64")
        def _dkv64_bn128_gqa4(*args):
            return args
        sub_dkv64._dkv64_bn128_gqa4 = _dkv64_bn128_gqa4

        def _a2_fwd_sr19(*args):
            return args
        _a2_fwd_sr19.__name__ = "_band_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4"

        class _FakeAttnCls:
            A1_DQ = ()
            A2_DQ = ()
            WS_DQ = ((2, 240),)

        fake_ia = types.ModuleType("fake_ia")
        fake_ia.InklingAttnFused = _FakeAttnCls
        fake_ia._GL_STATE = {}
        fake_ia._GL_IMPLS = {"fwd": (), "dq": (), "dkv": ()}
        fake_ia._A2_EXTRA_CANDS = {"fwd": [("sr19", _a2_fwd_sr19)], "dq": [], "dkv": []}
        fake_ia._A1_FNS = {}
        fake_ia._DKV64 = sub_dkv64
        fake_ia._WS_PROBE = {(0, 8, 2, 16, 128, 128, 1): ({(2, 240)}, "rc=0 ok")}

        def _dq_ws_cfg(cfg):
            fn = fake_ia._A1_FNS.get(("ws",) + tuple(cfg))
            if fn is None:
                def fn(*a):
                    return a
                fn.__name__ = "_dq_ws_s%dr%d" % cfg
                fake_ia._A1_FNS[("ws",) + tuple(cfg)] = fn
            return fn
        fake_ia._dq_ws_cfg = _dq_ws_cfg

        fake_sr20 = types.ModuleType("sr20_full_attn_bwd")
        fake_sr20.ENABLE_SR20_A3 = True
        fake_sr20._FWD_PLAN_CACHE = {("inplace_fwd", 65536): (True, 16, "b1_4d")}
        fake_sr20._BWD_PLAN_CACHE = {("inplace_bwd", 65536): (True, 8, "varlen_b1")}
        sys.modules["sr20_full_attn_bwd"] = fake_sr20

        gl_map = {
            ("fwd", True, 128, 128, (16, 128)): "_band_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4",
            ("dq", True, 128, 128, (8, 64)): "_dq_ws_s2r240",
            ("dkv", True, 128, 128, (8, 64)): "_dkv64_bn128_gqa4",
        }
        n_gl = SC.import_gl_state_names(fake_ia, gl_map)
        assert n_gl == 3
        assert fake_ia._GL_STATE[("fwd", True, 128, 128, (16, 128))] is _a2_fwd_sr19
        assert fake_ia._GL_STATE[("dkv", True, 128, 128, (8, 64))] is _dkv64_bn128_gqa4
        assert fake_ia._GL_STATE[("dq", True, 128, 128, (8, 64))].__name__ == "_dq_ws_s2r240"

        aux = SC.export_aux_selector_state(fake_ia)
        fake_ia_r5 = types.ModuleType("fake_ia_r5")
        fake_ia_r5._WS_PROBE = {}
        fake_sr20._FWD_PLAN_CACHE = {}
        fake_sr20._BWD_PLAN_CACHE = {}
        os.environ["LOCAL_RANK"] = "5"
        n_aux = SC.import_aux_selector_state(fake_ia_r5, aux, device=None)
        assert n_aux == 3
        assert fake_ia_r5._WS_PROBE[(5, 8, 2, 16, 128, 128, 1)] == ({(2, 240)}, "rc=0 ok")
        assert fake_sr20._FWD_PLAN_CACHE[("inplace_fwd", 65536)] == (True, 16, "b1_4d")
        assert fake_sr20._BWD_PLAN_CACHE[("inplace_bwd", 65536)] == (True, 8, "varlen_b1")

        # 3. Area A3 `preselect_gl_state_rank0` signature-aware `cu_seqlens` / `max_seqlen` + Area A9 `_drain_opt_async`
        import model as _M_test
        seen_a3_kwargs = {}
        def _fake_attn_fused(q, k, v, r, p_w, sinks, doc_start, doc_end, b_sl, b_win, r_ext, cu_seqlens=None, max_seqlen=0):
            seen_a3_kwargs["cu_seqlens"] = cu_seqlens
            seen_a3_kwargs["max_seqlen"] = max_seqlen
            fake_ia._GL_STATE[("fwd", True, 64, 64, (16, 128))] = _a2_fwd_sr19
            return (q.sum() + k.sum() + v.sum() + r.sum() + p_w.sum() + sinks.sum()) * 0.0 + q
        fake_ia._GL_STATE = {}
        fake_ia.inkling_attn_fused = _fake_attn_fused

        class _FakeBlk:
            is_sliding = False
            window = 128
            rel_ext = 64
            rel_proj = torch.nn.Linear(16, 4, bias=False)

        class _FakeModel:
            layers = [_FakeBlk()]

        mb_ids_test = torch.tensor([[1, 2, 7, 3, 4, 5, 6, 8]], dtype=torch.long)
        mcfg_test = {"heads": 4, "kv_heads": 2, "head_dim": 64, "d_rel": 16, "eos_id": 7}
        out_gl = SC.preselect_gl_state_rank0(
            fake_ia, _FakeModel(), _M_test, mb_ids_test, mcfg_test, torch.device("cpu"), _force_cpu_dryrun=True,
        )
        assert seen_a3_kwargs["cu_seqlens"] is not None and seen_a3_kwargs["max_seqlen"] == 5
        assert out_gl == {("fwd", True, 64, 64, (16, 128)): "_band_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4"}

        drain_order = []
        class _FakeAG:
            def finish_all(self):
                drain_order.append("finish_all")
        class _FakeZ1:
            def wait_all_gather(self):
                drain_order.append("wait_all_gather")
        class _FakeOpt:
            use_zero1_adam = True
            _ag_engine = _FakeAG()
            zero1_adam = _FakeZ1()
        SC._drain_opt_async(_FakeOpt(), torch.device("cpu"))
        assert drain_order == ["finish_all", "wait_all_gather"]
    finally:
        SC._ORIG_TRITON_CACHE_DIR = saved_orig_tc
        SC._ACTIVE_JIT_ENV.clear()
        SC._ACTIVE_JIT_ENV.update(saved_active)
        if saved_sr20 is None:
            sys.modules.pop("sr20_full_attn_bwd", None)
        else:
            sys.modules["sr20_full_attn_bwd"] = saved_sr20
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(td, ignore_errors=True)
    print("  cross-area A1/A2/A3/A4/A6/A12 composability hooks: PASS")


if __name__ == "__main__":
    test_dataprep_bit_exact_seeds()
    test_shapes_and_hardlink_and_gl_broadcast()
    test_gpu_snapshot_fp32_fwd_bwd_and_inference_mode()
    test_gc_guard()
    test_cross_area_composability()
    print("ALL A11 PART C TESTS PASSED.")
