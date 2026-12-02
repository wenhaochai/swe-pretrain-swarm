"""Verify meta-device MHGAU construction + assign=True in static model.load:
1. Default MHGAU(cfg) constructor & RNG-state parity (init_weights=True default).
2. Full 243.36M-parameter production CONFIG (12L x 1024D, V=32768) checkpoint load:
   - zero meta parameters/buffers (_const_one, _const_zero materialized on target device),
   - byte-identical parameters, buffers, dtypes, shapes, strides, requires_grad, _refresh_packed_bf16(),
   - byte-identical FP32 and NANOTB_CPU_BF16_TEST=1 logits (with internal EOS/EOT),
   - 6 alternating-order pairs for single load() and Judge 2-phase double-load + profiler CPU self-allocs.
3. Optional architecture-flag variants and non-FP32/non-contiguous state_dict normalization parity.
4. Complete unchanged nanotb.score.worker + aggregate across 6 alternating-order pairs on train-only sessions.
"""
import gc
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
RECIPE_REL = "sr-53/macro-static-trunk/recipe"
CAND_RECIPE = HERE.parents[1] / RECIPE_REL
sys.path.insert(0, "/task")
from nanotb import score as S


def load_mod(name, path):
    sdir = str(path.parent)
    added = sdir not in sys.path
    if added:
        sys.path.insert(0, sdir)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added:
            sys.path.remove(sdir)


def timed(fn):
    w0, c0 = time.perf_counter_ns(), time.process_time_ns()
    out = fn()
    return out, [(time.perf_counter_ns() - w0) / 1e6, (time.process_time_ns() - c0) / 1e6]


def alloc_bytes(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    return sum(max(0, int(e.self_cpu_memory_usage)) for e in prof.key_averages())


def assert_models_identical(m0, m1):
    assert not any(t.is_meta for t in m1.parameters())
    assert not any(t.is_meta for t in m1.buffers())
    p0_list = list(m0.named_parameters())
    p1_list = list(m1.named_parameters())
    assert len(p0_list) == len(p1_list)
    assert len({p.data_ptr() for _, p in p0_list}) == len({p.data_ptr() for _, p in p1_list}) == len(p1_list)
    for (n0, p0), (n1, p1) in zip(p0_list, p1_list):
        assert n0 == n1
        assert p0.shape == p1.shape and p0.dtype == p1.dtype and p0.device == p1.device
        assert p0.stride() == p1.stride() and p0.is_contiguous() == p1.is_contiguous()
        assert p0.requires_grad == p1.requires_grad
        assert torch.equal(p0.view(torch.uint8), p1.view(torch.uint8)), n0
    b0_list = list(m0.named_buffers())
    b1_list = list(m1.named_buffers())
    assert len(b0_list) == len(b1_list)
    for (n0, b0), (n1, b1) in zip(b0_list, b1_list):
        assert n0 == n1
        assert b0.shape == b1.shape and b0.dtype == b1.dtype and b0.device == b1.device
        assert b0.stride() == b1.stride()
        assert torch.equal(b0.view(torch.uint8), b1.view(torch.uint8)), n0


def main(tmp: Path):
    torch.set_num_threads(1)
    parent_dir = tmp / "parent_recipe"
    parent_dir.mkdir()
    ref = "b16c18d1:" + RECIPE_REL
    names = subprocess.check_output(
        ["git", "-C", str(HERE), "ls-tree", "--full-tree", "--name-only", ref], text=True
    ).splitlines()
    assert len(names) == 6 and all("/" not in n and n.endswith(".py") for n in names)
    for name in names:
        (parent_dir / name).write_bytes(
            subprocess.check_output(["git", "-C", str(HERE), "show", f"{ref}/{name}"])
        )

    sys.path.insert(0, str(CAND_RECIPE))
    import train as T

    pmod = load_mod("parent_model_meta", parent_dir / "model.py")
    cmod = load_mod("cand_model_meta", CAND_RECIPE / "model.py")

    # 1. Default MHGAU(cfg) constructor & global CPU RNG state parity (used by train.py)
    small_cfg = dict(
        cmod.CONFIG, vocab=1024, bos_id=1012, eos_id=1013, eot_id=1014,
        layers=4, hidden=64, mlp_dim=128, heads=4, kv_heads=4, gate_groups=2,
        head_dim=32, rope_dim=16, seq_len=256, short_window=64, window_schedule=None,
    )
    torch.manual_seed(20261202)
    m_def0 = pmod.MHGAU(small_cfg)
    rng0 = torch.get_rng_state()
    torch.manual_seed(20261202)
    m_def1 = cmod.MHGAU(small_cfg)
    rng1 = torch.get_rng_state()
    assert torch.equal(rng0, rng1)
    assert_models_identical(m_def0, m_def1)

    # 2. Optional config variants + non-FP32 / non-contiguous state_dict edge-case parity
    alt_cfgs = [
        dict(small_cfg, mlp_dim=0, unet_skips=False, use_ssmax=True, use_ptr_sink=True),
        dict(small_cfg, head_dim=64, rope_dim=32, use_holo=True, use_ctw_isocopy=True, use_recency=True),
        dict(small_cfg, head_dim=64, rope_dim=32, use_holo=False, use_ctw_isocopy=False, use_recency=False),
    ]
    for idx_c, acfg in enumerate(alt_cfgs):
        ck_alt = tmp / f"alt_{idx_c}"
        ck_alt.mkdir()
        net = cmod.MHGAU(acfg).eval()
        net.reset_parameters(900 + idx_c)
        raw_sd = net.state_dict()
        if idx_c == 1:
            # Deliberately perturb serialization dtype & contiguity to verify exact normalization parity
            k_first = next(k for k, v in raw_sd.items() if v.ndim == 2)
            raw_sd[k_first] = raw_sd[k_first].to(torch.bfloat16).t().contiguous().t()
            assert not raw_sd[k_first].is_contiguous() and raw_sd[k_first].dtype == torch.bfloat16
        torch.save(raw_sd, ck_alt / "model.pt")
        (ck_alt / "config.json").write_text(json.dumps({"model": acfg, "tokenizer_path": "/data/tokenizer/tokenizer.json"}))
        r0 = pmod.load(str(ck_alt), "cpu")
        r1 = cmod.load(str(ck_alt), "cpu")
        assert r0.device == r1.device == "cpu"
        assert_models_identical(r0.model, r1.model)

    # 3. Fit train-only V=32768 CopyTikTok & build full 243.36M-parameter production checkpoint
    src, off = T.load_source_tokens("/data/train")
    dec = T.SourceDecoder("/data/tokenizer/tokenizer.json")
    held = set(np.random.default_rng((0, 9911)).choice(len(off), min(128, len(off) // 8), replace=False))
    tok32k = T.fit_copy_tokenizer(src, off, dec, 32768, 768, 0, exclude_src_set=held, slice_toks=1024, max_mb=24.0)
    assert tok32k.vocab_size == 32768, f"got vocab_size={tok32k.vocab_size}"
    eot32k = int(tok32k.token_to_id("<|eot_id|>"))

    prod_ckpt = tmp / "prod_ckpt"
    prod_ckpt.mkdir()
    tok32k.save(str(prod_ckpt / "custom_tok.json"))
    prod_cfg = dict(
        cmod.CONFIG,
        vocab=tok32k.vocab_size,
        bos_id=tok32k.bos_id,
        eos_id=tok32k.eos_id,
        eot_id=eot32k,
    )
    prod_net = cmod.MHGAU(prod_cfg).eval()
    prod_net.reset_parameters(42)
    n_prod_params = sum(p.numel() for p in prod_net.parameters())
    torch.save(prod_net.state_dict(), prod_ckpt / "model.pt")
    (prod_ckpt / "config.json").write_text(json.dumps({"model": prod_cfg}))
    del prod_net
    gc.collect()

    # Exact tensor + _refresh_packed_bf16() + FP32/BF16-test logits check on full 243.36M model
    mp0 = pmod.load(str(prod_ckpt), torch.device("cpu"))
    mp1 = cmod.load(str(prod_ckpt), torch.device("cpu"))
    assert_models_identical(mp0.model, mp1.model)
    ws0 = mp0.model._refresh_packed_bf16()
    ws1 = mp1.model._refresh_packed_bf16()
    assert torch.equal(ws0["w_ve_all"].view(torch.uint8), ws1["w_ve_all"].view(torch.uint8))
    for i in range(len(mp0.model.layers)):
        for key in ("w_uvqk", "w_o", "w_gu", "w_down"):
            if ws0[key][i] is not None:
                assert torch.equal(ws0[key][i].view(torch.uint8), ws1[key][i].view(torch.uint8))

    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        s0_txt = json.loads(next(f))["text"]
    s0_ids = mp0.tokenize(s0_txt)
    assert s0_ids == mp1.tokenize(s0_txt)
    probe_x = torch.tensor([s0_ids[:32], s0_ids[32:64]], dtype=torch.long)
    probe_x[:, 15] = tok32k.eos_id
    probe_x[:, 17] = eot32k
    for bf in ("0", "1"):
        os.environ["NANOTB_CPU_BF16_TEST"] = bf
        y0 = mp0.logits(probe_x)
        y1 = mp1.logits(probe_x)
        assert y0.shape == y1.shape == (2, 32, 32768) and y0.dtype == y1.dtype == torch.float32
        assert torch.equal(y0.view(torch.uint8), y1.view(torch.uint8))
    os.environ["NANOTB_CPU_BF16_TEST"] = "0"
    del mp0, mp1, ws0, ws1
    gc.collect()

    # Allocation profiling on full 243.36M single load()
    def load_once(mod):
        m = mod.load(str(prod_ckpt), torch.device("cpu"))
        n_p = len(m.model.layers)
        del m
        return n_p

    def load_judge_two_phase(mod):
        m_tok = mod.load(str(prod_ckpt), torch.device("cpu"))
        _ = m_tok.eot_id
        del m_tok
        m_sc = mod.load(str(prod_ckpt), torch.device("cpu"))
        out_eot = m_sc.eot_id
        del m_sc
        return out_eot

    _ = load_once(pmod), load_once(cmod)  # warm page cache
    gc.collect()
    single_alloc = [alloc_bytes(lambda m=mod: load_once(m)) for mod in (pmod, cmod)]
    gc.collect()

    single_load_ms = []
    two_phase_load_ms = []
    for k in range(6):
        row1 = [None, None]
        for j in (k % 2, 1 - k % 2):
            gc.collect()
            _, row1[j] = timed(lambda m=(pmod, cmod)[j]: load_once(m))
        single_load_ms.append(row1)

        row2 = [None, None]
        for j in (k % 2, 1 - k % 2):
            gc.collect()
            _, row2[j] = timed(lambda m=(pmod, cmod)[j]: load_judge_two_phase(m))
        two_phase_load_ms.append(row2)

    # 4. Complete unchanged nanotb.score.worker + aggregate across 6 alternating pairs on train-only sessions
    w_ckpt = tmp / "worker_ckpt"
    w_ckpt.mkdir()
    tok32k.save(str(w_ckpt / "custom_tok.json"))
    w_cfg = dict(
        cmod.CONFIG,
        vocab=tok32k.vocab_size,
        bos_id=tok32k.bos_id,
        eos_id=tok32k.eos_id,
        eot_id=eot32k,
        layers=4,
        hidden=128,
        mlp_dim=256,
        heads=4,
        kv_heads=4,
        gate_groups=2,
        head_dim=32,
        rope_dim=16,
        seq_len=512,
        short_window=256,
        window_schedule=None,
    )
    w_net = cmod.MHGAU(w_cfg).eval()
    w_net.reset_parameters(7171)
    w_params = sum(p.numel() for p in w_net.parameters())
    torch.save(w_net.state_dict(), w_ckpt / "model.pt")
    (w_ckpt / "config.json").write_text(json.dumps({"model": w_cfg}))
    del w_net
    gc.collect()

    score_sess_path = tmp / "train_score_sessions.jsonl.gz"
    picked = 0
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as fin, gzip.open(
        score_sess_path, "wt", encoding="utf-8"
    ) as fout:
        for line in fin:
            rec = json.loads(line)
            txt = rec["text"]
            if 4000 <= len(txt) <= 16000:
                sp = S.assistant_spans(txt)
                ag = S.tool_args_spans(txt, S.tool_call_spans(txt, sp))
                if ag:
                    fout.write(json.dumps({"id": rec["id"], "text": txt}) + "\n")
                    picked += 1
                    if picked == 2:
                        break
    assert picked == 2

    worker_ms = []
    agg_ref = None
    for k in range(6):
        row_w = [None, None]
        aggs = [None, None]
        for j in (k % 2, 1 - k % 2):
            sub_dir = (parent_dir, CAND_RECIPE)[j]
            part_file = tmp / f"part_{k}_{j}.json"

            def run_worker(sd=str(sub_dir), pf=str(part_file)):
                t0 = time.perf_counter()
                part = S.worker(
                    sd, str(w_ckpt), str(score_sess_path), 0, 1, pf,
                    device=torch.device("cpu"), causal=True, max_window=512, stateless=True, tta=False,
                )
                return S.aggregate([part], 0, time.perf_counter() - t0), part

            gc.collect()
            (aggs[j], part), row_w[j] = timed(run_worker)
            assert part["roundtrip_failures"] == [] and part["offset_failures"] == []
            assert part["causal"]["ok"] and part["causal"]["max_diff"] == 0.0
            assert part["stateless"]["ok"] and not part["stateless"].get("skipped", False) and part["stateless"]["max_diff"] == 0.0
        for key in (
            "sessions", "tokens", "scored_tokens", "model_tokens",
            "bytes", "bytes_all", "bytes_tool", "bytes_args",
            "bits", "bits_all", "bits_tool", "bits_args",
            "bpb", "bpb_all", "bpb_tool_calls", "bpb_tool_args",
        ):
            if key in aggs[0]:
                assert aggs[0][key] == aggs[1][key], (key, aggs[0][key], aggs[1][key])
        if agg_ref is None:
            agg_ref = {k2: aggs[0][k2] for k2 in ("sessions", "tokens", "bytes_args", "bits_args", "bpb_tool_args") if k2 in aggs[0]}
        worker_ms.append(row_w)

    print(
        json.dumps(
            dict(
                prod_params=n_prod_params,
                prod_single_alloc_bytes=single_alloc,
                prod_single_load_ms=single_load_ms,
                prod_two_phase_load_ms=two_phase_load_ms,
                worker_params=w_params,
                worker_summary=agg_ref,
                worker_ms=worker_ms,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    base_tmp = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=base_tmp, prefix="sr54_metaload_") as tmp:
        main(Path(tmp))
