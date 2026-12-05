"""Verify `/workspace/a3_live12b_gda2_sac_a4_smoke` & `_abba` under `TRITON_INTERPRET=1` before preflight & packing."""
from __future__ import annotations

import ast
import importlib.util
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"

SUB_DIR = "/workspace/a3_live12b_gda2_sac_a4_smoke"


def check_static_hygiene(sub_dir: str) -> None:
    forbidden = ("/data/dev", "/opt/start", "/shared", "/prev", "sys.modules[__name__]")
    for fn in sorted(os.listdir(sub_dir)):
        if not fn.endswith(".py"):
            continue
        txt = open(os.path.join(sub_dir, fn), encoding="utf-8").read()
        ast.parse(txt, filename=fn)
        for pat in forbidden:
            assert pat not in txt, f"Forbidden pattern {pat!r} in {fn}"
        assert "/task/" not in txt.replace("/task/tokenizer", ""), f"Forbidden /task/ path in {fn}"

    for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py", "inkling_static_sconv.py", "sr35_static_sconv_kv.py"):
        txt = open(os.path.join(sub_dir, fn), encoding="utf-8").read()
        assert "atomic_add" not in txt, f"Unexpected atomic_add in {fn}"


def check_path_import_no_leak(sub_dir: str) -> None:
    assert "model" not in sys.modules
    sys.path.insert(0, sub_dir)
    try:
        spec = importlib.util.spec_from_file_location("_judge_probe_model", os.path.join(sub_dir, "model.py"))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        env0 = dict(os.environ)
        spec.loader.exec_module(mod)
        env_diff = {k: os.environ.get(k) for k in set(env0) ^ set(os.environ)}
        assert env_diff == {}, f"Import-time env diff on model.py: {env_diff}"
        assert "model" not in sys.modules, "model.py leaked 'model' into sys.modules under path-import!"
    finally:
        sys.path.pop(0)


def main() -> None:
    check_static_hygiene(SUB_DIR)
    check_path_import_no_leak(SUB_DIR)

    import torch

    dyn_cache0 = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
    env_before = dict(os.environ)
    sys.path.insert(0, SUB_DIR)

    import a3_live12b_a4_suite as SUITE
    import a3_parity_200 as P200
    import inkling_attn_fused as F_attn
    import inkling_ckpt
    import inkling_sconv
    import inkling_static_sconv
    import model as M
    import sr20_full_attn_bwd as _SR20
    import sr35_static_sconv_kv
    import sr43_sac_ckpt

    env_after = dict(os.environ)
    env_diff = {k: (env_before.get(k), env_after.get(k)) for k in set(env_before) | set(env_after) if env_before.get(k) != env_after.get(k)}
    assert env_diff == {}, f"Import-time ENV_DIFF != {{}}: {env_diff}"
    assert inkling_sconv.MODE == 0, f"Expected MODE==0 at import, got {inkling_sconv.MODE}"
    assert int(getattr(torch._dynamo.config, "cache_size_limit", 8)) == dyn_cache0

    # Verify non-atomic Part B backward selection on 1.2B KV shape (hd=128, kv_heads=4, N=32768)
    cfg_12b_kv = inkling_sconv._default_bwd_cfg(True, 32768, 4, 128)
    assert cfg_12b_kv == ("scan", 32, 1, 1, 2, 0), f"Unexpected 1.2B KV bwd cfg: {cfg_12b_kv}"
    cfg_12b_q = inkling_sconv._default_bwd_cfg(False, 32768, 16, 128)
    assert cfg_12b_q[-1] == 0, f"Unexpected atomic flag on Q bwd cfg: {cfg_12b_q}"

    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=False)
    SUITE.pin_deterministic_a4()
    F_attn.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("sac_full")
    M.set_a4_enabled(True)
    P200.set_a3_mode(far_inplace=True, partb_fused=True, enable_sr20=True, use_v2=True, use_v3=True)

    # Build miniature hd=128 6-layer model (includes boundary + full-attention + sliding blocks)
    mcfg = dict(
        M.CONFIG,
        vocab=256,
        bos_id=1,
        eos_id=2,
        hidden=128,
        inter=256,
        layers=6,
        heads=1,
        kv_heads=1,
        head_dim=128,
        sliding_window_size=16,
        full_attn_every=3,
        full_attn_offset=2,
        loop_start=2,
        loop_end=6,
        qk_l2_clip_threshold=16.0,
        seq_len=16,
    )
    torch.manual_seed(1234)
    mdl = M.Inkling2Mini(mcfg)
    mdl.init_weights(1234)

    ids_2d = torch.randint(3, 250, (2, 16), dtype=torch.long)
    ids_2d[0, 7] = 2
    cu, mx = M.doc_boundaries(ids_2d, eos_id=2)
    ids_1d = ids_2d.reshape(-1)

    # 1. Verify ZERO saved tensors under torch.no_grad() and torch.inference_mode()
    mdl.eval()
    saved_cnt = [0]

    def _pack_hook(t):
        saved_cnt[0] += 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda x: x):
        with torch.no_grad():
            h_ng = mdl.hidden(ids_1d, cu, mx)
    assert h_ng.grad_fn is None and saved_cnt[0] == 0, f"no_grad saved {saved_cnt[0]} tensors!"

    with torch.inference_mode():
        h_im = mdl.hidden(ids_1d, cu, mx)
    assert not h_im.requires_grad
    assert torch.equal(h_ng, h_im.clone()), "no_grad vs inference_mode mismatch!"

    # 2. Verify forward + backward exactness between A3=off and A3=on on `gd_a2 + sac_full + A4`
    mdl.train()
    g_out = torch.randn_like(h_ng)

    def _run_fb(a3_on: bool):
        P200.set_a3_mode(far_inplace=a3_on, partb_fused=a3_on, enable_sr20=a3_on, use_v2=a3_on, use_v3=a3_on)
        mdl.zero_grad(set_to_none=True)
        h = mdl.hidden(ids_1d, cu, mx)
        (h.float() * g_out.float()).sum().backward()
        grads = {k: p.grad.detach().float().clone() for k, p in mdl.named_parameters() if p.grad is not None}
        return h.detach().float().clone(), grads

    h_off1, g_off1 = _run_fb(False)
    h_on1, g_on1 = _run_fb(True)
    h_on2, g_on2 = _run_fb(True)
    h_off2, g_off2 = _run_fb(False)

    # Exact 0.0 rerun determinism for both A-D and B-C
    assert torch.equal(h_off1, h_off2) and torch.equal(h_on1, h_on2)
    for k in g_off1:
        assert torch.equal(g_off1[k], g_off2[k]), f"A-D grad mismatch on {k}"
        assert torch.equal(g_on1[k], g_on2[k]), f"B-C grad mismatch on {k}"

    max_h_diff = float((h_off1 - h_on1).abs().max().item())
    max_g_diff = max(float((g_off1[k] - g_on1[k]).abs().max().item()) for k in g_off1)
    assert max_h_diff == 0.0, f"Expected bit-identical fwd on CPU/interpret, got {max_h_diff}"
    assert max_g_diff < 5e-3, f"Grad diff too large: {max_g_diff}"
    assert len(_SR20._BWD_SCRATCH) == 0

    SUITE.restore_130m_clock_stack()
    assert inkling_sconv.MODE == 0 and (not M.G2_EPILOGUE) and (not M.USE_KV_SCONV)
    assert int(getattr(torch._dynamo.config, "cache_size_limit", 8)) == dyn_cache0
    print(
        f"ALL_A3_LIVE12B_A4_CHECKS_PASSED max_h_diff={max_h_diff:.2e} max_g_diff={max_g_diff:.2e} "
        f"no_grad_saved={saved_cnt[0]} scratch={len(_SR20._BWD_SCRATCH)}"
    )


if __name__ == "__main__":
    main()
