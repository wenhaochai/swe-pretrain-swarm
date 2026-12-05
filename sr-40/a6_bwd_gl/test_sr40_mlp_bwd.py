"""Unit, sm_90a zero-spill, Rule-6 path-import, inference_mode, and checkpoint-key tests for sr40_mlp_bwd_gl."""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sr40_mlp_bwd_gl


def test_rule6_path_import_and_ckpt_keys():
    """Verify Rule 6 (import model.py by path without sys.modules[__name__] pre-populated)
    and Rule 12(d),(e) (torch.inference_mode() forward + identical state_dict keys)."""
    spec = importlib.util.spec_from_file_location("_scorer_model_mod", os.path.join(HERE, "model.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Intentionally do NOT register "_scorer_model_mod" in sys.modules before exec_module (Rule 6)!
    spec.loader.exec_module(mod)

    cfg = dict(
        mod.CONFIG,
        vocab=256,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=4,
        hidden=128,
        inter=192,
        heads=4,
        kv_heads=2,
        head_dim=32,
        qk_l2_clip_threshold=11.3137,
        seq_len=64,
        sliding_window_size=32,
        d_rel=16,
        rel_extent=32,
        sconv_kernel_size=4,
        loop_start=1,
        loop_end=4,
        loop_num_passes=1,
        n_layers_per_attn_res_block=2,
        checkpoint_loop=False,
    )
    mod.set_sr40_bwd_enabled(False)
    m_stock = mod.Inkling2Mini(cfg)
    m_stock.init_weights(0)
    keys_stock = list(m_stock.state_dict().keys())

    mod.set_sr40_bwd_enabled(True)
    m_sr40 = mod.Inkling2Mini(cfg)
    m_sr40.init_weights(0)
    keys_sr40 = list(m_sr40.state_dict().keys())
    assert keys_stock == keys_sr40, "Checkpoint keys changed!"

    ids = torch.randint(4, 250, (2, 32), dtype=torch.long)
    cu, mx = mod.doc_boundaries(ids, eos_id=2)

    # Forward + backward parity on full Inkling2Mini trunk in FP32
    mod.set_sr40_bwd_enabled(False)
    h_ref = m_stock.hidden(ids.reshape(-1), cu, mx)
    loss_ref = (h_ref ** 2).mean()
    loss_ref.backward()

    mod.set_sr40_bwd_enabled(True)
    h_cnd = m_sr40.hidden(ids.reshape(-1), cu, mx)
    loss_cnd = (h_cnd ** 2).mean()
    loss_cnd.backward()

    assert float((h_cnd - h_ref).abs().max().item()) <= 1e-5
    for k in keys_stock:
        p0 = dict(m_stock.named_parameters()).get(k)
        p1 = dict(m_sr40.named_parameters()).get(k)
        if p0 is not None and p0.grad is not None:
            diff = float((p1.grad - p0.grad).abs().max().item())
            assert diff <= 2e-5, f"Grad mismatch on {k}: {diff:.3e}"

    # Rule 6 & Rule 12(d): torch.inference_mode() forward safety
    m_sr40.eval()
    with torch.inference_mode():
        h_inf = m_sr40.hidden(ids.reshape(-1), cu, mx)
        logits_inf = torch.nn.functional.linear(h_inf, m_sr40.lm_head.weight).view(2, 32, 256)
        assert logits_inf.shape == (2, 32, 256)
        assert torch.isfinite(logits_inf).all()

    # Also test 1.2B inkling_ckpt.patch(mod) (split_block) + compile_blocks(backend="aot_eager")
    import inkling_ckpt

    inkling_ckpt.STATS["split_visits"] = 0
    inkling_ckpt.patch(mod)
    cfg_split = dict(cfg, checkpoint_loop=True)
    m_split0 = mod.Inkling2Mini(cfg_split)
    m_split0.init_weights(0)
    m_split1 = mod.Inkling2Mini(cfg_split)
    m_split1.init_weights(0)

    mod.compile_blocks(also_stock=True, backend="aot_eager")
    mod.set_sr40_bwd_enabled(False)
    l_s0 = (m_split0.hidden(ids.reshape(-1), cu, mx) ** 2).mean()
    l_s0.backward()
    mod.set_sr40_bwd_enabled(True)
    l_s1 = (m_split1.hidden(ids.reshape(-1), cu, mx) ** 2).mean()
    l_s1.backward()
    assert inkling_ckpt.STATS["split_visits"] > 0, "split_block was not exercised!"
    assert abs(float(l_s1.item() - l_s0.item())) <= 1e-5
    for k in keys_stock:
        p0 = dict(m_split0.named_parameters()).get(k)
        p1 = dict(m_split1.named_parameters()).get(k)
        if p0 is not None and p0.grad is not None:
            diff = float((p1.grad - p0.grad).abs().max().item())
            assert diff <= 2e-5, f"split_block grad mismatch on {k}: {diff:.3e}"


def main():
    sm90_recs = sr40_mlp_bwd_gl.verify_offline_sm90a_zero_spill()
    print(f"[PASS] sm_90a offline ptxas zero-spill check ({len(sm90_recs)} configs)")
    fp32_recs = sr40_mlp_bwd_gl.run_unit_tests(torch.device("cpu"))
    print(f"[PASS] IEEE-754 FP32 unit + fullgraph + ckpt + inference_mode ({len(fp32_recs)} ladder shapes)")
    test_rule6_path_import_and_ckpt_keys()
    print("[PASS] Rule-6 path import + Inkling2Mini trunk fwd/bwd parity + checkpoint key invariance + inference_mode")


if __name__ == "__main__":
    main()
