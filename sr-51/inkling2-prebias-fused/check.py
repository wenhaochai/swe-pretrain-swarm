"""End-to-end verification for sr-51/inkling2-prebias-fused (CPU math, split-ckpt parity, stateless/causal, dev guard, SM90 CUBIN)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RECIPE = HERE / "recipe"
sys.path.insert(0, str(RECIPE))
sys.path.append("/task")

import model as M  # noqa: E402
import train as T  # noqa: E402
from marginal import fit_bias  # noqa: E402


def test_chunked_ce_all_modes():
    torch.manual_seed(17)
    N, D, V = 19, 32, 64
    h32 = torch.randn(N, D, dtype=torch.float32)
    W32 = torch.randn(V, D, dtype=torch.float32)
    bias = torch.linspace(-5.0, 4.0, V, dtype=torch.float32)
    bias = bias - bias.mean()
    tgt = torch.randint(0, V, (N,))
    w = torch.ones(N, dtype=torch.float32)
    w[-1] = 0.0
    inv_n = 1.0 / w.sum()

    for mode in ("linear", "tanh30", "asym23"):
        # 1. Exact fp32 _ce_chunk Jacobian vs autograd
        out = torch.empty(N, V, dtype=torch.bfloat16)
        # Check in fp32 first via raw formula
        raw_ref = (h32.bfloat16() @ W32.bfloat16().t()).float().detach().requires_grad_(True)
        lg_ref = M.head_logits(raw_ref, mode, bias)
        loss_ref = (F.cross_entropy(lg_ref, tgt, reduction="none") * w).sum()
        (g_ref,) = torch.autograd.grad(loss_ref * inv_n, raw_ref)

        loss_c = T._ce_chunk(h32.bfloat16(), W32.bfloat16(), tgt, w, inv_n, out, bias, mode)
        assert torch.allclose(loss_c, loss_ref, atol=1e-4, rtol=1e-4), (mode, loss_c.item(), loss_ref.item())
        assert (out.float() - g_ref).abs().max().item() < 2e-2, mode

        # 2. Full ChunkedCE forward/backward across multiple chunks
        h_bf = h32.bfloat16().detach().requires_grad_(True)
        gW = torch.zeros_like(W32.bfloat16())
        loss_full = T.ChunkedCE.apply(h_bf, W32, tgt, w, 7, gW, bias, mode)
        loss_full.backward()

        h_aut = h32.bfloat16().detach().float().requires_grad_(True)
        W_aut = W32.bfloat16().detach().float().requires_grad_(True)
        lg_aut = M.head_logits(h_aut @ W_aut.t(), mode, bias)
        loss_aut = (F.cross_entropy(lg_aut, tgt, reduction="none") * w).sum() * inv_n
        loss_aut.backward()
        assert torch.allclose(loss_full.float(), (loss_ref * inv_n).float(), atol=1e-5, rtol=1e-5), mode
        assert torch.allclose(loss_full.float(), loss_aut.float(), atol=2e-2, rtol=5e-3), mode
        assert F.cosine_similarity(h_bf.grad.float().flatten(), h_aut.grad.flatten(), dim=0).item() > 0.999, mode
        assert F.cosine_similarity(gW.float().flatten(), W_aut.grad.flatten(), dim=0).item() > 0.999, mode


def test_split_ckpt_and_indep_head_and_causality():
    tiny_cfg = dict(
        M.CONFIG,
        vocab=96,
        hidden=32,
        inter=48,
        layers=12,
        n_layers_per_attn_res_block=3,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        heads=2,
        kv_heads=1,
        head_dim=16,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=16,
        loop_gate_rank=4,
        seq_len=32,
    )
    m_clone = M.Inkling2Mini(dict(tiny_cfg, indep_head=False, emb_sqrtD=False))
    m_clone.init_weights(11)
    m_indep = M.Inkling2Mini(dict(tiny_cfg, indep_head=True, emb_sqrtD=False))
    m_indep.init_weights(11)
    for (k1, p1), (k2, p2) in zip(m_clone.layers.named_parameters(), m_indep.layers.named_parameters()):
        assert k1 == k2 and torch.equal(p1, p2), k1
    assert torch.equal(m_clone.embed.weight, m_indep.embed.weight)
    assert not torch.equal(m_clone.lm_head.weight, m_indep.lm_head.weight)

    # Split checkpoint (inkling_ckpt) forward & backward parity vs checkpoint_loop=False
    m_nockpt = M.Inkling2Mini(dict(tiny_cfg, checkpoint_loop=False, indep_head=True))
    m_nockpt.load_state_dict(m_indep.state_dict())
    ids = torch.tensor([1, 5, 9, 12, 2, 1, 7, 8, 15, 21, 3, 4, 6, 10, 11, 13], dtype=torch.long)
    cu, mx = M.doc_boundaries(ids.view(1, -1))
    M._inkling_ckpt.STATS["split_visits"] = 0
    h_ckpt = m_indep.hidden(ids, cu, mx)
    assert M._inkling_ckpt.STATS["split_visits"] == 18, M._inkling_ckpt.STATS["split_visits"]
    h_no = m_nockpt.hidden(ids, cu, mx)
    assert torch.equal(h_ckpt, h_no)

    tgt = torch.roll(ids, -1)
    w = torch.ones_like(ids, dtype=torch.float32)
    w[-1] = 0.0
    gW1 = torch.zeros_like(m_indep.lm_head.weight, dtype=torch.bfloat16)
    gW2 = torch.zeros_like(m_nockpt.lm_head.weight, dtype=torch.bfloat16)
    bias = torch.linspace(-2.0, 2.0, 96)
    bias -= bias.mean()
    l1 = T.ChunkedCE.apply(h_ckpt, m_indep.lm_head.weight, tgt, w, 8, gW1, bias, tiny_cfg["head_mode"])
    l2 = T.ChunkedCE.apply(h_no, m_nockpt.lm_head.weight, tgt, w, 8, gW2, bias, tiny_cfg["head_mode"])
    l1.backward()
    l2.backward()
    assert torch.equal(l1, l2) and torch.equal(gW1, gW2)
    for (n1, p1), (n2, p2) in zip(m_indep.named_parameters(), m_nockpt.named_parameters()):
        if p1.grad is not None:
            assert torch.equal(p1.grad, p2.grad), n1

    # Save -> M.load -> stateless_check + causal_check + marginal_bias roundtrip
    with tempfile.TemporaryDirectory() as td:
        m_indep.marginal_bias.copy_(bias)
        torch.save(m_indep.state_dict(), os.path.join(td, "model.pt"))
        with open(os.path.join(td, "config.json"), "w") as f:
            json.dump({"model": m_indep.c, "args": {}}, f)
        shutil.copy("/workspace/q51-vocab-transfer/fixture/tokenizer/tokenizer.json", os.path.join(td, "tokenizer.json"))
        loaded = M.load(td, "cpu")
        x1 = torch.tensor([[4, 7, 11, 19, 23, 31, 42, 55]], dtype=torch.long)
        x2 = x1.clone()
        x2[0, 5:] = torch.tensor([88, 12, 6])
        lg1_a = loaded.logits(x1)
        lg2 = loaded.logits(x2)
        lg1_b = loaded.logits(x1)
        # Stateless exactness
        assert torch.equal(lg1_a, lg1_b), (lg1_a - lg1_b).abs().max().item()
        # Strict prefix causality on positions 0..4
        assert (lg1_a[:, :5] - lg2[:, :5]).abs().max().item() == 0.0


def test_dev_guard():
    code = (
        "import sys; sys.path.insert(0, %r); import train as T; "
        "T.guard_dev_opens('/tmp/fake_data'); "
        "open('/data/dev/probe', 'rb')"
    ) % str(RECIPE)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode != 0 and "PermissionError: dev input is forbidden during training" in r.stderr, r.stderr


def test_sm90_zero_spills():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 90, 32)
    consts_base = dict(
        H=M.CONFIG["heads"],
        GQA_GROUPS=M.CONFIG["heads"] // M.CONFIG["kv_heads"],
        HD=M.CONFIG["head_dim"],
        REL_EXTENT=M.CONFIG["rel_extent"],
        WINDOW=M.CONFIG["sliding_window_size"],
    )
    ptr_types = {
        "Q_ptr": "*bf16", "K_ptr": "*bf16", "V_ptr": "*bf16", "REL_ptr": "*bf16",
        "SINKS_ptr": "*fp32", "DOC_START_ptr": "*i32", "DOC_END_ptr": "*i32",
        "OUT_ptr": "*bf16", "LSE_ptr": "*fp32", "DO_ptr": "*bf16", "DELTA_ptr": "*fp32",
        "DQ_ptr": "*bf16", "DREL_ptr": "*fp32", "DK_ptr": "*bf16", "DV_ptr": "*bf16",
        "stride_qn": "i32", "stride_qh": "i32", "stride_kn": "i32", "stride_kh": "i32",
        "stride_rn": "i32", "stride_rh": "i32", "stride_sn": "i32",
        "N": "i32", "sm_scale": "fp32",
    }

    def _compile_sm90(fn, consts, nw=8):
        flt_c = {k: v for k, v in consts.items() if k in fn.arg_names}
        flt_s = {k: ptr_types[k] for k in fn.arg_names if k not in flt_c}
        return triton.compile(
            ASTSource(fn=fn, signature=flt_s, constexprs=flt_c),
            target=target,
            options={"num_warps": nw, "num_stages": 2},
        )

    cuobj = shutil.which("cuobjdump") or os.path.join(
        os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump"
    )
    with tempfile.TemporaryDirectory() as td:
        for sliding in (False, True):
            c64 = dict(consts_base, IS_SLIDING=sliding, BLOCK_M=64, BLOCK_N=64)
            c32 = dict(consts_base, IS_SLIDING=sliding, BLOCK_M=32, BLOCK_N=64)
            k_fwd = _compile_sm90(M._inkling_attn_fwd_kernel, c64, nw=8)
            k_dq = _compile_sm90(M._inkling_attn_bwd_dq_drel_kernel, c64, nw=8)
            k_dkv = _compile_sm90(M._inkling_attn_bwd_dkv_kernel, c32, nw=8)
            for name, kn in (("fwd", k_fwd), ("dq", k_dq), ("dkv", k_dkv)):
                assert kn.metadata.shared <= 65536, (sliding, name, kn.metadata.shared)
                cubin_path = os.path.join(td, f"{name}_{int(sliding)}.cubin")
                with open(cubin_path, "wb") as cf:
                    cf.write(kn.asm["cubin"])
                res = subprocess.run([cuobj, "-res-usage", cubin_path], capture_output=True, text=True, check=True)
                assert "STACK:0" in res.stdout and "LOCAL:0" in res.stdout, (sliding, name, res.stdout)


if __name__ == "__main__":
    # Fix typo guard: run all checks cleanly
    test_chunked_ce_all_modes()
    test_split_ckpt_and_indep_head_and_causality()
    test_dev_guard()
    test_sm90_zero_spills()
    print("ALL_CHECKS_OK", flush=True)
