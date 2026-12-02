"""Multi-step looped Inkling2Mini training trajectory equivalence test (owner reference vs sr-56 fused kernels vs 1e-5 jitter floor)."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/opt/start/arch/inkling_2_mini")

import inkling_dyn_sconv as DS
import inkling_msg_gate as MG


def _load_fresh_model_module(tag: str):
    spec = importlib.util.spec_from_file_location(f"inkling_train_{tag}", "/opt/start/arch/inkling_2_mini/model.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    mod.EOS_ID = 2
    return mod


def _run_trajectory(mod, init_sd: dict, cfg: dict, batches: list[tuple[torch.Tensor, torch.Tensor]], perturb_eps: float = 0.0) -> list[float]:
    m = mod.Inkling2Mini(cfg)
    m.load_state_dict(copy.deepcopy(init_sd))
    if perturb_eps > 0.0:
        g = torch.Generator().manual_seed(9999)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * perturb_eps)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.01)
    losses = []
    for x, y in batches:
        opt.zero_grad(set_to_none=True)
        cu, mx = mod.doc_boundaries(x)
        h = m.hidden(x.flatten(), cu, mx)
        logits = m.lm_head(h.float())
        loss = F.cross_entropy(logits, y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    return losses


def main():
    mode = "triton_interpret" if os.environ.get("TRITON_INTERPRET") == "1" else "custom_op_cpu"
    print(f"[test_train_equiv] mode={mode}", flush=True)
    M_ref = _load_fresh_model_module("ref")
    M_jit = _load_fresh_model_module("jit")
    M_fus = _load_fresh_model_module("fus")
    DS.patch(M_fus)
    MG.patch(M_fus)

    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    cfg = dict(
        M_ref.CONFIG,
        vocab=512,
        hidden=64 if is_interp else 128,
        inter=96 if is_interp else 192,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=16 if is_interp else 32,
        sliding_window_size=32,
        d_rel=8,
        rel_extent=32,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        loop_gate_rank=8 if is_interp else 16,
        seq_len=128,
    )
    m0 = M_ref.Inkling2Mini(cfg)
    m0.init_weights(5610)
    g0 = torch.Generator().manual_seed(5611)
    with torch.no_grad():
        m0.message_queries.copy_(torch.randn(m0.message_queries.shape, generator=g0) * 0.2)
    init_sd = copy.deepcopy(m0.state_dict())

    steps = 4 if is_interp else 16
    seq = 16 if is_interp else 32
    torch.manual_seed(5612)
    batches = []
    for s in range(steps):
        tok = torch.randint(3, 512, (2, seq), dtype=torch.long)
        tok[0, (7 + 5 * s) % seq] = 2
        tok[1, (13 + 7 * s) % seq] = 2
        tgt = torch.randint(0, 512, (2, seq), dtype=torch.long)
        batches.append((tok, tgt))

    losses_ref = _run_trajectory(M_ref, init_sd, cfg, batches, perturb_eps=0.0)
    losses_jit = _run_trajectory(M_jit, init_sd, cfg, batches, perturb_eps=1e-4)
    losses_fus = _run_trajectory(M_fus, init_sd, cfg, batches, perturb_eps=0.0)

    diffs_fus = [abs(a - b) for a, b in zip(losses_fus, losses_ref)]
    diffs_jit = [abs(a - b) for a, b in zip(losses_jit, losses_ref)]
    step0_diff_fus = diffs_fus[0]
    max_diff_fus = max(diffs_fus)
    final_diff_fus = diffs_fus[-1]
    mean_diff_fus = abs(sum(losses_fus) / len(losses_fus) - sum(losses_ref) / len(losses_ref))
    max_diff_jit = max(diffs_jit)

    for s, (lr, lf, lj) in enumerate(zip(losses_ref, losses_fus, losses_jit)):
        print(f"  step {s:02d}: ref={lr:.6f}  fused={lf:.6f} (|d|={abs(lf-lr):.2e})  ref+1e-4={lj:.6f} (|d|={abs(lj-lr):.2e})", flush=True)

    step0_tol = 2e-2 if is_interp else 2e-3
    assert step0_diff_fus < step0_tol, f"Step-0 loss diff too large: {step0_diff_fus} (tol={step0_tol})"
    assert mean_diff_fus < 5e-2, f"Mean trajectory loss diff too large: {mean_diff_fus}"
    assert max_diff_fus < 0.25, f"Multi-step BF16 trajectory diff too large: {max_diff_fus}"
    out_file = HERE / f"train_equiv_{mode}.json"
    out_file.write_text(json.dumps({
        "mode": mode,
        "steps": steps,
        "losses_ref": losses_ref,
        "losses_fused": losses_fus,
        "losses_ref_jitter_1e4": losses_jit,
        "step0_abs_loss_diff_fused_vs_ref": step0_diff_fus,
        "mean_trajectory_loss_diff_fused_vs_ref": mean_diff_fus,
        "max_abs_loss_diff_fused_vs_ref": max_diff_fus,
        "final_abs_loss_diff_fused_vs_ref": final_diff_fus,
        "max_abs_loss_diff_jitter_1e4": max_diff_jit,
    }, indent=2) + "\n")
    print(
        f"PASS test_train_equiv ({mode}): step0_diff={step0_diff_fus:.3e}, mean_diff={mean_diff_fus:.3e}, "
        f"max_diff={max_diff_fus:.3e}, final_diff={final_diff_fus:.3e} (jitter_1e4_max={max_diff_jit:.3e})",
        flush=True,
    )


if __name__ == "__main__":
    main()
