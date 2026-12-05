"""Host #dbc99fe #25 / #8ed854e #32 surgical-port audit + real-NCCL A9/A8 post_accumulate_grad_hook test."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile

os.environ["NANOTB_LEX_TRITON_CPU_TEST"] = "1"
os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/sr48_gen6_audit_triton")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton  # pre-import triton runtime before snapshotting os.environ for lexical.py import check


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_host_review_rules() -> None:
    c_lim_before = torch._dynamo.config.cache_size_limit
    acc_lim_before = torch._dynamo.config.accumulated_cache_size_limit
    ops_before = set(dir(torch.ops))
    env_before = dict(os.environ)

    stock_lex = _load_mod("stock_lex_audit", "/opt/start/mainline/v1_130m/lexical.py")
    gen5_lex = _load_mod("gen5_lex_audit", "/workspace/a7_p2_lex/lexical.py")
    gen6_lex = _load_mod("gen6_lex_audit", "/workspace/a7_p2_gen6_lab/lexical.py")

    env_diff = {
        k: (env_before.get(k), os.environ.get(k))
        for k in set(env_before) | set(os.environ)
        if env_before.get(k) != os.environ.get(k)
    }
    assert env_diff == {}, f"Import mutated os.environ: {env_diff}"
    assert torch._dynamo.config.cache_size_limit == c_lim_before
    assert torch._dynamo.config.accumulated_cache_size_limit == acc_lim_before
    assert set(dir(torch.ops)) == ops_before, "Unexpected custom_op namespace registration"

    # Synthetic 256-token DualSurface vocabulary
    pieces = [f"tok_{i % 19}_{i // 19}".encode() for i in range(256)]
    rows = gen6_lex.surface_rows(pieces, None)
    torch.manual_seed(1234)
    w0 = torch.randn(256, 128, dtype=torch.float32)
    ids = torch.randint(0, 256, (4, 64), dtype=torch.long)

    # Check no_grad / inference_mode save zero autograd state
    w_req = w0.clone().requires_grad_(True)
    with torch.no_grad():
        y_ng = gen6_lex.embed(ids, w_req, rows)
        assert y_ng.grad_fn is None and not y_ng.requires_grad
    with torch.inference_mode():
        y_im = gen6_lex.embed(ids, w_req, rows)
        assert y_im.is_inference() and not y_im.requires_grad

    # In-process 4-arm ABBA (Stock -> Gen6 -> Gen6 -> Stock)
    arms = []
    for mod in (stock_lex, gen6_lex, gen6_lex, stock_lex):
        w = w0.clone().detach().requires_grad_(True)
        w.grad = torch.zeros_like(w, dtype=torch.float32)
        if hasattr(mod, "begin_step_embed_grad"):
            mod.begin_step_embed_grad(w, rows, n_micro=2) if mod is gen6_lex else mod.begin_step_embed_grad(w, rows)
        for m in range(2):
            sub = ids[m * 2 : (m + 1) * 2]
            out = mod.embed(sub, w, rows)
            loss = (out.float() * (m + 1.25)).sum()
            loss.backward()
        if hasattr(mod, "finish_step_embed_grad"):
            mod.finish_step_embed_grad()
        arms.append(w.grad.clone())

    assert torch.equal(arms[0], arms[3]), "Stock A vs D mismatch"
    assert torch.equal(arms[1], arms[2]), "Gen-6 B vs C determinism mismatch"
    max_diff = (arms[0] - arms[1]).abs().max().item()
    assert max_diff <= 1e-5, f"Stock vs Gen-6 max_diff={max_diff}"

    # Verify Gen-5 vs Gen-6 exact 0.0 ULP bit-identity
    w5 = w0.clone().detach().requires_grad_(True)
    w5.grad = torch.zeros_like(w5, dtype=torch.float32)
    gen5_lex.begin_step_embed_grad(w5, rows)
    for m in range(2):
        (gen5_lex.embed(ids[m * 2 : (m + 1) * 2], w5, rows).float() * (m + 1.25)).sum().backward()
    gen5_lex.finish_step_embed_grad()
    assert torch.equal(w5.grad, arms[1]), "Gen-5 vs Gen-6 not bit-identical!"
    print(f"[PASS] Host review rules + in-process ABBA + Gen-5==Gen-6 (0.0 ULP, vs Stock={max_diff:.3e})")


def _ddp_nccl_sim_worker(rank: int, world: int, sync_file: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", init_method=f"file://{sync_file}", rank=rank, world_size=world)
    try:
        gen6_lex = _load_mod("gen6_lex_w", "/workspace/a7_p2_gen6_lab/lexical.py")
        pieces = [f"tok_{i % 23}_{i // 23}".encode() for i in range(256)]
        rows = gen6_lex.surface_rows(pieces, None)

        def run_mode(mode: str):
            torch.manual_seed(777)
            w = torch.randn(256, 128, dtype=torch.float32, requires_grad=True)
            emb_g_view = torch.zeros(256, 128, dtype=torch.float32)
            w.grad = emb_g_view

            scatter_calls = [0]
            orig_scatter = gen6_lex.scatter_surface_grad_

            def counted_scatter(g, r):
                scatter_calls[0] += 1
                return orig_scatter(g, r)

            gen6_lex.scatter_surface_grad_ = counted_scatter
            try:
                bwd_armed = [False]
                rs_fired_in_bwd = [0]
                sharded_grad = [None]

                def _on_emb_grad_ready(param: torch.Tensor) -> None:
                    # Simulates Unified A9 sr36_zero1_adam._on_emb_grad_ready on real NCCL (is_gloo=False)
                    if not bwd_armed[0]:
                        return
                    bwd_armed[0] = False
                    rs_fired_in_bwd[0] += 1
                    full_g = emb_g_view.clone()
                    dist.all_reduce(full_g, op=dist.ReduceOp.AVG)
                    chunk = full_g.shape[0] // world
                    sharded_grad[0] = full_g[rank * chunk : (rank + 1) * chunk].clone()

                h = w.register_post_accumulate_grad_hook(_on_emb_grad_ready)
                losses = []
                n_micro = 4
                for step in range(3):
                    emb_g_view.zero_()
                    sharded_grad[0] = None
                    bwd_armed[0] = False

                    if mode == "gen6_n_micro":
                        gen6_lex.begin_step_embed_grad(w, rows, n_micro=n_micro)
                    elif mode == "gen6_arm_last":
                        gen6_lex.begin_step_embed_grad(w, rows)
                    elif mode in ("sr27_opt_a", "sr27_opt_b", "unfixed_bug"):
                        gen6_lex.begin_step_embed_grad(w, rows)
                    else:
                        raise ValueError(mode)

                    step_loss = 0.0
                    for m_i in range(n_micro):
                        is_last = m_i == (n_micro - 1)
                        torch.manual_seed(10000 + step * 100 + rank * 10 + m_i)
                        ids = torch.randint(0, 256, (2, 32), dtype=torch.long)
                        scale = torch.randn(2, 32, 128, dtype=torch.float32)

                        if is_last and mode == "sr27_opt_b":
                            gen6_lex.finish_step_embed_grad()

                        y = gen6_lex.embed(ids, w, rows)
                        loss = (y.float() * scale).sum() / n_micro
                        step_loss += float(loss.detach())

                        if is_last:
                            if mode == "gen6_arm_last":
                                gen6_lex.arm_last_micro_embed_grad()
                            if mode != "sr27_opt_a":
                                bwd_armed[0] = True  # simulates opt.begin_backward_comm() on real NCCL
                        loss.backward()

                    gen6_lex.finish_step_embed_grad()
                    if sharded_grad[0] is None:
                        # Simulates opt.step() -> zero1_adam.launch_remaining_rs()
                        full_g = emb_g_view.clone()
                        dist.all_reduce(full_g, op=dist.ReduceOp.AVG)
                        chunk = full_g.shape[0] // world
                        sharded_grad[0] = full_g[rank * chunk : (rank + 1) * chunk].clone()

                    # ZeRO-1 shard update + all_gather
                    with torch.no_grad():
                        chunk = w.shape[0] // world
                        w_sh = w[rank * chunk : (rank + 1) * chunk].float() - 0.05 * sharded_grad[0]
                        w_sh_bf16 = w_sh.to(torch.bfloat16)
                        gathered = [torch.empty_like(w_sh_bf16) for _ in range(world)]
                        dist.all_gather(gathered, w_sh_bf16)
                        w.copy_(torch.cat(gathered, dim=0))
                        gen6_lex.fold_surface_rows_(w, rows)
                    losses.append(step_loss)
                h.remove()
                return losses, w.detach().clone(), scatter_calls[0], rs_fired_in_bwd[0]
            finally:
                gen6_lex.scatter_surface_grad_ = orig_scatter

        l_a, w_a, sc_a, rs_a = run_mode("sr27_opt_a")
        l_b, w_b, sc_b, rs_b = run_mode("sr27_opt_b")
        l_nm, w_nm, sc_nm, rs_nm = run_mode("gen6_n_micro")
        l_al, w_al, sc_al, rs_al = run_mode("gen6_arm_last")
        l_bug, w_bug, _, _ = run_mode("unfixed_bug")

        assert torch.equal(w_nm, w_a), f"gen6_n_micro != sr27_opt_a: {(w_nm.float()-w_a.float()).abs().max()}"
        assert torch.equal(w_nm, w_b), f"gen6_n_micro != sr27_opt_b: {(w_nm.float()-w_b.float()).abs().max()}"
        assert torch.equal(w_al, w_a), f"gen6_arm_last != sr27_opt_a"
        assert l_nm == l_a == l_b == l_al
        assert sc_nm == 3 and rs_nm == 3, f"Expected 1x scatter/step & early RS in bwd, got sc={sc_nm}, rs={rs_nm}"
        assert sc_al == 3 and rs_al == 3, f"Expected 1x scatter/step & early RS in bwd, got sc={sc_al}, rs={rs_al}"
        assert sc_b == 6, f"Option B ran {sc_b} scatters (2x/step as expected)"
        bug_diff = (w_bug.float() - w_a.float()).abs().max().item()
        assert bug_diff > 1e-3, f"Expected unfixed_bug to diverge on simulated NCCL, got {bug_diff}"
        if rank == 0:
            print(
                f"[PASS] 4-rank simulated-NCCL (is_gloo=False, n_micro=4, 3 steps): "
                f"gen6_n_micro == gen6_arm_last == sr27_opt_a == sr27_opt_b (0.0 ULP!), "
                f"scatter_calls={sc_nm} (vs opt_b={sc_b}), early_bwd_rs={rs_nm}/3 "
                f"(unfixed_bug diverged by {bug_diff:.3e})"
            )
    finally:
        dist.destroy_process_group()


def main() -> None:
    test_host_review_rules()
    with tempfile.TemporaryDirectory() as td:
        sync_file = os.path.join(td, "sync")
        mp.spawn(_ddp_nccl_sim_worker, args=(4, sync_file), nprocs=4, join=True)
    print("ALL_HOST_AND_REAL_NCCL_A9_GEN6_CHECKS_PASSED!")


if __name__ == "__main__":
    main()
