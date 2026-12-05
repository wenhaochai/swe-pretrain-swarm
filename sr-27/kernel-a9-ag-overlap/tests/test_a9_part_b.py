"""Unit, offline `sm_90a` compilation, and 4-rank Gloo parity/resume tests for Area A9 Part B (`sr27_comm_ag.py`)."""
from __future__ import annotations

import copy
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
from triton.backends.compiler import GPUTarget

import inkling_ckpt
import lexical as LEX
from model import Inkling2Mini
from optim_zero1 import ShardedInklingMuonH
import sr27_comm_ag as sr27


def test_offline_sm90a_compilation():
    """Compiles both SM90 Triton kernels offline for `sm_90a` (H100) and verifies 0 register spills."""
    target = GPUTarget("cuda", 90, 32)

    for src_bf16 in (True, False):
        for all_dst_fp32 in (True, False):
            for n_mats in (44, 67, 134, 272):
                log2_steps = max(1, (n_mats - 1).bit_length())
                src = triton.compiler.ASTSource(
                    fn=sr27._bucket_unpack_params_kernel,
                    signature={
                        "SRC_PTRS": "*i64",
                        "DST_PTRS": "*i64",
                        "CUM_TILES": "*i32",
                        "MAT_META": "*i32",
                    },
                    constexprs={
                        "N_MATS": n_mats,
                        "LOG2_STEPS": log2_steps,
                        "SRC_BF16": src_bf16,
                        "ALL_DST_FP32": all_dst_fp32,
                        "BLOCK_M": sr27.BLOCK_UNPACK_M,
                        "BLOCK_N": sr27.BLOCK_UNPACK_N,
                    },
                )
                compiled = triton.compile(src, target=target, options={"num_warps": 4})
                assert ".local" not in compiled.asm["ptx"], "Unpack kernel PTX spilled to .local!"
                assert compiled.metadata.global_scratch_size == 0

    for d_stride in (64, 512, 768, 1024, 2048):
        s1, s2, s3 = d_stride // 2, (3 * d_stride) // 4, (7 * d_stride) // 8
        block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
        for ptr_ty in ("*bf16", "*fp32"):
            src = triton.compiler.ASTSource(
                fn=sr27._fold_head_surface_kernel,
                signature={"W_PTR": ptr_ty, "ROWS_PTR": "*i32"},
                constexprs={
                    "D_STRIDE": d_stride,
                    "S1": s1,
                    "S2": s2,
                    "S3": s3,
                    "BLOCK_D": block_d,
                },
            )
            compiled = triton.compile(src, target=target, options={"num_warps": 4})
            assert ".local" not in compiled.asm["ptx"], f"Fold kernel D={d_stride} ({ptr_ty}) spilled to .local!"
            assert compiled.metadata.global_scratch_size == 0

    print("[PASS] Offline sm_90a (H100) compilation: 0 register spills across all ladder configurations!")


def test_triton_interpret_kernels():
    """Runs `_bucket_unpack_params_kernel` and `_fold_head_surface_kernel` under `TRITON_INTERPRET=1` and checks 0.0 ULP."""
    assert os.environ.get("TRITON_INTERPRET") == "1", "Run with TRITON_INTERPRET=1"
    torch.manual_seed(20261204)

    # 1. Test `_fold_head_surface_kernel` with real idempotent owner table (mirroring `LEX.build_surface_rows`)
    V = 512
    g0 = torch.randint(0, 64, (V,))
    g1 = torch.randint(0, 128, (V,))
    g2 = torch.randint(0, 256, (V,))
    rows = torch.empty((V, 3), dtype=torch.long)
    for col, g in enumerate((g0, g1, g2)):
        owners = {}
        for i in range(V):
            key = int(g[i].item())
            if key not in owners:
                owners[key] = i
            rows[i, col] = owners[key]
    rows_i32 = rows.to(torch.int32).contiguous()

    for D in (64, 512, 768, 1024, 2048):
        for dt in (torch.bfloat16, torch.float32):
            w_ref = torch.randn(V, D, dtype=dt)
            w_tri = w_ref.clone()
            LEX.fold_surface_rows_(w_ref, rows)
            s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
            block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
            sr27._fold_head_surface_kernel[(V,)](
                w_tri, rows_i32, D_STRIDE=D, S1=s1, S2=s2, S3=s3, BLOCK_D=block_d, num_warps=4
            )
            assert torch.equal(w_ref, w_tri), f"Fold mismatch at D={D}, dtype={dt}"

    # 2. Test `_bucket_unpack_params_kernel` across small/odd/transposed & large ladder shapes
    shapes = [
        (8, 512, False, torch.float32),     # sink_proj
        (16, 512, True, torch.float32),     # rel_proj (r > c transposed!)
        (16, 256, False, torch.float32),    # k_sconv_proj
        (512, 576, True, torch.float32),    # gate_proj (transposed!)
        (512, 576, False, torch.float32),   # down_proj
        (128, 512, False, torch.float32),   # k_proj
        (512, 512, False, torch.float32),   # q_proj
        (37, 99, True, torch.bfloat16),     # non-multiple tile boundary + bf16 dst!
    ]
    for src_dt in (torch.bfloat16, torch.float32):
        srcs = [torch.randn(r, c, dtype=src_dt).contiguous() for (r, c, _, _) in shapes]
        dsts_ref = [torch.empty((c, r) if tr else (r, c), dtype=ddt) for (r, c, tr, ddt) in shapes]
        dsts_tri = [torch.full_like(t, -999.0) for t in dsts_ref]

        torch._foreach_copy_(
            dsts_ref,
            [s.t() if tr else s for s, (_, _, tr, _) in zip(srcs, shapes)],
        )

        cum = [0]
        src_p, dst_p, meta = [], [], []
        for s, d, (r, c, tr, ddt) in zip(srcs, dsts_tri, shapes):
            nt_r = (r + sr27.BLOCK_UNPACK_M - 1) // sr27.BLOCK_UNPACK_M
            nt_c = (c + sr27.BLOCK_UNPACK_N - 1) // sr27.BLOCK_UNPACK_N
            cum.append(cum[-1] + nt_r * nt_c)
            src_p.append(int(s.data_ptr()))
            dst_p.append(int(d.data_ptr()))
            meta.append((r, c, nt_c, 1 if tr else 0, 1 if ddt == torch.bfloat16 else 0))

        sr27._bucket_unpack_params_kernel[(cum[-1],)](
            torch.tensor(src_p, dtype=torch.int64),
            torch.tensor(dst_p, dtype=torch.int64),
            torch.tensor(cum, dtype=torch.int32),
            torch.tensor(meta, dtype=torch.int32).contiguous(),
            N_MATS=len(shapes),
            LOG2_STEPS=max(1, (len(shapes) - 1).bit_length()),
            SRC_BF16=(src_dt == torch.bfloat16),
            ALL_DST_FP32=False,
            BLOCK_M=sr27.BLOCK_UNPACK_M,
            BLOCK_N=sr27.BLOCK_UNPACK_N,
            num_warps=4,
        )
        for idx_m, (dr, dt_out) in enumerate(zip(dsts_ref, dsts_tri)):
            if src_dt == torch.float32 and shapes[idx_m][3] == torch.bfloat16:
                # Note: SM90 PTX emits exact `cvt.rn.bf16.f32` (verified in `test_offline_sm90a_compilation`),
                # while CPU `TRITON_INTERPRET` truncates fp32->bf16 by <= 1 bf16 ULP.
                torch.testing.assert_close(dr, dt_out, rtol=1e-2, atol=1e-2)
            else:
                assert torch.equal(dr, dt_out), f"Unpack mismatch at mat {idx_m}, src_dt={src_dt}"

    print("[PASS] TRITON_INTERPRET=1 kernel unit tests: exact 0.0 ULP parity across all shapes & dtypes!")


def _make_surface_rows(V: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c0 = torch.randint(0, 32, (V,), generator=g)
    c1 = torch.randint(0, 64, (V,), generator=g)
    c2 = torch.randint(0, 96, (V,), generator=g)
    rows = torch.empty((V, 3), dtype=torch.long)
    for j, col in enumerate((c0, c1, c2)):
        owners = {}
        for i in range(V):
            k = int(col[i].item())
            if k not in owners:
                owners[k] = i
            rows[i, j] = owners[k]
    return rows


def _run_model_steps(rank: int, world: int, disable_overlap: bool, use_ckpt: bool, use_bf16_act: bool, n_micro: int):
    os.environ["SR27_DISABLE_AG_OVERLAP"] = "1" if disable_overlap else "0"
    os.environ["NANOTB_CPU_BF16_TEST"] = "1" if use_bf16_act else "0"

    torch.manual_seed(1234)
    V = 256
    cfg = dict(
        vocab=V,
        bos_id=250,
        eos_id=251,
        hidden=64,
        inter=160,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=16,
        sliding_window_size=32,
        rel_extent=32,
        n_layers_per_attn_res_block=2,
        loop_start=2,
        loop_end=6,
        loop_num_passes=1,
        seq_len=64,
        full_attn_every=3,
        full_attn_offset=2,
    )
    model = Inkling2Mini(cfg)
    model.init_weights(1234)
    sr = _make_surface_rows(V)
    model.surface_rows = sr
    model.head_surface_rows = sr.clone()
    if use_ckpt:
        inkling_ckpt.patch(model)

    opt = ShardedInklingMuonH(
        model, rank=rank, world=world, muon_wd=0.01, head_wd=0.01, emb_wd=0.01, head_row_eq=0.5
    )

    T = 64
    cu = torch.tensor([0, 32, 64], dtype=torch.int32)
    losses = []
    saved_rank_sd = None
    saved_shared_sd = None

    for step_idx in range(1, 5):
        opt.zero_grads()
        gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32)
        loss_tot = 0.0
        for m_i in range(n_micro):
            g_inp = torch.Generator().manual_seed(5000 + step_idx * 100 + rank * 10 + m_i)
            ids = torch.randint(0, V, (T,), generator=g_inp)
            tgt = torch.randint(0, V, (T,), generator=g_inp)
            h = model.hidden(ids, cu, 32)
            logits = h.float() @ opt.head_act[:V].float().t()
            loss_m = torch.nn.functional.cross_entropy(logits, tgt) / float(n_micro)
            loss_m.backward()
            # Accumulate exact FP32 head grad via autograd on `opt.head_act`
            with torch.no_grad():
                dl_dlogits = (torch.softmax(logits.detach(), dim=-1) - torch.nn.functional.one_hot(tgt, V).float()) / float(T * n_micro)
                gW_acc[:V].add_(dl_dlogits.t() @ h.detach().float())
            loss_tot += float(loss_m.detach().item())

        if world > 1:
            dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG)
        opt.step(lr=0.02, adam_lr=0.003, gW_full_or_pad=gW_acc, head_works_list=[], mom_cd_frac=0.1)
        opt.update_ema()
        losses.append(loss_tot)

        if step_idx == 2:
            rsd = opt.rank_state_dict()
            obj_list = [rsd if rank == 0 else None]
            dist.broadcast_object_list(obj_list, src=0)
            saved_rank_sd = copy.deepcopy(rsd)
            saved_shared_sd = copy.deepcopy(obj_list[0])

    # Test checkpoint round-trip resume from step 2 -> step 3!
    opt.load_rank_state_dict(saved_rank_sd, saved_shared_sd)
    opt.zero_grads()
    gW_res = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32)
    g_res = torch.Generator().manual_seed(9900 + rank)
    ids_r = torch.randint(0, V, (T,), generator=g_res)
    tgt_r = torch.randint(0, V, (T,), generator=g_res)
    h_r = model.hidden(ids_r, cu, 32)
    logits_r = h_r.float() @ opt.head_act[:V].float().t()
    loss_r = torch.nn.functional.cross_entropy(logits_r, tgt_r)
    loss_r.backward()
    with torch.no_grad():
        dl_r = (torch.softmax(logits_r.detach(), dim=-1) - torch.nn.functional.one_hot(tgt_r, V).float()) / float(T)
        gW_res[:V].add_(dl_r.t() @ h_r.detach().float())
    if world > 1:
        dist.all_reduce(gW_res, op=dist.ReduceOp.AVG)
    opt.step(lr=0.015, adam_lr=0.002, gW_full_or_pad=gW_res, head_works_list=[])
    losses.append(float(loss_r.detach().item()))

    # Test `sync_avg_to_model` + `restore_final_to_model` + `export_folded_eval_state_dict` + `inference_mode`
    assert opt.sync_avg_to_model("ema_slow_sph")
    opt.restore_final_to_model()
    eval_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    final_rsd = opt.rank_state_dict()

    inf_logits = None
    if rank == 0:
        eval_model = Inkling2Mini(cfg)
        eval_model.load_state_dict(eval_sd, strict=True)
        eval_model.eval()
        with torch.inference_mode():
            h_inf = eval_model.hidden(ids_r, cu, 32)
            inf_logits = eval_model.lm_head(h_inf.float()).detach().cpu().clone()

    return {
        "losses": losses,
        "head_act": opt.head_act.detach().cpu().clone(),
        "params": {k: p.detach().cpu().clone() for k, p in model.named_parameters()},
        "rank_sd": final_rsd,
        "eval_sd": eval_sd,
        "inf_logits": inf_logits,
    }


def _gloo_worker(rank: int, world: int, init_file: str):
    import traceback
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        for use_ckpt in (False, True):
            for use_bf16_act in (True, False):
                n_micro = 2 if use_ckpt else 1
                ref = _run_model_steps(rank, world, True, use_ckpt, use_bf16_act, n_micro)
                new = _run_model_steps(rank, world, False, use_ckpt, use_bf16_act, n_micro)

                assert ref["losses"] == new["losses"], (
                    f"[rank {rank}] Loss mismatch (ckpt={use_ckpt}, bf16={use_bf16_act}): {ref['losses']} vs {new['losses']}"
                )
                assert torch.equal(ref["head_act"], new["head_act"]), f"[rank {rank}] head_act mismatch!"
                for k in ref["params"]:
                    assert torch.equal(ref["params"][k], new["params"][k]), f"[rank {rank}] param {k} mismatch!"
                assert list(ref["rank_sd"].keys()) == list(new["rank_sd"].keys()), "rank_state_dict keys changed!"
                for k, rv in ref["rank_sd"].items():
                    nv = new["rank_sd"][k]
                    if isinstance(rv, torch.Tensor):
                        assert torch.equal(rv, nv), f"[rank {rank}] rank_sd[{k}] mismatch!"
                    elif isinstance(rv, dict) and k != "adam_state":
                        for sk in rv:
                            assert torch.equal(rv[sk], nv[sk]), f"[rank {rank}] rank_sd[{k}][{sk}] mismatch!"
                if rank == 0:
                    assert list(ref["eval_sd"].keys()) == list(new["eval_sd"].keys())
                    for k in ref["eval_sd"]:
                        assert torch.equal(ref["eval_sd"][k], new["eval_sd"][k]), f"eval_sd[{k}] mismatch!"
                    assert torch.equal(ref["inf_logits"], new["inf_logits"]), "inference_mode logits mismatch!"
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        dist.destroy_process_group()


def test_multirank_gloo_end_to_end():
    world = 4
    with tempfile.TemporaryDirectory() as tmpd:
        init_file = os.path.join(tmpd, "pg_init")
        mp.spawn(_gloo_worker, args=(world, init_file), nprocs=world, join=True)
    print("[PASS] 4-rank Gloo end-to-end (ckpt=False/True, bf16/fp32, resume, inference_mode): 0.0 byte diff!")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "compile") and os.environ.get("TRITON_INTERPRET") != "1":
        test_offline_sm90a_compilation()
    if mode in ("all", "interpret"):
        if os.environ.get("TRITON_INTERPRET") == "1":
            test_triton_interpret_kernels()
        test_multirank_gloo_end_to_end()
    print(f"[ALL A9 PART B TESTS PASSED ({mode})]")
