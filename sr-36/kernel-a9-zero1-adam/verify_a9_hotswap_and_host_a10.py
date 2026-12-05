"""Verify live segment-boundary hot-swap (`stock v1_130m <-> Unified A9 v9.3`) with `DualSurface`
and `@nanotb-host` stripped fixed-mode `A10` (`sac_full`, `#aad67c1 #32` item 5) composition.
"""
from __future__ import annotations

import copy
import importlib.util
import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

os.environ.setdefault("TRITON_INTERPRET", "1")

STOCK_DIR = "/opt/start/mainline/v1_130m"
A9_DIR = "/workspace/a9_ladder_dropin"

SHARED_KEYS = (
    "w_act_tot",
    "head_act_pad",
    "adam_state",
    "swa_adam",
    "swa_late_adam",
    "ema_fast_adam",
    "ema_slow_adam",
)


def _load_module_from(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _broadcast_shared_sd(rank_sd: dict, rank: int) -> dict:
    obj = [{k: rank_sd.get(k) for k in SHARED_KEYS} if rank == 0 else None]
    dist.broadcast_object_list(obj, src=0)
    return obj[0]


def _run_one_step(M, LEX, mod, opt, cfg: dict, rank: int, s: int, is_a9: bool, poison_check: bool = False):
    V = cfg["vocab"]
    B_micro = 2
    T = cfg["seq_len"]
    opt.zero_grads()
    gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32)
    gW_tmp = torch.empty((V, cfg["hidden"] // 2), dtype=torch.float32)
    head_works = []
    aux_buf = torch.zeros(19, dtype=torch.float32)
    step_loss = 0.0
    poison_nan_seen = False

    for m_i in range(2):
        g_gen = torch.Generator().manual_seed(51000 + s * 100 + rank * 10 + m_i)
        ids = torch.randint(4, V, (B_micro, T), generator=g_gen, dtype=torch.long)
        ids[0, 9] = cfg["eos_id"]
        tgt = torch.roll(ids, -1, dims=1).reshape(-1)
        cu, mx = M.doc_boundaries(ids, eos_id=cfg["eos_id"])

        if poison_check and is_a9 and m_i == 0 and s > 0:
            eng = opt._ag_engine
            eng.last_hook_trace.clear()
            saved_l0 = [
                mod.layers[0].gate_proj.weight.data.clone(),
                mod.layers[0].up_proj.weight.data.clone(),
                mod.layers[0].down_proj.weight.data.clone(),
            ]
            saved_l1 = [
                mod.layers[1].gate_proj.weight.data.clone(),
                mod.layers[1].up_proj.weight.data.clone(),
                mod.layers[1].down_proj.weight.data.clone(),
            ]
            saved_q0 = mod.layers[0].q_proj.weight.data.clone()
            mod.layers[0].gate_proj.weight.data.fill_(float("nan"))
            mod.layers[0].up_proj.weight.data.fill_(float("nan"))
            mod.layers[0].down_proj.weight.data.fill_(float("nan"))
            mod.layers[1].gate_proj.weight.data.fill_(float("nan"))
            mod.layers[1].up_proj.weight.data.fill_(float("nan"))
            mod.layers[1].down_proj.weight.data.fill_(float("nan"))
            mod.layers[0].q_proj.weight.data.fill_(float("nan"))

            orig_wb1 = eng.wait_b1
            orig_wb0_l0 = eng.wait_b0_l0
            orig_wb0_rest = eng.wait_b0_rest

            def _h_wb1():
                mod.layers[0].q_proj.weight.data.copy_(saved_q0)
                orig_wb1()

            def _h_wb0_l0():
                mod.layers[0].gate_proj.weight.data.copy_(saved_l0[0])
                mod.layers[0].up_proj.weight.data.copy_(saved_l0[1])
                mod.layers[0].down_proj.weight.data.copy_(saved_l0[2])
                orig_wb0_l0()

            def _h_wb0_rest():
                mod.layers[1].gate_proj.weight.data.copy_(saved_l1[0])
                mod.layers[1].up_proj.weight.data.copy_(saved_l1[1])
                mod.layers[1].down_proj.weight.data.copy_(saved_l1[2])
                orig_wb0_rest()

            eng.wait_b1 = _h_wb1
            eng.wait_b0_l0 = _h_wb0_l0
            eng.wait_b0_rest = _h_wb0_rest
            try:
                h = mod.hidden(ids.reshape(-1), cu, mx)
            finally:
                eng.wait_b1 = orig_wb1
                eng.wait_b0_l0 = orig_wb0_l0
                eng.wait_b0_rest = orig_wb0_rest
                mod.layers[0].q_proj.weight.data.copy_(saved_q0)
                mod.layers[0].gate_proj.weight.data.copy_(saved_l0[0])
                mod.layers[0].up_proj.weight.data.copy_(saved_l0[1])
                mod.layers[0].down_proj.weight.data.copy_(saved_l0[2])
                mod.layers[1].gate_proj.weight.data.copy_(saved_l1[0])
                mod.layers[1].up_proj.weight.data.copy_(saved_l1[1])
                mod.layers[1].down_proj.weight.data.copy_(saved_l1[2])
            poison_nan_seen = bool(torch.isnan(h).any().item())
            return step_loss, poison_nan_seen, list(eng.last_hook_trace)
        else:
            h = mod.hidden(ids.reshape(-1), cu, mx)

        h_req = h.detach().requires_grad_(True)
        W_req = opt.head_act.detach().requires_grad_(True)
        logits = h_req @ W_req.t()
        loss_m = torch.nn.functional.cross_entropy(logits, tgt) / 2.0
        step_loss += float(loss_m.item())
        loss_m.backward()
        gW_m = W_req.grad.clone()
        LEX.scatter_surface_grad_(gW_m, mod.head_surface_rows, gW_tmp)
        gW_acc[:V].add_(gW_m)

        if m_i == 1:
            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
            if is_a9:
                opt.begin_backward_comm()
        h.backward(h_req.grad)
        aux_buf.add_(torch.arange(1, 20, dtype=torch.float32))

    step_kw = dict(
        lr=0.015 * (1.0 - 0.05 * s),
        adam_lr=0.006 * (1.0 - 0.05 * s),
        gW_full_or_pad=gW_acc,
        head_works_list=head_works,
        mom_cd_frac=0.05 * s,
        batch_mult=1.0,
        fball_radius_scale=0.95,
    )
    if is_a9:
        step_kw["aux_ar_buf"] = aux_buf
    opt.step(**step_kw)
    if not is_a9:
        dist.all_reduce(aux_buf, op=dist.ReduceOp.SUM)
    return step_loss, False, []


def _worker(rank: int, world: int, port: int, ret_q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["NANOTB_CPU_HOOK_TEST"] = "1"
    os.environ["OTINK_A9_ATTN_FIRST_MIN_MB"] = "0.0"
    dist.init_process_group("gloo", rank=rank, world_size=world)

    try:
        if A9_DIR not in sys.path:
            sys.path.insert(0, A9_DIR)

        LEX = _load_module_from("lexical", os.path.join(A9_DIR, "lexical.py"))
        M = _load_module_from("model", os.path.join(A9_DIR, "model.py"))
        ICK = _load_module_from("inkling_ckpt", os.path.join(A9_DIR, "inkling_ckpt.py"))
        inkling_sconv = _load_module_from("inkling_sconv", os.path.join(A9_DIR, "inkling_sconv.py"))
        inkling_static_sconv = _load_module_from("inkling_static_sconv", os.path.join(A9_DIR, "inkling_static_sconv.py"))
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        ICK.patch(M)

        STOCK_OZ = _load_module_from("stock_optim_zero1", os.path.join(STOCK_DIR, "optim_zero1.py"))
        A9_OZ = _load_module_from("optim_zero1", os.path.join(A9_DIR, "optim_zero1.py"))

        V = 264
        layers = 6
        T = 32
        cfg = dict(
            M.CONFIG,
            vocab=V,
            bos_id=1,
            eos_id=2,
            eot_id=3,
            layers=layers,
            hidden=64,
            inter=192,
            heads=4,
            kv_heads=2,
            head_dim=32,
            qk_l2_clip_threshold=16.0,
            seq_len=T,
            sliding_window_size=16,
            d_rel=16,
            rel_extent=32,
            sconv_kernel_size=4,
            loop_start=0,
            loop_end=layers,
            loop_num_passes=1,
            n_layers_per_attn_res_block=3,
            checkpoint_loop=True,
            full_attn_every=3,
            full_attn_offset=2,
            use_split_band=True,
            use_smear=True,
            indep_head=True,
            sublayer_scale=True,
            attn_out_scale_init=2.0,
            mlp_out_scale_init=0.5,
            emb_drop=0.0,
        )
        pieces = [b""] * 4 + [f" tok_{i % 37}_{i // 37}".encode("ascii") for i in range(V - 4)]
        s_rows = LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3))

        def _new_model():
            torch.manual_seed(2026)
            mod = M.Inkling2Mini(cfg).float()
            mod.init_weights(seed=0)
            mod.surface_rows = s_rows.clone()
            mod.head_surface_rows = s_rows.clone()
            LEX.zero_non_owner_(mod.embed.weight.data, mod.surface_rows)
            LEX.zero_non_owner_(mod.lm_head.weight.data, mod.head_surface_rows)
            return mod

        # --- Arm A: Pure stock v1_130m across steps 0..4 ---
        m_ref = _new_model()
        opt_ref = STOCK_OZ.ShardedInklingMuonH(m_ref, rank=rank, world=world)
        opt_ref.TAIL_ONLY_ZERO = True

        losses_ref = []
        s2_model_sd = None
        s2_rank_sd = None
        for s in range(5):
            loss_s, _, _ = _run_one_step(M, LEX, m_ref, opt_ref, cfg, rank, s, is_a9=False)
            losses_ref.append(loss_s)
            opt_ref.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=6.93)
            if s >= 1:
                opt_ref.update_swa(include_late=(s >= 2))
            if s == 1:
                s2_rank_sd = copy.deepcopy(opt_ref.rank_state_dict())
                s2_model_sd = copy.deepcopy(m_ref.state_dict())

        s2_shared_sd = _broadcast_shared_sd(s2_rank_sd, rank)

        # --- Arm B: Bidirectional hot-swap (`stock@s2 -> Unified A9 v9.3@s2..3 -> stock@s4`) ---
        m_a9 = _new_model()
        m_a9.load_state_dict(copy.deepcopy(s2_model_sd))
        opt_a9 = A9_OZ.ShardedInklingMuonH(m_a9, rank=rank, world=world)
        opt_a9.TAIL_ONLY_ZERO = True
        opt_a9.load_rank_state_dict(copy.deepcopy(s2_rank_sd), copy.deepcopy(s2_shared_sd))

        losses_hotswap = list(losses_ref[:2])
        a9_s4_rank_sd = None
        a9_s4_model_sd = None
        for s in (2, 3):
            loss_s, _, _ = _run_one_step(M, LEX, m_a9, opt_a9, cfg, rank, s, is_a9=True)
            losses_hotswap.append(loss_s)
            opt_a9.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=6.93)
            opt_a9.update_swa(include_late=(s >= 2))
            if s == 3:
                a9_s4_rank_sd = copy.deepcopy(opt_a9.rank_state_dict())
                a9_s4_model_sd = copy.deepcopy(m_a9.state_dict())

        keys_match = (set(a9_s4_rank_sd.keys()) == set(s2_rank_sd.keys()))
        a9_s4_shared_sd = _broadcast_shared_sd(a9_s4_rank_sd, rank)

        # Resume BACK into stock v1_130m at step 4 (`A9 -> stock` reverse hot-swap!):
        m_back = _new_model()
        m_back.load_state_dict(copy.deepcopy(a9_s4_model_sd))
        opt_back = STOCK_OZ.ShardedInklingMuonH(m_back, rank=rank, world=world)
        opt_back.TAIL_ONLY_ZERO = True
        opt_back.load_rank_state_dict(copy.deepcopy(a9_s4_rank_sd), copy.deepcopy(a9_s4_shared_sd))

        s = 4
        loss_back_4, _, _ = _run_one_step(M, LEX, m_back, opt_back, cfg, rank, s, is_a9=False)
        losses_hotswap.append(loss_back_4)
        opt_back.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=6.93)
        opt_back.update_swa(include_late=True)

        # Also continue A9 through step 4 and check export_folded_eval_state_dict + sync_avg_to_model!
        loss_a9_4, _, _ = _run_one_step(M, LEX, m_a9, opt_a9, cfg, rank, s, is_a9=True)
        opt_a9.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=6.93)
        opt_a9.update_swa(include_late=True)

        max_dloss = max(abs(a - b) for a, b in zip(losses_ref, losses_hotswap))
        max_dloss_a9_4 = abs(losses_ref[4] - loss_a9_4)

        eval_ref_master = opt_ref.export_folded_eval_state_dict(use_ema_slow=False)
        eval_a9_master = opt_a9.export_folded_eval_state_dict(use_ema_slow=False)
        eval_back_master = opt_back.export_folded_eval_state_dict(use_ema_slow=False)
        eval_ref_ema = opt_ref.export_folded_eval_state_dict(use_ema_slow=True)
        eval_a9_ema = opt_a9.export_folded_eval_state_dict(use_ema_slow=True)

        if rank == 0:
            max_deval_master_a9 = max(
                (eval_ref_master[k].float() - eval_a9_master[k].float()).abs().max().item()
                for k in eval_ref_master
            )
            max_deval_master_back = max(
                (eval_ref_master[k].float() - eval_back_master[k].float()).abs().max().item()
                for k in eval_ref_master
            )
            max_deval_ema_a9 = max(
                (eval_ref_ema[k].float() - eval_a9_ema[k].float()).abs().max().item()
                for k in eval_ref_ema
            )
        else:
            max_deval_master_a9 = max_deval_master_back = max_deval_ema_a9 = 0.0

        opt_ref.sync_avg_to_model("swa")
        opt_a9.sync_avg_to_model("swa")
        max_dswa_sync = max(
            (m_ref.state_dict()[k].float() - m_a9.state_dict()[k].float()).abs().max().item()
            for k in m_ref.state_dict()
        )
        opt_ref.restore_final_to_model()
        opt_a9.restore_final_to_model()

        m_a9.eval()
        with torch.inference_mode():
            ids_inf = torch.randint(4, V, (2, T), dtype=torch.long)
            cu_inf, mx_inf = M.doc_boundaries(ids_inf, eos_id=cfg["eos_id"])
            h_inf = m_a9.hidden(ids_inf.reshape(-1), cu_inf, mx_inf)
            inf_finite = bool(torch.isfinite(h_inf).all().item())
        opt_a9.close()

        # --- Test 2: Simulate `@nanotb-host` stripped fixed-mode `A10` (`sac_full`) port (`#aad67c1 #32` item 5) ---
        def _host_stripped_sac_full_block(M_mod, blk, hidden_states, normed_blocks, messages, meta):
            q, k, v, rel_states, sinks, q_in = ICK._pre(M_mod, blk, hidden_states, normed_blocks, messages, meta)
            attn_out = ICK._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, _far_or_fl = meta
            dtype = hidden_states.dtype
            a_f32 = M_mod._ATTN_POST(
                attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
            )
            if blk.is_block_boundary:
                normed_br = M_mod.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = hidden_states.float() + a_f32
            m_in = M_mod._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            m_h = M_mod.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)
            gate = torch.nn.functional.linear(m_h, blk.gate_proj.weight.to(dtype)).float()
            up = torch.nn.functional.linear(m_h, blk.up_proj.weight.to(dtype)).float()
            act = (
                torch.tanh(gate / blk.gate_cap) * blk.gate_cap * torch.sigmoid(gate)
                * (torch.tanh(up / blk.up_cap) * blk.up_cap)
            ).to(dtype)
            mlp_out = torch.nn.functional.linear(act, blk.down_proj.weight.to(dtype))
            sc_out = M_mod.static_sconv(mlp_out, blk.post_mlp_sconv, same1, same2, same3).float()
            if blk.post_mlp_scale is not None:
                sc_out = sc_out * blk.post_mlp_scale.float()
            return (residual + sc_out).to(dtype), normed_br

        def _host_stripped_grad_ckpt(fn, *args, use_reentrant=False, **kw):
            if isinstance(fn, M.Block) and not kw:
                return _host_stripped_sac_full_block(M, fn, *args)
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=use_reentrant, **kw)

        M.grad_ckpt = _host_stripped_grad_ckpt

        m_host_a10 = _new_model()
        m_host_a10.train()
        opt_host_a10 = A9_OZ.ShardedInklingMuonH(m_host_a10, rank=rank, world=world)
        opt_host_a10.TAIL_ONLY_ZERO = True

        _run_one_step(M, LEX, m_host_a10, opt_host_a10, cfg, rank, 0, is_a9=True, poison_check=False)
        _, host_a10_poison_nan, trace_after_host_a10 = _run_one_step(
            M, LEX, m_host_a10, opt_host_a10, cfg, rank, 1, is_a9=True, poison_check=True
        )
        opt_host_a10.close()

        # --- Test 3: Verify 25-line universal `grad_ckpt` + `_IAR2.block_attn_res_rms_norm` / `_BLOCK_AR` hook fix ---
        g_mod = M.Block.forward.__globals__
        st = g_mod["_sr27_mlp_hook_state"]

        orig_gc = g_mod["grad_ckpt"]
        def _universal_grad_ckpt(fn, *args, **kw):
            cb = getattr(fn, "_sr27_ag_cb", None)
            if cb is not None:
                cb()
            return orig_gc(fn, *args, **kw)
        g_mod["grad_ckpt"] = _universal_grad_ckpt

        def _wrap_ar_fn(orig_fn):
            def _wrapped(*args, **kw):
                res = orig_fn(*args, **kw)
                if st[0]:
                    q_arg = args[2] if len(args) > 2 else kw.get("query")
                    if q_arg is not None:
                        cb = getattr(q_arg, "_sr27_pre_mlp_cb", None)
                        if cb is not None:
                            cb()
                return res
            return _wrapped

        g_mod["_BLOCK_AR"] = _wrap_ar_fn(g_mod["_BLOCK_AR"])

        iar2 = g_mod.get("_IAR2")
        if iar2 is not None:
            for _attr in ("block_attn_res_rms_norm", "block_attn_res"):
                if hasattr(iar2, _attr):
                    setattr(iar2, _attr, _wrap_ar_fn(getattr(iar2, _attr)))

        m_host_fix = _new_model()
        m_host_fix.train()
        opt_host_fix = A9_OZ.ShardedInklingMuonH(m_host_fix, rank=rank, world=world)
        opt_host_fix.TAIL_ONLY_ZERO = True
        # Mirror arm/disarm onto blk0.mlp_res_query alongside blk0.gate_proj.weight:
        eng_fix = opt_host_fix._ag_engine
        orig_arm = eng_fix._arm_pre_mlp_hook
        orig_disarm = eng_fix._disarm_pre_mlp_hook
        def _arm_with_mrq():
            orig_arm()
            q_mrq = getattr(m_host_fix.layers[0], "mlp_res_query", None)
            cb = getattr(m_host_fix.layers[0].gate_proj.weight, "_sr27_pre_mlp_cb", None)
            if q_mrq is not None and cb is not None:
                q_mrq._sr27_pre_mlp_cb = cb
        def _disarm_with_mrq():
            q_mrq = getattr(m_host_fix.layers[0], "mlp_res_query", None)
            if q_mrq is not None and hasattr(q_mrq, "_sr27_pre_mlp_cb"):
                q_mrq._sr27_pre_mlp_cb = None
            orig_disarm()
        eng_fix._arm_pre_mlp_hook = _arm_with_mrq
        eng_fix._disarm_pre_mlp_hook = _disarm_with_mrq

        _run_one_step(M, LEX, m_host_fix, opt_host_fix, cfg, rank, 0, is_a9=True, poison_check=False)
        _, host_fix_poison_nan, trace_after_host_fix = _run_one_step(
            M, LEX, m_host_fix, opt_host_fix, cfg, rank, 1, is_a9=True, poison_check=True
        )
        opt_host_fix.close()

        if rank == 0:
            ret_q.put({
                "ok": True,
                "keys_match": keys_match,
                "max_dloss": max_dloss,
                "max_dloss_a9_4": max_dloss_a9_4,
                "max_deval_master_a9": max_deval_master_a9,
                "max_deval_master_back": max_deval_master_back,
                "max_deval_ema_a9": max_deval_ema_a9,
                "max_dswa_sync": max_dswa_sync,
                "inf_finite": inf_finite,
                "host_a10_poison_nan": host_a10_poison_nan,
                "trace_after_host_a10": trace_after_host_a10,
                "host_fix_poison_nan": host_fix_poison_nan,
                "trace_after_host_fix": trace_after_host_fix,
            })
    except Exception as exc:
        import traceback
        if rank == 0:
            ret_q.put({"ok": False, "err": traceback.format_exc()})
    finally:
        dist.destroy_process_group()


def main():
    ctx = mp.get_context("spawn")
    ret_q = ctx.Queue()
    world = 4
    port = 29644
    mp.spawn(_worker, args=(world, port, ret_q), nprocs=world, join=True)
    res = ret_q.get()
    print("RESULT:", res)
    assert res["ok"], res.get("err")


if __name__ == "__main__":
    main()
