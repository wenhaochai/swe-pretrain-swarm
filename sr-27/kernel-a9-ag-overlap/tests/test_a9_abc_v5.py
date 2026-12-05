"""8-rank Gloo + `TRITON_INTERPRET=1` verification for Unified Area A9 (`Part A v2 + Part B v3 + Part C`).

Verifies:
  1. Exact 8-rank step-by-step parity (`P_sh`, `head_sh`, `emb`, `non_2d`, `muon_params`, `head_act`, `SWA`, `EMA`,
     `export_folded_eval_state_dict`) between `/opt/start/mainline/v1_130m/optim_zero1.py` and unified
     `a9_unified_abc/optim_zero1.py` on a synthetic Inkling-topology model with **7 canonical Muon groups**
     (`b0_keys` = 1, `b1_keys` = 1, `b2_keys` = 5 -> Stage-2 `w_act_b2_slab` + direct-slab Triton `bucket2` active!).
  2. `set_a9_mode` mutual-exclusion switching (`stock` -> `part_b_v3` -> `part_ab_v3` -> `part_abc_v3` -> `stock`)
     and 3-way `rank_state_dict()` <-> `load_rank_state_dict()` cross-compatibility (`v1_130m` <-> `abc_v3`).
  3. `torch.inference_mode()` scorer forward safety.
"""
from __future__ import annotations

import copy
import importlib.util
import os
import sys
import tempfile

os.environ["TRITON_INTERPRET"] = "1"
os.environ.pop("NANOTB_CPU_BF16_TEST", None)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT_DIR)
import lexical as LEX
import optim_zero1 as OZ_ABC


def _load_v1_oz():
    spec = importlib.util.spec_from_file_location("oz_v1_ref", "/opt/start/mainline/v1_130m/optim_zero1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ToyLayer(nn.Module):
    """7 distinct canonical 2D shapes `(min(r,c), max(r,c))` + non-2D vectors so `len(b2_keys) == 5`!"""

    def __init__(self, d: int = 32, inter: int = 48):
        super().__init__()
        self.w_up = nn.Parameter(torch.randn(inter, d) * 0.02)      # (32, 48) transposed -> b0
        self.w_down = nn.Parameter(torch.randn(d, inter) * 0.02)    # (32, 48) contiguous -> b0
        self.w_q = nn.Parameter(torch.randn(d, d) * 0.02)           # (32, 32) -> b1
        self.w_kv = nn.Parameter(torch.randn(16, d) * 0.02)         # (16, 32) -> b2[0]
        self.w_smear = nn.Parameter(torch.randn(d, 12) * 0.02)      # (12, 32) transposed -> b2[1]
        self.w_gate = nn.Parameter(torch.randn(8, d) * 0.02)        # (8, 32) -> b2[2]
        self.w_proj = nn.Parameter(torch.randn(6, 24) * 0.02)       # (6, 24) -> b2[3]
        self.w_tiny = nn.Parameter(torch.randn(16, 4) * 0.02)       # (4, 16) transposed -> b2[4]
        self.rmsnorm = nn.Parameter(torch.ones(d))                  # 1D non_2d
        self.conv_k = nn.Parameter(torch.randn(d, 1, 4) * 0.02)     # 3D non_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.rmsnorm
        u = (h @ self.w_up.t()) @ self.w_down.t()
        q = h @ self.w_q.t()
        kv = (h @ self.w_kv.t()).repeat(1, 2)
        sm = (h @ self.w_smear)[:, :8].repeat(1, 4)
        gt = (h @ self.w_gate.t()).repeat(1, 4)
        pr = (h[:, :24] @ self.w_proj.t())[:, :4].repeat(1, 8)
        tn = (h[:, :16] @ self.w_tiny).repeat(1, 8)
        cv = self.conv_k.sum() * 1e-3
        return x + 0.1 * (u + q + kv + sm + gt + pr + tn) + cv


class _ToyInkling(nn.Module):
    def __init__(self, vocab: int = 76, d: int = 32, layers: int = 4):
        super().__init__()
        self.c = {"loop_num_passes": 1}
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyLayer(d=d) for _ in range(layers)])
        self.norm_f = nn.Parameter(torch.ones(d))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        # Idempotent surface_rows map (`[V, 3]`, `rows[rows[:, c], c] == rows[:, c]`)
        rows = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        for idx in range(60, vocab):
            rows[idx, 0] = idx - 40
            rows[idx, 1] = idx - 30
            rows[idx, 2] = idx - 20
        self.surface_rows = rows
        self.head_surface_rows = rows.clone()
        self._ws_dirty = True

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        ew = LEX.compose_vocab(self.embed.weight, self.surface_rows)
        x = ew.index_select(0, ids)
        for blk in self.layers:
            x = blk(x)
        return x * self.norm_f

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.hidden(ids) @ self.lm_head.weight.t()


def _worker(rank: int, world: int, init_file: str):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        OZ_V1 = _load_v1_oz()
        torch.manual_seed(2026)
        m_v1 = _ToyInkling()
        LEX.zero_non_owner_(m_v1.embed.weight.data, m_v1.surface_rows)
        LEX.zero_non_owner_(m_v1.lm_head.weight.data, m_v1.head_surface_rows)
        m_abc = copy.deepcopy(m_v1)

        opt_v1 = OZ_V1.ShardedInklingMuonH(
            m_v1, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
        )
        opt_abc = OZ_ABC.ShardedInklingMuonH(
            m_abc, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10, emb_wd=0.04, head_row_eq=0.15
        )
        assert opt_abc._ag_engine._use_b2_slab, "Expected Stage-2 b2_slab to be enabled for >=2 small groups!"
        assert len(opt_abc._ag_engine.b2_keys) == 5, f"Expected 5 b2_keys, got {len(opt_abc._ag_engine.b2_keys)}"
        assert opt_abc._ag_engine._head_active_quads_i32.shape == (16, 4), (
            f"Expected (16, 4) active quads, got {opt_abc._ag_engine._head_active_quads_i32.shape}"
        )
        opt_abc.warmup_compiled_helpers()
        opt_abc.reset_from_model()
        # Force TILES_PER_CTA = 4 on all buckets so every CTA crosses multi-matrix CUM_TILES boundaries!
        for bkt in (opt_abc._ag_engine.bucket0, opt_abc._ag_engine.bucket1, opt_abc._ag_engine.bucket2):
            bkt.tiles_per_cta = 4
            bkt.num_ctas = (bkt.total_tiles + 3) // 4

        for step in range(1, 5):
            g_gen = torch.Generator().manual_seed(9000 + step * 31 + rank)
            ids = torch.randint(0, 76, (24,), generator=g_gen)

            # Reference v1 step
            opt_v1.zero_grads()
            h1 = m_v1.hidden(ids)
            logits1 = h1.float() @ opt_v1.head_act.float().t()
            loss1 = (logits1.square().mean())
            loss1.backward()
            gW1 = torch.zeros_like(opt_v1.head_act_pad, dtype=torch.float32)
            gW1[:76] = (2.0 * logits1.detach().t() @ h1.detach().float()) / float(logits1.numel())
            hw1 = [dist.all_reduce(gW1, op=dist.ReduceOp.AVG, async_op=True)]
            st1 = opt_v1.step(0.015, 0.006, gW1, hw1, mom_cd_frac=0.1 * step, batch_mult=1.0)

            # Unified ABC step (with backward hooks armed + `aux_ar_buf` MTP reduction check!)
            opt_abc.zero_grads()
            opt_abc.begin_backward_comm()
            h2 = m_abc.hidden(ids)
            logits2 = h2.float() @ opt_abc.head_act.float().t()
            loss2 = (logits2.square().mean())
            loss2.backward()
            gW2 = torch.zeros_like(opt_abc.head_act_pad, dtype=torch.float32)
            gW2[:76] = (2.0 * logits2.detach().t() @ h2.detach().float()) / float(logits2.numel())
            hw2 = [dist.all_reduce(gW2, op=dist.ReduceOp.AVG, async_op=True)]
            aux_buf = torch.full((16,), float(rank + step), dtype=torch.float32)
            st2 = opt_abc.step(
                0.015, 0.006, gW2, hw2, mom_cd_frac=0.1 * step, batch_mult=1.0, aux_ar_buf=aux_buf
            )
            expected_aux = sum(float(r + step) for r in range(world)) / float(world)
            assert float((aux_buf - expected_aux).abs().max().item()) <= 1e-6, (
                f"Step {step} aux_ar_buf was not all-reduced: got {aux_buf[0].item()} vs {expected_aux}"
            )

            opt_v1.update_swa(include_late=(step >= 2))
            opt_abc.update_swa(include_late=(step >= 2))
            opt_v1.update_ema()
            opt_abc.update_ema()

            d_loss = abs(float(loss1.item()) - float(loss2.item()))
            assert d_loss <= 1e-6, f"Step {step} loss mismatch: {d_loss}"
            assert opt_abc.use_rs_bucket_balance is True
            for k in opt_v1.P_sh:
                dp = float((opt_v1.P_sh[k] - opt_abc.to_stock_shard(opt_abc.P_sh[k], k)).abs().max().item())
                assert dp <= 1e-5, f"Step {step} P_sh[{k}] mismatch: {dp}"
            dh = float((opt_v1.head_act.float() - opt_abc.head_act.float()).abs().max().item())
            assert dh <= 1e-5, f"Step {step} head_act mismatch: {dh}"
            for (n1, p1), (n2, p2) in zip(m_v1.named_parameters(), m_abc.named_parameters()):
                dp_m = float((p1.float() - p2.float()).abs().max().item())
                assert dp_m <= 1e-5, f"Step {step} param {n1} mismatch: {dp_m}"
            for sk in ("gnorm_muon", "gnorm_head", "gnorm_emb", "gnorm_adam"):
                ds = abs(float(st1[sk].item()) - float(st2[sk].item()))
                assert ds <= 1e-5, f"Step {step} stat {sk} mismatch: {ds}"

        # Check `export_folded_eval_state_dict` parity + `inference_mode` forward
        ev1 = opt_v1.export_folded_eval_state_dict(use_ema_slow=True)
        ev2 = opt_abc.export_folded_eval_state_dict(use_ema_slow=True)
        if rank == 0:
            for k in ev1:
                de = float((ev1[k].float() - ev2[k].float()).abs().max().item())
                assert de <= 1e-5, f"export_folded_eval_state_dict[{k}] mismatch: {de}"
            m_inf = _ToyInkling()
            m_inf.load_state_dict(ev2)
            m_inf.eval()
            with torch.inference_mode():
                out_inf = m_inf(torch.randint(0, 76, (16,)))
                assert torch.isfinite(out_inf).all()

        # Verify 3-way `rank_state_dict()` <-> `load_rank_state_dict()` (`v1_130m` <-> `abc_v3`) + `set_a9_mode`!
        rsd_v1 = opt_v1.rank_state_dict()
        rsd_abc = opt_abc.rank_state_dict()
        assert list(rsd_v1.keys()) == list(rsd_abc.keys()), f"Schema mismatch: {rsd_v1.keys()} vs {rsd_abc.keys()}"
        for dict_k in ("P_sh", "pn_init", "buf_sh", "v_bufs", "swa_P_sh", "swa_late_P_sh", "ema_fast_P_sh", "ema_slow_P_sh"):
            assert rsd_v1[dict_k] is not None and rsd_abc[dict_k] is not None, dict_k
            for gk in rsd_v1[dict_k]:
                d_sd = float((rsd_v1[dict_k][gk].float() - rsd_abc[dict_k][gk].float()).abs().max().item())
                assert d_sd <= 1e-5, f"rank_state_dict[{dict_k}][{gk}] mismatch: {d_sd}"
        if rank == 0:
            for gk in rsd_v1["w_act_tot"]:
                d_wt = float((rsd_v1["w_act_tot"][gk].float() - rsd_abc["w_act_tot"][gk].float()).abs().max().item())
                assert d_wt <= 1e-5, f"rank_state_dict[w_act_tot][{gk}] mismatch: {d_wt}"

        sh_v1 = [copy.deepcopy(rsd_v1) if rank == 0 else None]
        sh_abc = [copy.deepcopy(rsd_abc) if rank == 0 else None]
        dist.broadcast_object_list(sh_v1, src=0)
        dist.broadcast_object_list(sh_abc, src=0)

        # Load `abc_v3` checkpoint into `v1_130m` optimizer AND `v1_130m` checkpoint into `abc_v3` optimizer!
        opt_v1.load_rank_state_dict(copy.deepcopy(rsd_abc), copy.deepcopy(sh_abc[0]))
        opt_abc.load_rank_state_dict(copy.deepcopy(rsd_v1), copy.deepcopy(sh_v1[0]))

        # Cycle `set_a9_mode` across all 4 modes and ensure inactive slabs are freed
        for rs_m, ag_m, z1_m in ((False, False, False), (False, True, False), (True, True, False), (True, True, True)):
            opt_abc.set_a9_mode(rs_overlap=rs_m, ag_overlap=ag_m, zero1_adam=z1_m)
            if rs_m:
                assert len(opt_abc.g_tot_buf) == 0 and opt_abc._rs_mgr is not None
            else:
                assert opt_abc._rs_mgr is None
            if z1_m:
                assert opt_abc.adam_flat_buf is None and opt_abc._unsharded_adam is None and opt_abc.zero1_adam is not None
            else:
                assert opt_abc.zero1_adam is None and opt_abc.adam_flat_buf is not None

        # Also test BF16 `act_dtype` (`stock` vs `part_abc_v3`) including Stage-2 `b2_sh_slab -> w_act_b2_slab` BF16 Triton unpack!
        os.environ["NANOTB_CPU_BF16_TEST"] = "1"
        torch.manual_seed(4096)
        mb_ref = _ToyInkling()
        LEX.zero_non_owner_(mb_ref.embed.weight.data, mb_ref.surface_rows)
        LEX.zero_non_owner_(mb_ref.lm_head.weight.data, mb_ref.head_surface_rows)
        mb_abc = copy.deepcopy(mb_ref)
        ob_ref = OZ_ABC.ShardedInklingMuonH(
            mb_ref, rank=rank, world=world, rs_overlap=False, zero1_adam=False, emb_wd=0.04, head_row_eq=0.15
        )
        ob_ref._ag_engine.enable_async_overlap = False
        ob_abc = OZ_ABC.ShardedInklingMuonH(
            mb_abc, rank=rank, world=world, rs_overlap=True, zero1_adam=True, emb_wd=0.04, head_row_eq=0.15
        )
        assert ob_ref.act_dtype == torch.bfloat16 and ob_abc.act_dtype == torch.bfloat16
        for bkt in (ob_abc._ag_engine.bucket0, ob_abc._ag_engine.bucket1, ob_abc._ag_engine.bucket2):
            bkt.tiles_per_cta = 4
            bkt.num_ctas = (bkt.total_tiles + 3) // 4
        for step_b in range(1, 4):
            gb = torch.Generator().manual_seed(7700 + step_b * 17 + rank)
            ids_b = torch.randint(0, 76, (24,), generator=gb)

            ob_ref.zero_grads()
            hb1 = mb_ref.hidden(ids_b)
            lg1 = hb1.float() @ ob_ref.head_act.float().t()
            ls1 = lg1.square().mean()
            ls1.backward()
            gw_b1 = torch.zeros_like(ob_ref.head_act_pad, dtype=torch.float32)
            gw_b1[:76] = (2.0 * lg1.detach().t() @ hb1.detach().float()) / float(lg1.numel())
            ob_ref.step(0.015, 0.006, gw_b1, [dist.all_reduce(gw_b1, op=dist.ReduceOp.AVG, async_op=True)])

            out_bf16_hits = [0]
            orig_col = OZ_ABC._muon_shard_c_col
            orig_row = OZ_ABC._muon_shard_c_row
            if step_b == 3:
                def _wrap_col(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype, out_bf16=None):
                    res = orig_col(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype)
                    if out_bf16 is not None:
                        out_bf16.copy_(res)
                        out_bf16_hits[0] += 1
                        return out_bf16
                    return res

                def _wrap_row(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype, out_bf16=None):
                    res = orig_row(P_sh, pn_init, g_raw_sh, buf_sh, v_buf_sh, clip_coef, mom, lr, v_alpha, bc2, fball_scale, act_dtype)
                    if out_bf16 is not None:
                        out_bf16.copy_(res)
                        out_bf16_hits[0] += 1
                        return out_bf16
                    return res

                OZ_ABC._muon_shard_c_col = _wrap_col
                OZ_ABC._muon_shard_c_row = _wrap_row
            try:
                ob_abc.zero_grads()
                ob_abc.begin_backward_comm()
                hb2 = mb_abc.hidden(ids_b)
                lg2 = hb2.float() @ ob_abc.head_act.float().t()
                ls2 = lg2.square().mean()
                ls2.backward()
                gw_b2 = torch.zeros_like(ob_abc.head_act_pad, dtype=torch.float32)
                gw_b2[:76] = (2.0 * lg2.detach().t() @ hb2.detach().float()) / float(lg2.numel())
                ob_abc.step(0.015, 0.006, gw_b2, [dist.all_reduce(gw_b2, op=dist.ReduceOp.AVG, async_op=True)])
            finally:
                OZ_ABC._muon_shard_c_col = orig_col
                OZ_ABC._muon_shard_c_row = orig_row
            if step_b == 3:
                assert out_bf16_hits[0] == 5, f"Expected 5 zero-copy b2_sh_slab out_bf16 writes, got {out_bf16_hits[0]}"

            assert abs(float(ls1.item()) - float(ls2.item())) <= 1e-5
            assert torch.equal(ob_ref.head_act, ob_abc.head_act), "BF16 head_act bit mismatch!"
            for k_sh in ob_ref.P_sh:
                d_psh = float((ob_ref.P_sh[k_sh] - ob_abc.to_stock_shard(ob_abc.P_sh[k_sh], k_sh)).abs().max().item())
                assert d_psh <= 1e-6, f"BF16 step {step_b} P_sh[{k_sh}] FP32 master diff: {d_psh}"
            for (nb1, pb1), (_, pb2) in zip(mb_ref.named_parameters(), mb_abc.named_parameters()):
                dp_bf = float((pb1.float() - pb2.float()).abs().max().item())
                assert dp_bf <= 2e-4, f"BF16 step {step_b} {nb1} diff: {dp_bf}"

        ob_ref.close()
        ob_abc.close()
        opt_abc.close()
        assert ob_abc._rs_mgr is None and ob_abc.zero1_adam is None and mb_abc.embed.weight.grad is None

        # 5. Real `Inkling2Mini` + `inkling_ckpt.split_block` verification of Part B v7:
        #    - Shape-adaptive `Largest-First + Head-Last` (`< 384 MiB`)
        #    - `Attention-First` (`b2 -> b1 -> b0_L0/b0_rest -> head`) + pre-`_MLP_POST` wait + `blk1` `b0_rest` wait
        #    - `compile_blocks` post-init re-wrap + `step_has_sync_barrier=True` `Head-First + Largest-First`!
        import model as M_REAL
        import inkling_ckpt as ICKPT

        tiny_cfg = dict(
            vocab=64,
            hidden=128,
            inter=192,
            layers=3,
            heads=4,
            kv_heads=2,
            head_dim=32,
            d_rel=4,
            rel_extent=8,
            sliding_window_size=8,
            n_layers_per_attn_res_block=2,
            loop_num_passes=1,
            loop_start=0,
            loop_end=0,
            qk_l2_clip_threshold=16.0,
        )
        m_real_ref = M_REAL.Inkling2Mini(tiny_cfg)
        m_real_ref.init_weights(seed=2026)
        m_real_ab = copy.deepcopy(m_real_ref)
        m_real_c_ref = copy.deepcopy(m_real_ref)
        m_real_abc = copy.deepcopy(m_real_ref)

        os.environ.pop("NANOTB_CPU_BF16_TEST", None)
        or_ref = OZ_V1.ShardedInklingMuonH(m_real_ref, rank=rank, world=world, emb_wd=0.04, head_row_eq=0.15)
        or_ab = OZ_ABC.ShardedInklingMuonH(
            m_real_ab, rank=rank, world=world, rs_overlap=True, ag_overlap=True, zero1_adam=False, emb_wd=0.04, head_row_eq=0.15
        )
        or_c_ref = OZ_ABC.ShardedInklingMuonH(
            m_real_c_ref,
            rank=rank,
            world=world,
            rs_overlap=False,
            rs_bucket_balance=True,
            ag_overlap=False,
            zero1_adam=True,
            emb_wd=0.04,
            head_row_eq=0.15,
        )
        or_abc = OZ_ABC.ShardedInklingMuonH(
            m_real_abc, rank=rank, world=world, rs_overlap=True, ag_overlap=True, zero1_adam=True, emb_wd=0.04, head_row_eq=0.15
        )
        eng_r = or_abc._ag_engine
        assert eng_r._b0_is_pure_mlp is True and eng_r._defer_mlp_ag is True, (
            f"Expected pure-MLP deferred AG on real Inkling2Mini, got {eng_r._b0_is_pure_mlp}, {eng_r._defer_mlp_ag}"
        )
        assert eng_r._shape_prefers_attn_first is False, "Tiny model (<384 MiB) must default to Largest-First!"
        assert eng_r._has_split_b0 is True, "Expected split b0_l0 (3 mats) + b0_rest (6 mats) on 3-layer Inkling2Mini!"
        assert eng_r.bucket0_l0.n_mats == 3 and eng_r.bucket0_rest.n_mats == 6, (
            f"Expected (3, 6) split b0 mats, got ({eng_r.bucket0_l0.n_mats}, {eng_r.bucket0_rest.n_mats})"
        )
        assert eng_r.bucket0.all_aligned_64 is True and eng_r.bucket0.any_trans is True
        assert eng_r.bucket0_l0.all_aligned_64 is True and eng_r.bucket0_l0.any_trans is True
        assert eng_r.bucket0_rest.all_aligned_64 is True and eng_r.bucket0_rest.any_trans is True
        assert eng_r.bucket1.all_aligned_64 is True and eng_r.bucket1.any_trans is False
        assert eng_r.bucket2._subplans is not None, "Expected b2 fast+tail subplan split on real Inkling2Mini"
        assert eng_r.bucket2._subplans[0].all_aligned_64 is True and eng_r.bucket2._subplans[0].any_trans is False
        assert eng_r.bucket2._subplans[1].block_m == 16 and eng_r.bucket2._subplans[1].block_n == 64

        # Verify Part B v7 4-stage wait timeline (`blk0_entry -> blk0_pre_mlp -> blk1_entry -> head_wait`)
        # on BOTH uncheckpointed `Block.forward` AND `inkling_ckpt.split_block`!
        cu_r = torch.tensor([0, 8, 16], dtype=torch.int32)
        for use_split in (False, True):
            if use_split:
                ICKPT.patch(M_REAL)
                m_real_abc.c["grad_ckpt"] = True
            else:
                m_real_abc.c["grad_ckpt"] = False

            seen_states = []
            orig_attn_post = M_REAL._ATTN_POST
            orig_mlp_wrapper = M_REAL._MLP_POST
            orig_mlp_normed_wrapper = M_REAL._MLP_POST_NORMED
            inner_mlp = getattr(orig_mlp_wrapper, "_sr27_inner_fn", orig_mlp_wrapper)
            inner_mlp_normed = getattr(orig_mlp_normed_wrapper, "_sr27_inner_fn", orig_mlp_normed_wrapper)
            call_layer_attn = [0]
            call_layer_mlp = [0]

            def _spy_attn_post(*a, **kw):
                li = call_layer_attn[0]
                call_layer_attn[0] += 1
                if li in (0, 1):
                    seen_states.append(
                        (
                            f"attn_post_L{li}",
                            eng_r._pending_b2,
                            eng_r._pending_b1,
                            eng_r._pending_b0_l0,
                            eng_r._pending_b0_rest,
                            eng_r._pending_head,
                        )
                    )
                return orig_attn_post(*a, **kw)

            def _spy_inner_mlp(*a, **kw):
                li = call_layer_mlp[0]
                call_layer_mlp[0] += 1
                if li == 0:
                    seen_states.append(
                        (
                            "inside_mlp_L0",
                            eng_r._pending_b2,
                            eng_r._pending_b1,
                            eng_r._pending_b0_l0,
                            eng_r._pending_b0_rest,
                            eng_r._pending_head,
                        )
                    )
                return inner_mlp(*a, **kw)

            # Test that calling `compile_blocks()` (or replacing `_MLP_POST` inside `compile_blocks`)
            # automatically re-wraps `_MLP_POST` & `_MLP_POST_NORMED` around the SAME shared `_sr27_mlp_hook_state`!
            M_REAL._ATTN_POST = _spy_attn_post
            orig_cb_fn = M_REAL.compile_blocks
            shared_state = M_REAL._sr27_mlp_hook_state
            assert eng_r._mlp_hook_state is shared_state and or_ab._ag_engine._mlp_hook_state is shared_state
            M_REAL._MLP_POST = _spy_inner_mlp
            from sr27_comm_ag import _install_mlp_hooks_into_globals
            # Simulate `compile_blocks()` overwriting `_MLP_POST` and `_wrapped_compile_blocks` re-wrapping it:
            M_REAL.__dict__.pop("_sr27_mlp_hook_state", None)
            def _fake_compile_blocks(**_kw):
                M_REAL._MLP_POST = _spy_inner_mlp
                M_REAL._MLP_POST_NORMED = inner_mlp_normed
            M_REAL.compile_blocks = _fake_compile_blocks
            M_REAL._MLP_POST = inner_mlp
            M_REAL._MLP_POST_NORMED = inner_mlp_normed
            M_REAL._sr27_mlp_hook_state = shared_state
            # Re-bind `_MLP_POST` / `compile_blocks` onto `shared_state` via `_install_mlp_hooks_into_globals`:
            M_REAL.__dict__.pop("_sr27_mlp_hook_state", None)
            new_state = _install_mlp_hooks_into_globals(m_real_abc.layers[0])
            eng_r._mlp_hook_state = new_state
            or_ab._ag_engine._mlp_hook_state = new_state
            M_REAL.compile_blocks()  # Must preserve `_sr27` pre-MLP wrapper around `_spy_inner_mlp`!
            assert getattr(M_REAL._MLP_POST, "_sr27_is_mlp_wrapper", False) is True
            assert getattr(M_REAL._MLP_POST_NORMED, "_sr27_is_mlp_wrapper", False) is True

            try:
                eng_r.last_hook_trace.clear()
                eng_r._active_attn_first = True
                eng_r._pending_b2 = True
                eng_r._pending_b1 = True
                eng_r._pending_b0 = False
                eng_r._pending_b0_l0 = True
                eng_r._pending_b0_rest = True
                eng_r._pending_head = True
                eng_r._arm_pre_mlp_hook()
                ids_spy = torch.randint(0, 64, (16,), generator=torch.Generator().manual_seed(99 + int(use_split)))
                m_real_abc.train(True)
                h_spy = m_real_abc.hidden(ids_spy, cu_r, max_seqlen=8)
                (h_spy.square().mean()).backward()
                m_real_abc.zero_grad(set_to_none=True)
            finally:
                M_REAL._ATTN_POST = orig_attn_post
                M_REAL.__dict__.pop("_sr27_mlp_hook_state", None)
                M_REAL._MLP_POST = inner_mlp
                M_REAL._MLP_POST_NORMED = inner_mlp_normed
                M_REAL.compile_blocks = getattr(orig_cb_fn, "_sr27_orig_compile_blocks", orig_cb_fn)
                restored_state = _install_mlp_hooks_into_globals(m_real_abc.layers[0])
                eng_r._mlp_hook_state = restored_state
                or_ab._ag_engine._mlp_hook_state = restored_state

            # 1) During Layer-0 `_ATTN_POST` (AFTER `_attn_call`!): `b2/b1` waited, `b0_l0`, `b0_rest`, AND `head` still overlapping!
            assert seen_states[0] == ("attn_post_L0", False, False, True, True, True), (
                f"use_split={use_split}: expected b0_l0/b0_rest/head still pending during _ATTN_POST L0, got {seen_states}"
            )
            # 2) Inside Layer-0 `_MLP_POST`: `b0_l0` waited right before MLP0, `b0_rest` AND `head` STILL overlapping!
            assert seen_states[1] == ("inside_mlp_L0", False, False, False, True, True), (
                f"use_split={use_split}: expected b0_l0 waited & b0_rest+head pending inside _MLP_POST L0, got {seen_states}"
            )
            # 3) During Layer-1 `_ATTN_POST`: `b0_rest` waited at `blk1` entry, `head` STILL overlapping!
            assert seen_states[2] == ("attn_post_L1", False, False, False, False, True), (
                f"use_split={use_split}: expected b0_rest waited at blk1 & head pending, got {seen_states}"
            )
            assert eng_r.last_hook_trace == ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"], (
                f"use_split={use_split}: unexpected hook trace {eng_r.last_hook_trace}"
            )
            assert not eng_r.has_pending() and eng_r._mlp_hook_state[0] == 0

        m_real_abc.c["grad_ckpt"] = False
        eng_ab = or_ab._ag_engine
        for step_r in range(1, 6):
            # Steps 1-2: default Largest-First + Head-Last; Steps 3-4: Attention-First + Split b0 + Head-Last;
            # Step 5: `step_has_sync_barrier=True` (`Head-First + Largest-First`)!
            for e_cur in (eng_ab, eng_r):
                if step_r in (1, 2):
                    e_cur._shape_prefers_attn_first = False
                    e_cur.step_has_sync_barrier = False
                elif step_r in (3, 4):
                    e_cur._shape_prefers_attn_first = True
                    e_cur.step_has_sync_barrier = False
                else:
                    e_cur._shape_prefers_attn_first = True
                    e_cur.step_has_sync_barrier = True

            gr = torch.Generator().manual_seed(8800 + step_r * 19 + rank)
            ids_r = torch.randint(0, 64, (16,), generator=gr)

            def _run_one(m_cur, o_cur, arm_bwd: bool):
                o_cur.zero_grads()
                if arm_bwd:
                    o_cur.begin_backward_comm()
                h_cur = m_cur.hidden(ids_r, cu_r, max_seqlen=8)
                tr = list(o_cur._ag_engine.last_hook_trace) if hasattr(o_cur, "_ag_engine") else []
                lg_cur = h_cur @ o_cur.head_act.t()
                ls_cur = lg_cur.square().mean()
                ls_cur.backward()
                gw_cur = (2.0 * lg_cur.detach().t() @ h_cur.detach()) / float(lg_cur.numel())
                dist.all_reduce(gw_cur, op=dist.ReduceOp.AVG)
                o_cur.step(0.015, 0.006, gw_cur, [])
                return float(ls_cur.item()), tr

            ls_v1, _ = _run_one(m_real_ref, or_ref, arm_bwd=False)
            ls_ab, tr_ab = _run_one(m_real_ab, or_ab, arm_bwd=True)
            ls_c_ref, _ = _run_one(m_real_c_ref, or_c_ref, arm_bwd=False)
            ls_abc, tr_abc = _run_one(m_real_abc, or_abc, arm_bwd=True)

            if step_r == 2:
                assert tr_ab == ["blk0_entry", "head_wait"] and tr_abc == ["blk0_entry", "head_wait"], (
                    f"Expected Largest-First + Head-Last trace on step 2, got {tr_ab}, {tr_abc}"
                )
            elif step_r == 4:
                expected_af = ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"]
                assert tr_ab == expected_af and tr_abc == expected_af, (
                    f"Expected Attention-First + Split b0 + Head-Last trace on step 4, got {tr_ab}, {tr_abc}"
                )

            # 1) Parity of Part A v4 (bucket-balanced) + Part B v7.1 vs untouched stock v1_130m across all 3 schedules!
            if step_r == 1:
                assert abs(ls_v1 - ls_ab) == 0.0, f"Step 1 AB vs V1 loss diff: {ls_v1} vs {ls_ab}"
                for (nr1, pr1), (_, pr2) in zip(m_real_ref.named_parameters(), m_real_ab.named_parameters()):
                    dr = float((pr1 - pr2).abs().max().item())
                    assert dr <= 1e-6, f"Step 1 AB vs V1 {nr1} diff: {dr}"
            else:
                assert abs(ls_v1 - ls_ab) <= 5e-4, f"Step {step_r} AB vs V1 loss diff: {ls_v1} vs {ls_ab}"

            # 2) Exact 0-ULP parity of Unified A+B+C vs non-overlapped balanced Part C across all 3 schedules!
            assert abs(ls_c_ref - ls_abc) == 0.0, f"Step {step_r} ABC vs C_ref loss diff: {ls_c_ref} vs {ls_abc}"
            for (nr1, pr1), (_, pr2) in zip(m_real_c_ref.named_parameters(), m_real_abc.named_parameters()):
                dr = float((pr1 - pr2).abs().max().item())
                assert dr == 0.0, f"Step {step_r} ABC vs C_ref {nr1} diff: {dr}"

            # 3) Unified A+B+C vs stock v1_130m (FP64 vs FP32 Adam norm): exact step 1 & tight 5-step loss parity!
            if step_r == 1:
                assert abs(ls_v1 - ls_abc) == 0.0
                for (nr1, pr1), (_, pr2) in zip(m_real_ref.named_parameters(), m_real_abc.named_parameters()):
                    assert float((pr1 - pr2).abs().max().item()) <= 1e-6
            else:
                assert abs(ls_v1 - ls_abc) <= 5e-3, f"Step {step_r} ABC vs V1 loss diff: {ls_v1} vs {ls_abc}"

        or_ab.close()
        or_c_ref.close()

        import sr27_comm_ag as SR27_MOD
        v_res = SR27_MOD.verify_sr27_cuda(torch.device("cpu"))
        assert v_res["unpack_max_diff"] == 0.0 and v_res["fold_max_diff"] == 0.0
        or_abc._ag_engine.rebuild_head_fold()
        or_abc.close()
        assert or_abc._ag_engine.b2_sh_slab is None and or_abc._ag_engine.w_act_b2_slab is None
        assert getattr(m_real_abc, "_sr27_eng_ref", None) is None
        assert getattr(m_real_abc.layers[0], "_sr27_ag_cb", None) is None
        assert getattr(m_real_abc.layers[0], "_sr27_post_attn_cb", None) is None
        assert getattr(m_real_abc.layers[1], "_sr27_ag_cb", None) is None

        if rank == 0:
            print("ALL_8RANK_A9_ABC_V5_TESTS_PASSED", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _verify_sm90_ptx_subprocess():
    import subprocess
    code = """
import os, sys
os.environ.pop("TRITON_INTERPRET", None)
sys.path.insert(0, sys.argv[1])
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import sr27_comm_ag as sr27
import sr36_zero1_adam as sr36
import sr54_comm_rs as sr54

target = GPUTarget("cuda", 90, 64)
sig = {"SRC_PTRS": "*i64", "DST_PTRS": "*i64", "CUM_TILES": "*i32", "MAT_META": "*i32", "TOTAL_TILES": "i32"}

cc_b1 = triton.compile(
    ASTSource(
        fn=sr27._bucket_unpack_multitile_kernel,
        signature=sig,
        constexprs={
            "N_MATS": 24, "LOG2_STEPS": 5, "SRC_BF16": True, "ALL_DST_FP32": True,
            "BLOCK_M": 64, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": True, "ANY_TRANS": False,
        },
    ),
    target=target, options={"num_warps": 4},
)
ptx_b1 = cc_b1.asm["ptx"]
assert "st.global.v4.b32" in ptx_b1 and "L1::evict_first" in ptx_b1 and ".shared" not in ptx_b1, ptx_b1[:500]

cc_b0 = triton.compile(
    ASTSource(
        fn=sr27._bucket_unpack_multitile_kernel,
        signature=sig,
        constexprs={
            "N_MATS": 36, "LOG2_STEPS": 6, "SRC_BF16": True, "ALL_DST_FP32": True,
            "BLOCK_M": 64, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": True, "ANY_TRANS": True,
        },
    ),
    target=target, options={"num_warps": 4},
)
ptx_b0 = cc_b0.asm["ptx"]
assert "ld.global.L1::evict_first.L2::cache_hint.v4.b32" in ptx_b0 and "st.global.v4.b32" in ptx_b0

for n_m, l2_s in ((3, 2), (51, 6), (69, 7)):
    cc_b0_sp = triton.compile(
        ASTSource(
            fn=sr27._bucket_unpack_multitile_kernel,
            signature=sig,
            constexprs={
                "N_MATS": n_m, "LOG2_STEPS": l2_s, "SRC_BF16": True, "ALL_DST_FP32": True,
                "BLOCK_M": 64, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": True, "ANY_TRANS": True,
            },
        ),
        target=target, options={"num_warps": 4},
    )
    ptx_sp = cc_b0_sp.asm["ptx"]
    assert "ld.global.L1::evict_first.L2::cache_hint.v4.b32" in ptx_sp and "st.global.v4.b32" in ptx_sp and ".local" not in ptx_sp

cc_b2_tail = triton.compile(
    ASTSource(
        fn=sr27._bucket_unpack_multitile_kernel,
        signature=sig,
        constexprs={
            "N_MATS": 18, "LOG2_STEPS": 5, "SRC_BF16": True, "ALL_DST_FP32": True,
            "BLOCK_M": 16, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": True, "ANY_TRANS": True,
        },
    ),
    target=target, options={"num_warps": 4},
)
ptx_b2_tail = cc_b2_tail.asm["ptx"]
assert "st.global.v4.b32" in ptx_b2_tail and cc_b2_tail.metadata.shared == 2048, (cc_b2_tail.metadata.shared, ptx_b2_tail[:400])

cc_fold = triton.compile(
    ASTSource(
        fn=sr27._fold_head_active_quads_kernel,
        signature={"W_PTR": "*bf16", "QUADS_PTR": "*i32"},
        constexprs={"D_STRIDE": 2048, "S1": 1024, "S2": 1536, "S3": 1792, "BLOCK_D": 128},
    ),
    target=target, options={"num_warps": 1},
)
ptx_fold = cc_fold.asm["ptx"]
assert "st.global.v4.b32" in ptx_fold and "L1::evict_first" in ptx_fold

cc_pack = triton.compile(
    ASTSource(
        fn=sr54._bucket_pack_grads_2d_kernel,
        signature={
            "slab_ptr": "*fp32", "grad_ptrs_ptr": "*i64", "tile_prefix_ptr": "*i32",
            "mat_d_out_ptr": "*i32", "mat_d_in_ptr": "*i32", "mat_grid_c_ptr": "*i32",
            "mat_mode_ptr": "*i8", "mat_dst_off_ptr": "*i64", "total_tiles": "i32",
        },
        constexprs={"N_MATS": 28, "LOG2_STEPS": 5, "BLOCK": 64, "TILES_PER_CTA": 4},
    ),
    target=target, options={"num_warps": 4},
)
ptx_pack = cc_pack.asm["ptx"]
pk_st_preds = set(ln.strip().split()[0] for ln in ptx_pack.splitlines() if "@%p" in ln and "st.global.b32" in ln)
assert "st.global.v4.b32" in ptx_pack and "L1::evict_first" in ptx_pack and ".local" not in ptx_pack
assert len(pk_st_preds) >= 256, f"Part A v3 unaligned mask predicate collapse detected: {len(pk_st_preds)}"

cc_b2_unaligned = triton.compile(
    ASTSource(
        fn=sr27._bucket_unpack_multitile_kernel,
        signature=sig,
        constexprs={
            "N_MATS": 8, "LOG2_STEPS": 3, "SRC_BF16": False, "ALL_DST_FP32": True,
            "BLOCK_M": 16, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": False, "ANY_TRANS": True,
        },
    ),
    target=target, options={"num_warps": 4},
)
ptx_b2_unaligned = cc_b2_unaligned.asm["ptx"]
b2u_preds = set(ln.strip().split()[0] for ln in ptx_b2_unaligned.splitlines() if "@%p" in ln and "st.global" in ln)
assert ".local" not in ptx_b2_unaligned and len(b2u_preds) >= 32, f"Part B v6 unaligned tail check failed: {len(b2u_preds)}"

cc_sq = triton.compile(
    ASTSource(
        fn=sr36._sr36_partial_sq_2group_kernel,
        signature={
            "emb_g_ptr": "*fp32", "n2d_g_ptr": "*fp32", "partials_ptr": "*fp64",
            "emb_valid_elems": "i32", "n2d_valid_elems": "i32",
        },
        constexprs={"N_TILES_EMB": 1000, "TILE": 16384, "BLOCK": 1024},
    ),
    target=target, options={"num_warps": 4},
)
assert "ld.global.v4.b32" in cc_sq.asm["ptx"] and ".local" not in cc_sq.asm["ptx"]
triton.compile(
    ASTSource(
        fn=sr36._sr36_reduce_partials_2group_kernel,
        signature={
            "partials_ptr": "*fp64", "sq_pair_ptr": "*fp64",
            "n_tiles_emb": "i32", "n_tiles_n2d": "i32",
        },
        constexprs={"BLOCK_RED": 512},
    ),
    target=target, options={"num_warps": 4},
)
for ws in (False, True):
    for hn in (False, True):
        cc_adam = triton.compile(
            ASTSource(
                fn=sr36._sr36_clipped_adamw_2group_kernel,
                signature={
                    "sq_pair_ptr": "*fp64", "gnorm_out_ptr": "*fp32",
                    "step0_ptr": "*fp32", "step1_ptr": "*fp32",
                    "step0_new": "fp32", "step1_new": "fp32",
                    "emb_p_ptr": "*fp32", "emb_g_ptr": "*fp32", "emb_m_ptr": "*fp32", "emb_v_ptr": "*fp32",
                    "emb_numel": "i32", "wd_fac_0": "fp32", "step_sz_0": "fp32", "bc2_sqrt_0": "fp32",
                    "n2d_p_ptr": "*fp32", "n2d_g_ptr": "*fp32", "n2d_m_ptr": "*fp32", "n2d_v_ptr": "*fp32",
                    "n2d_numel": "i32", "step_sz_1": "fp32", "bc2_sqrt_1": "fp32",
                    "mgn": "fp32", "b1": "fp32", "one_m_b1": "fp32",
                    "b2": "fp32", "one_m_b2": "fp32", "eps": "fp32",
                },
                constexprs={"N_UPD_EMB": 8192, "HAS_N2D": hn, "WRITE_STEP_GPU": ws, "BLOCK_UPD": 1024},
            ),
            target=target, options={"num_warps": 4},
        )
        ptx_adam = cc_adam.asm["ptx"]
        assert "st.global.v4.b32" in ptx_adam and "L1::evict_first" in ptx_adam and ".local" not in ptx_adam
print("SM90_PTX_ALL_3_SLICES_VERIFIED", flush=True)
"""
    subprocess.run([sys.executable, "-c", code, _ROOT_DIR], check=True)


def _verify_a10_dispatch_block_hook():
    import types
    import inkling_ckpt as _ickpt
    import sr27_comm_ag as sr27

    orig_split = _ickpt.split_block
    orig_hooked = getattr(_ickpt, "_sr27_split_hooked", False)
    orig_dispatch = getattr(_ickpt, "dispatch_block", None)
    calls = []
    try:
        _ickpt._sr27_split_hooked = False
        _ickpt.dispatch_block = lambda M, blk, h, nb, msg, meta: ("dispatched", len(calls))
        sr27._ensure_inkling_ckpt_hooked()
        blk0 = types.SimpleNamespace(_sr27_ag_cb=lambda: calls.append("ag_cb"))
        out = _ickpt.dispatch_block(None, blk0, None, None, None, None)
        assert calls == ["ag_cb"] and out == ("dispatched", 1), (calls, out)
    finally:
        _ickpt.split_block = orig_split
        _ickpt._sr27_split_hooked = orig_hooked
        if orig_dispatch is None:
            if hasattr(_ickpt, "dispatch_block"):
                delattr(_ickpt, "dispatch_block")
        else:
            _ickpt.dispatch_block = orig_dispatch


def _verify_5shape_rs_bucket_balance():
    import model as M_S
    import sr54_comm_rs as sr54

    shapes = [
        ("130m_v1", 9, 768, 2048, 12, 4, 64),
        ("130m_ladder", 12, 512, 576, 8, 2, 64),
        ("300m", 12, 768, 2688, 12, 4, 64),
        ("520m", 24, 1024, 3328, 16, 4, 64),
        ("1.2b", 18, 2048, 5696, 16, 4, 128),
    ]
    ratios = {}
    for name, L, D, I, H, KV, hd in shapes:
        cfg = dict(
            vocab=128, hidden=D, inter=I, layers=L, heads=H, kv_heads=KV, head_dim=hd,
            act_ckpt=0, qk_l2_clip=16.0, loop_num_passes=1, loop_start=0, loop_end=L,
        )
        with torch.device("meta"):
            m = M_S.Inkling2Mini(cfg)
        muon_params = [p for blk in m.layers for _, p in blk.named_parameters() if p.ndim == 2]
        is_tr = [bool(p.shape[0] > p.shape[1]) for p in muon_params]
        groups = {}
        for i, p in enumerate(muon_params):
            key = (p.shape[1], p.shape[0]) if is_tr[i] else tuple(p.shape)
            groups.setdefault(key, []).append(i)
        bal = sr54.compute_bucket_balanced_layout(m, muon_params, groups, world=8)
        stock_bytes = sum(len(bal["padded_idx"][k]) * k[0] * k[1] * 4 for k in groups)
        oi_lh = sr54.map_muon_params_to_layers(m, muon_params)
        _, lranges = sr54.compute_rs_layer_ranges(L)
        l2b = {li: bi for bi, (lo, hi) in enumerate(lranges) for li in range(lo, hi + 1)}
        b_ois = [[] for _ in lranges]
        for oi in range(len(muon_params)):
            b_ois[l2b[oi_lh[oi][0]]].append(oi)
        slab_bytes = 0
        for ois in b_ois:
            if not ois:
                continue
            r_cols = [0] * 8
            for oi in ois:
                key, slot = bal["param_to_slot"][oi]
                per_k = len(bal["padded_idx"][key]) // 8
                r_own = slot // per_k
                r_cols[r_own] = ((r_cols[r_own] + 3) & ~3) + key[0] * key[1]
            b_cols = ((max(r_cols) + 3) & ~3)
            slab_bytes += 8 * b_cols * 4
        ratio = slab_bytes / float(stock_bytes)
        assert ratio <= 1.12, f"Shape {name} RS slab ratio too high: {ratio:.4f}"
        ratios[name] = (round(slab_bytes / (1024**3), 4), round(ratio, 4))
    print(f"5SHAPE_BUCKET_BALANCED_RATIOS_VERIFIED: {ratios}", flush=True)


if __name__ == "__main__":
    _verify_5shape_rs_bucket_balance()
    _verify_a10_dispatch_block_hook()
    _verify_sm90_ptx_subprocess()
    with tempfile.NamedTemporaryFile() as tf:
        mp.spawn(_worker, args=(8, tf.name), nprocs=8, join=True)
