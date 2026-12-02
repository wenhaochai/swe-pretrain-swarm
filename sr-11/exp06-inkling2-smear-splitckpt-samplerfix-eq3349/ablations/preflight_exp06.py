#!/usr/bin/env python3
"""Comprehensive preflight suite for `/workspace/exp06/` (`sr-11/exp06`)."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import copy
import glob
import re
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/exp06")
import model as M
import optim_zero1 as OZ
import train as TR

# Bypass C++ Inductor compile on CPU so unit preflight runs in seconds
M._SLIDE_PRE = M._sliding_attn_pre
M._FULL_PRE = M._full_attn_pre
M._ATTN_POST = M._attn_out_and_sconv
M._MLP_POST = M._mlp_and_sconv
M._MSG_GATE = M._msg_gate_fn
OZ._muon_shard_c_row = OZ._muon_shard_step_row
OZ._muon_shard_c_col = OZ._muon_shard_step_col
OZ._adamh_sh1_c = OZ._adamh_sharded_part1
OZ._adamh_sh2_c = OZ._adamh_sharded_part2


def test_banned_strings():
    banned = re.compile(
        r"(rendercopy|pointer|fit_pointer|copy_mixer|copy_engine|copysam|suffix_prior)",
        re.IGNORECASE,
    )
    hits = []
    for p in sorted(glob.glob("/workspace/exp06/**/*", recursive=True)):
        bn = os.path.basename(p)
        if banned.search(bn):
            hits.append((p, "filename", bn))
        if os.path.isfile(p) and not p.endswith((".pyc", ".so")):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                for ln, line in enumerate(f, 1):
                    m = banned.search(line)
                    if m:
                        hits.append((p, f"line {ln}", m.group(0)))
    assert len(hits) == 0, f"BANNED STRINGS FOUND: {hits}"
    print("[PASS] 0 banned copy/pointer strings across all filenames & lines in /workspace/exp06/")


def test_split_ckpt_and_lexve_equiv():
    for ve_mode in ("none", "phys4", "pass5"):
        cfg_base = dict(
            M.CONFIG,
            vocab=256,
            bos_id=254,
            eos_id=255,
            seq_len=64,
            layers=6,
            loop_start=2,
            loop_end=4,
            loop_num_passes=4,
            hidden=64,
            heads=4,
            kv_heads=2,
            head_dim=16,
            inter=192,
            sliding_window_size=16,
            n_layers_per_attn_res_block=2,
            loop_gate_rank=8,
            ve_mode=ve_mode,
            use_smear=True,
        )
        torch.manual_seed(1234)
        m_nockpt = M.Inkling2Mini(dict(cfg_base, checkpoint_loop=False, split_loop_ckpt=False))
        m_fullckpt = copy.deepcopy(m_nockpt)
        m_fullckpt.c["checkpoint_loop"] = True
        m_fullckpt.c["split_loop_ckpt"] = False
        m_splitckpt = copy.deepcopy(m_nockpt)
        m_splitckpt.c["checkpoint_loop"] = True
        m_splitckpt.c["split_loop_ckpt"] = True

        # Verify parameter partition disjointness & completeness in ShardedInklingMuonH
        opt = OZ.ShardedInklingMuonH(m_splitckpt, rank=0, world=1, row_eq_alpha=0.25, ve_lr_scale=1.0)
        opt_ids = (
            [id(p) for p in opt.muon_params]
            + [id(opt.head), id(opt.emb)]
            + [id(p) for p in opt.ve_params]
            + [id(p) for p in opt.non_2d]
        )
        model_ids = [id(p) for p in m_splitckpt.parameters()]
        assert len(opt_ids) == len(set(opt_ids)) == len(model_ids), (
            f"Param partition mismatch for {ve_mode}: opt={len(opt_ids)} uniq={len(set(opt_ids))} mdl={len(model_ids)}"
        )

        # Count forward_attn calls per step
        ids = torch.randint(0, 254, (2, 32), dtype=torch.long)
        ids[0, 15] = 255  # <eos> boundary inside sequence to test smear + doc_boundaries
        cu, mx = M.doc_boundaries(ids, eos_id=255)
        ids_1d = ids.view(-1)
        tgt = torch.randint(0, 256, (64,), dtype=torch.long)

        def run_and_count(mdl):
            calls = [0]
            origs = []
            for blk in mdl.layers:
                orig_fn = blk.forward_attn
                origs.append((blk, orig_fn))
                def wrapped(*a, _fn=orig_fn, **kw):
                    calls[0] += 1
                    return _fn(*a, **kw)
                blk.forward_attn = wrapped
            try:
                mdl.zero_grad(set_to_none=True)
                h = mdl.hidden(ids_1d, cu, mx)
                loss = F.cross_entropy(mdl.lm_head(h), tgt)
                loss.backward()
            finally:
                for blk, orig_fn in origs:
                    blk.forward_attn = orig_fn
            none_grads = [n for n, p in mdl.named_parameters() if p.grad is None]
            assert none_grads == [], f"NONE_GRADS for {ve_mode}: {none_grads}"
            return float(loss.item()), calls[0]

        loss_no, calls_no = run_and_count(m_nockpt)
        loss_full, calls_full = run_and_count(m_fullckpt)
        loss_split, calls_split = run_and_count(m_splitckpt)

        # 2 prelude + 2*4=8 looped + 2 coda = 12 logical visits
        # Full ckpt recomputes 8 looped visits -> 12 + 8 = 20 attention forwards
        # Split ckpt does NOT recompute forward_attn -> 12 attention forwards!
        assert calls_no == 12 and calls_full == 20 and calls_split == 12, (
            f"Unexpected attn call counts: no={calls_no}, full={calls_full}, split={calls_split}"
        )
        assert abs(loss_no - loss_split) < 1e-6 and abs(loss_full - loss_split) < 1e-6

        max_grad_diff = 0.0
        for (n, p0), (_, ps) in zip(m_nockpt.named_parameters(), m_splitckpt.named_parameters()):
            d = float((p0.grad - ps.grad).abs().max().item())
            max_grad_diff = max(max_grad_diff, d)
        assert max_grad_diff < 1e-5, f"Grad diff too large ({ve_mode}): {max_grad_diff}"

        # Step optimizer twice to verify row_eq_alpha + ve_params update cleanly
        for st in (1, 2):
            opt.zero_grads()
            m_splitckpt.lm_head.weight.grad = None
            h = m_splitckpt.hidden(ids_1d, cu, mx)
            loss = F.cross_entropy(m_splitckpt.lm_head(h), tgt)
            loss.backward()
            opt.step(
                lr=0.01,
                adam_lr=0.005,
                gW_full_or_pad=m_splitckpt.lm_head.weight.grad.float(),
                head_works_list=[],
                mom_cd_frac=0.0,
                batch_mult=1.0,
            )
        opt.sync_fp32_to_model()

        # Verify _build_norm_swa_state_dict does NOT rescale embed.weight or ve_embeds.*
        raw_sd = {k: v.detach().float().clone() for k, v in m_splitckpt.state_dict().items()}
        half_sd = {k: v * 0.5 for k, v in raw_sd.items()}
        norm_sd = TR._build_norm_swa_state_dict(half_sd, raw_sd)
        assert torch.allclose(norm_sd["embed.weight"], half_sd["embed.weight"])
        for k in norm_sd:
            if k.startswith("ve_embeds."):
                assert torch.allclose(norm_sd[k], half_sd[k]), f"{k} should not be Frobenius-rescaled!"

        print(
            f"[PASS] ve_mode={ve_mode:5s} | NONE_GRADS=[] | attn_calls: full_ckpt={calls_full} -> split_ckpt={calls_split} "
            f"| max_grad_diff={max_grad_diff:.2e} | opt+norm_swa OK"
        )


def test_sampler_inversion_fix():
    # Synthetic corpus with >=4 distinct repos so `use_repo == True`:
    # repo_fail_only has ONLY res=0, whereas repo_a/b/c have res=1 + res=0.
    offs = np.array([[i * 2000, (i + 1) * 2000] for i in range(6)], dtype=np.int64)
    res = np.array([1, 0, 1, 1, 0, 0], dtype=np.int8)
    repos = ["repo_a", "repo_a", "repo_b", "repo_c", "repo_fail_only", "repo_fail_only"]
    insts = [f"i{k}" for k in range(6)]
    prompt_hashes = np.arange(101, 107, dtype=np.int64)

    p_buggy, _, _ = TR.compute_selection_plan(
        offs, (res, repos, insts), prompt_hashes, set(),
        T=1024, one_win_per_sess=False, tier_a_frac=0.40,
        repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22, repo_norm_q=True,
    )
    p_fixed, _, _ = TR.compute_selection_plan(
        offs, (res, repos, insts), prompt_hashes, set(),
        T=1024, one_win_per_sess=False, tier_a_frac=0.40,
        repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22, repo_norm_q=False,
    )
    assert p_buggy[4] > p_buggy[1] * 3.0 and p_fixed[0] > p_fixed[4] * 3.0, (
        f"Expected inversion fixed: buggy={p_buggy}, fixed={p_fixed}"
    )
    print(
        f"[PASS] Sampler inversion fix verified: buggy(repo_norm_q=1)={np.round(p_buggy, 4).tolist()} "
        f"-> fixed(repo_norm_q=0)={np.round(p_fixed, 4).tolist()}"
    )


if __name__ == "__main__":
    test_banned_strings()
    test_split_ckpt_and_lexve_equiv()
    test_sampler_inversion_fix()
    print("[ALL UNIT PREFLIGHTS PASSED]")
