"""2-rank CPU DDP end-to-end test of `train.py` (smoke + parity + segment resume)."""
from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
import torch.multiprocessing as mp


def _make_safe_data_view(root: str):
    os.makedirs(root, exist_ok=True)
    os.symlink("/data/train", os.path.join(root, "train"))
    if os.path.exists("/data/tokenizer"):
        os.symlink("/data/tokenizer", os.path.join(root, "tokenizer"))
    if os.path.exists("/data/tokenizer.json"):
        os.symlink("/data/tokenizer.json", os.path.join(root, "tokenizer.json"))


def _worker(rank: int, world: int, port: int, data_dir: str, out_dir: str, smoke_mode: bool):
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    if smoke_mode:
        os.environ["NANOTB_SMOKE"] = "1"
    else:
        os.environ.pop("NANOTB_SMOKE", None)
    sys.path.insert(0, "/workspace/a10_12b_parity200")
    import model as M
    import sr59_ckpt_policy as CP
    import train as TR

    M.CONFIG["seq_len"] = 64
    M.CONFIG["sliding_window_size"] = 32
    M.CONFIG["rel_extent"] = 32
    M.CONFIG["d_rel"] = 16
    CP.LADDER_SHAPES["1_2b"] = {
        "layers": 6,
        "hidden": 128,
        "inter": 192,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 32,
        "qk_l2_clip": 2.0 * (32.0 ** 0.5),
        "batch": 8,
        "B": 8,
        "micro": 1,
        "act_ckpt": True,
    }
    sys.argv = [
        "train.py",
        "--data", data_dir,
        "--out", out_dir,
        "--shape", "1_2b",
        "--seq_len", "64",
        "--frac", "0.001",
        "--max_steps", "4",
        "--compile", "0",
        "--ckpt_policy", "auto",
        "--allow_micro2", "1",
        "--parity_ref_steps", ("0" if smoke_mode else "4"),
    ]
    try:
        TR.main()
    except BaseException:
        import traceback
        traceback.print_exc()
        raise


def _ddp_resume_worker(rank: int, world: int, port: int):
    import copy
    import math
    import torch
    import torch.distributed as dist

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo")
    try:
        sys.path.insert(0, "/workspace/a10_12b_parity200")
        import cuda_kernels as CK
        import inkling_ckpt
        import inkling_sconv
        import inkling_static_sconv
        import model as M
        import optim_zero1 as OZ
        import sr59_ckpt_policy as CP
        import train as TR

        device = torch.device("cpu")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        CP.bind_inkling_ckpt(M, inkling_ckpt)
        V, T, bl, eos_id = 256, 64, 4, 255
        mcfg = dict(
            M.CONFIG,
            vocab=V, bos_id=254, eos_id=eos_id, eot_id=-1,
            layers=6, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32,
            qk_l2_clip_threshold=2.0 * math.sqrt(32.0),
            seq_len=T, sliding_window_size=32, d_rel=16, rel_extent=32,
            sconv_kernel_size=4, loop_start=0, loop_end=6, loop_num_passes=1,
            n_layers_per_attn_res_block=3, checkpoint_loop=True,
            full_attn_every=6, full_attn_offset=3,
            use_split_band=True, use_smear=True, indep_head=True, sublayer_scale=True,
            emb_drop=0.0,
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(0)
        opt = OZ.ShardedInklingMuonH(model, rank=rank, world=world, horizon_b2=True, mom_warm_steps=10,
                                     emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15)
        mtp_mod = TR.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(0)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
        mtp_views = []
        off = 0
        for p in mtp_params:
            fv = mtp_flat_buf[off : off + p.numel()].view_as(p)
            mtp_views.append(fv)
            p.grad = fv
            off += p.numel()
        mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=False)
        ce_ws = CK.DenseBF16CEWorkspace(chunk=2 * T, vocab=V, hidden=mcfg["hidden"], device=device, world=world)
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad)
        head_works: list = []
        w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42], dtype=torch.float32)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool)
        phi_lut = torch.full((V,), -1, dtype=torch.long)

        def run_step_fn(ids_bl, cats_bl, step_1idx, zero_lr=False, micro_override=1):
            cur_m = int(micro_override)
            cur_nm = bl // cur_m
            lr_cur = 0.0 if zero_lr else 0.01
            adam_lr_cur = 0.0 if zero_lr else 0.004
            micro_inputs, w_tot, w2_tot, w3_tot = CP.prepare_window_exact_micro_inputs(
                ids_bl, cats_bl, cur_m, eos_id, w_lut, 0.10, phi_lut, conj_cat_lut,
                False, 0.0, 0.0, mtp_cat_lut, 16, M.doc_boundaries,
            )
            w_stats = torch.stack([w_tot, w2_tot, w3_tot])
            dist.all_reduce(w_stats, op=dist.ReduceOp.SUM)
            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_views, mtp_params):
                p.grad = fv
            head_works.clear()
            gW_acc.zero_()
            loss_step = torch.zeros((), dtype=torch.float32)
            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, _, _, _, _) in enumerate(micro_inputs):
                is_last = (m_i == cur_nm - 1)
                h = model.hidden(ids_1d, cu, mx)
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m, w_stats[0], None, float(world), ce_ws,
                    (opt.g_head_sh if is_last else None), (head_works if is_last else None),
                    None, conj_m, 0.10, False, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                loss_step = loss_step + loss_m.detach()
                loss_m.backward()
            dist.all_reduce(loss_step, op=dist.ReduceOp.AVG)
            st = opt.step(lr_cur, adam_lr_cur, gW_acc, head_works, mom_cd_frac=0.0, batch_mult=1.0, fball_radius_scale=1.0)
            return loss_step, 0.0, 1.0, st

        g = torch.Generator().manual_seed(2000 + rank)
        b0 = (torch.randint(0, 254, (bl, T), generator=g), torch.randint(0, 9, (bl, T), generator=g, dtype=torch.uint8))
        b1 = (torch.randint(0, 254, (bl, T), generator=g), torch.randint(0, 9, (bl, T), generator=g, dtype=torch.uint8))
        cand_modes = CP.build_k_unckpt_modes(mcfg, k_none=4, fallback_mode="split")
        res = CP.verify_segment_resume(
            model=model, opt=opt, mtp_mod=mtp_mod, mtp_opt=mtp_opt,
            run_step_fn=run_step_fn, b0=b0, b1=b1,
            cand_modes=cand_modes, cand_micro=2, base_micro=1,
            seed=0, rank=rank, world=world, device=device,
        )
        assert res["resume_ok"], f"rank {rank} verify_segment_resume failed: {res}"
        assert not res["key_diff"], f"rank {rank} key_diff: {res}"
        assert res["abs_dloss_resume"] <= 1e-5, f"rank {rank} abs_dloss_resume: {res}"
        if rank == 0:
            print(f"[PASS] 2-rank DDP ShardedInklingMuonH verify_segment_resume (zero broadcast): {res}")
    finally:
        dist.destroy_process_group()


def main():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_ddp_resume_worker, args=(2, port), nprocs=2, join=True)

    data_dir = tempfile.mkdtemp(prefix="/tmp/sr59_ddp_data_")
    _make_safe_data_view(data_dir)
    try:
        for smoke_mode in (True, False):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            out_dir = tempfile.mkdtemp(prefix=f"/tmp/sr59_ddp_smoke{int(smoke_mode)}_")
            try:
                mp.spawn(_worker, args=(2, port, data_dir, out_dir, smoke_mode), nprocs=2, join=True)
                assert os.path.isfile(os.path.join(out_dir, "model.pt")), "missing model.pt"
                assert os.path.isfile(os.path.join(out_dir, "plan.json")), "missing plan.json"
                print(f"[PASS] 2-rank DDP full train.py pipeline (smoke={smoke_mode})")
            finally:
                shutil.rmtree(out_dir, ignore_errors=True)
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
