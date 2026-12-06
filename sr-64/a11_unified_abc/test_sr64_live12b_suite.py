"""2-rank DDP CPU verification of `sr64_live12b_suite.run_live_12b_abba_suite` (`sr-64`, `#aad67c1 #37/#38`)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SUB_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "a11_live12b_gda2_sac_a4_abba")
)


class DummyTok:
    vocab_size = 256
    bos_id = 1
    eos_id = 2
    special_tokens = {"<|eot_id|>": 3}
    system_bodies = {}
    pb = [bytes([i % 128]) for i in range(256)]

    def token_to_id(self, s: str):
        return self.special_tokens.get(s)


class DummyStream:
    def __init__(self, n_win: int, T: int):
        self.n = n_win
        self.T = T
        rng = np.random.default_rng(123)
        self.arr = rng.integers(4, 250, size=(n_win, T), dtype=np.uint16)
        self.arr[:, 63::64] = 2
        self.cat = rng.integers(0, 9, size=(n_win, T), dtype=np.uint8)

    def window(self, wid: int):
        return self.arr[wid].astype(np.int64), self.cat[wid]


def _worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    try:
        _worker_inner(rank, world, init_file, out_dir)
    except BaseException:
        import traceback
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise


def _worker_inner(rank: int, world: int, init_file: str, out_dir: str) -> None:
    if SUB_DIR not in sys.path:
        sys.path.insert(0, SUB_DIR)
    import model as M
    import sr64_live12b_suite as L12
    import train as TR

    if rank == 0:
        with torch.inference_mode():
            cfg = dict(
                M.CONFIG,
                vocab=256,
                layers=4,
                loop_start=1,
                loop_end=4,
                hidden=64,
                inter=128,
                heads=4,
                kv_heads=2,
                head_dim=16,
                rel_dim=8,
                rel_extent=16,
                sliding_window_size=32,
                seq_len=64,
                checkpoint_loop=False,
            )
            m = M.Inkling2Mini(cfg).eval()
            ids = torch.randint(0, 256, (2, 64))
            cu, mx = M.doc_boundaries(ids, eos_id=2)
            assert m.hidden(ids.reshape(-1), cu, mx).shape == (128, 64)

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)

    TR.LADDER_SHAPES["tiny_cpu"] = dict(
        layers=6,
        hidden=64,
        inter=128,
        heads=4,
        kv_heads=2,
        head_dim=16,
        batch=4,
        micro=1,
        act_ckpt=1,
        qk_l2_clip=16.0,
    )
    args = argparse.Namespace(
        data="/tmp",
        out=out_dir,
        seed=0,
        frac=0.01,
        lr_mult=0.9,
        seq_len=128,
        layers=6,
        hidden=64,
        inter=128,
        heads=4,
        kv_heads=2,
        head_dim=16,
        qk_l2_clip=16.0,
        batch=4,
        micro=1,
        act_ckpt=1,
        compile=0,
        ce_chunk=128,
        mtp_cap=64,
        log_every=2,
    )
    ctok = DummyTok()
    stream = DummyStream(128, 128)
    phi_arr = np.full(256, -1, dtype=np.int64)
    canon_lut = np.arange(256, dtype=np.int64)

    t_hooks = types.SimpleNamespace(
        apply_shape_preset=TR.apply_shape_preset,
        LADDER_SHAPES=TR.LADDER_SHAPES,
        build_model_config=TR.build_model_config,
        ToolCallMTPAdapter=TR.ToolCallMTPAdapter,
        InklingLoader=TR.InklingLoader,
        step_wsd_schedule=TR.step_wsd_schedule,
        compute_aux_schedules=TR.compute_aux_schedules,
        cpu_pg=None,
        w_flag_cpu=torch.zeros(1, dtype=torch.int32),
    )
    rep = L12.run_live_12b_abba_suite(
        t_hooks,
        args,
        ctok,
        stream,
        phi_arr,
        canon_lut,
        device=torch.device("cpu"),
        rank=rank,
        world=world,
        n_steps=6,
        warmup_timed=2,
        run_cg_ckpt_abba=False,
        shape_name="tiny_cpu",
    )
    assert rep["abba_ac_ckpt_cg0"]["status"] == "ok", rep["abba_ac_ckpt_cg0"]
    assert rep["abba_ac_ckpt_cg0"]["cross_max_abs_dloss"]["max_all4"] == 0.0, rep["abba_ac_ckpt_cg0"]
    assert rep["abba_ac_ckpt_cg0"]["resume_hotswap_20_to_25"]["max_abs_dloss_21_25"] == 0.0
    assert rep["abba_ac_ckpt_cg0"]["folded_keys_identical"] is True
    assert rep["abba_ac_ckpt_cg0"]["rank_state_keys_identical"] is True
    assert rep["abba_ac_ckpt_cg0"]["arms"]["A_off_0"]["sac_full_visits"] > 0
    assert rep["abba_ac_ckpt_cg0"]["arms"]["B_on_0"]["sac_full_visits"] > 0
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print(
            "2RANK_LIVE12B_SUITE_CPU_PASS",
            json.dumps(
                {
                    "sac_visits": rep["abba_ac_ckpt_cg0"]["arms"]["B_on_0"]["sac_full_visits"],
                    "cross_dloss": rep["abba_ac_ckpt_cg0"]["cross_max_abs_dloss"],
                    "hotswap": rep["abba_ac_ckpt_cg0"]["resume_hotswap_20_to_25"],
                }
            ),
            flush=True,
        )


def main() -> None:
    tmp_d = tempfile.mkdtemp(prefix="sr64_l12_spawn_")
    try:
        init_f = os.path.join(tmp_d, "rdzv")
        out_d = os.path.join(tmp_d, "out")
        os.makedirs(out_d, exist_ok=True)
        mp.spawn(_worker, args=(2, init_f, out_d), nprocs=2, join=True)
    finally:
        shutil.rmtree(tmp_d, ignore_errors=True)


if __name__ == "__main__":
    main()
