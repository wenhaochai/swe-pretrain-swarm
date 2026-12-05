"""2-rank Gloo DDP test of /workspace/a3_partabc_200/a3_parity_200.py::run_preclock_suite + parse_a3_job.py."""
from __future__ import annotations

import os
import sys
import time
import types

TARGET_DIR = sys.argv[1] if len(sys.argv) > 1 else "/workspace/a3_partabc_v3_200"
sys.path.insert(0, TARGET_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import a3_parity_200 as AP  # noqa: E402
import train as TR  # noqa: E402

# CPU shims for CUDA-only calls inside run_preclock_suite
torch.cuda.synchronize = lambda *a, **kw: None
torch.cuda.manual_seed = lambda *a, **kw: None
torch.cuda.reset_peak_memory_stats = lambda *a, **kw: None
torch.cuda.max_memory_allocated = lambda *a, **kw: 1024 * 1024 * 512
torch.cuda.empty_cache = lambda *a, **kw: None

_orig_adamw = torch.optim.AdamW


def _cpu_safe_adamw(*a, **kw):
    kw["fused"] = False
    return _orig_adamw(*a, **kw)


torch.optim.AdamW = _cpu_safe_adamw


class _NoPinLoader(TR.InklingLoader):
    def __init__(self, stream, B, rank, world, seed, start_step=0, pin=True):
        super().__init__(stream, B, rank, world, seed, start_step=start_step, pin=False)


class _DummyCTok:
    vocab_size = 512
    bos_id = 509
    eos_id = 510
    eot_id = 511
    special_tokens = {"<bos>": 509, "<eos>": 510, "<|eot_id|>": 511}
    system_bodies = {}
    pb = [bytes([i % 128]) for i in range(512)]

    def token_to_id(self, s: str) -> int | None:
        return self.special_tokens.get(s)


class _DummyStream:
    def __init__(self, n_seqs: int, T: int):
        self.n = n_seqs
        self.T = T
        rng = np.random.default_rng(0)
        self.ids = rng.integers(0, 500, size=(n_seqs, T), dtype=np.uint16)
        self.ids[:, 63] = 510
        self.cats = rng.integers(0, 9, size=(n_seqs, T), dtype=np.uint8)

    def window(self, idx: int):
        i = int(idx) % self.n
        return torch.from_numpy(self.ids[i].astype(np.int64)), torch.from_numpy(self.cats[i])


import socket
import torch.multiprocessing as mp


def _worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    device = torch.device("cpu")

    AP.LADDER_SPECS = {
        "130m": dict(layers=6, hidden=64, inter=128, heads=4, kv_heads=2, head_dim=64, batch=2, micro=1, act_ckpt=0),
        "300m": dict(layers=6, hidden=64, inter=128, heads=4, kv_heads=2, head_dim=64, batch=2, micro=1, act_ckpt=0),
        "520m": dict(layers=6, hidden=64, inter=128, heads=4, kv_heads=2, head_dim=64, batch=4, micro=2, act_ckpt=0),
        "1_2b": dict(layers=6, hidden=128, inter=256, heads=4, kv_heads=2, head_dim=128, batch=2, micro=1, act_ckpt=1),
    }

    TR.M.configure_kernel_set("gd_joint_opt", size="130m")
    TR.OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    ctok = _DummyCTok()
    stream = _DummyStream(n_seqs=16, T=64)
    phi_arr = np.full(512, -1, dtype=np.int32)
    canon_lut = np.arange(256, dtype=np.uint8)
    base_args = types.SimpleNamespace(seq_len=64, seed=0, lr_mult=0.90, compile=0, mtp_cap=32, ce_chunk=64)

    def _build_cfg(t_args, ct):
        cfg = TR.build_model_config(t_args, ct)
        cfg["sliding_window_size"] = 16
        cfg["rel_extent"] = 16
        return cfg

    recs, ref_130m_base, ref_130m_modes = AP.run_preclock_suite(
        steps=2,
        t_proc0=time.perf_counter(),
        max_wall_s=300.0,
        base_args=base_args,
        ctok=ctok,
        stream=stream,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        rank=rank,
        world=world,
        device=device,
        build_model_config_fn=_build_cfg,
        loader_cls=_NoPinLoader,
        mtp_cls=TR.ToolCallMTPAdapter,
        step_wsd_fn=TR.step_wsd_schedule,
        aux_sched_fn=TR.compute_aux_schedules,
    )
    assert len(recs) in (15, 16), f"Expected 15 or 16 records, got {len(recs)}"
    assert ref_130m_base is not None
    rec_12b_abc = [r for r in recs if r["size"] == "1_2b" and r["mode"].startswith("part_abc")][-1]
    assert "vs_abba_base" in rec_12b_abc and "vs_g1_base" in rec_12b_abc
    if rank == 0:
        print(f"DDP_PARITY200_SUITE_OK ({len(recs)} preclock + 1 clocked, {TARGET_DIR}): {[r['mode'] for r in recs if r['size']=='1_2b']}", flush=True)
    dist.destroy_process_group()


def main() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(2, port), nprocs=2, join=True)


if __name__ == "__main__":
    main()
