"""Two-rank Gloo fit/broadcast, error-path, and wall-cap broadcast smoke; synthetic inputs only."""
from datetime import timedelta
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent / "recipe"))
from marginal import fit_bias
from train import rank_zero_stage


def _worker(rank: int, world: int, init_method: str | None):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    if init_method is None:
        dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    else:
        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=45))
    toks = np.array([2, 2, 3, 6, 1, 2])
    off = np.array([[0, 3], [3, 6]])
    for malformed in (False, True):
        bias = torch.zeros(16)
        try:
            with rank_zero_stage(rank, "cpu", "marginal smoke") as write:
                if write:
                    bias.copy_(fit_bias(toks, off[:0] if malformed else off, 16, 1))
            dist.broadcast(bias, src=0)
        except RuntimeError as e:
            assert malformed and str(e) == "rank zero failed during marginal smoke"
        else:
            assert not malformed and torch.equal(bias, fit_bias(toks, off, 16, 1))
        dist.barrier()
    stop_flag = torch.tensor([1 if rank == 0 else 0], dtype=torch.int32)
    dist.broadcast(stop_flag, src=0)
    assert int(stop_flag.item()) == 1
    dist.destroy_process_group()
    print(f"rank {rank}: valid fit, error broadcast, and stop_flag broadcast passed", flush=True)


if __name__ == "__main__":
    if "RANK" in os.environ:
        _worker(int(os.environ["RANK"]), int(os.environ.get("WORLD_SIZE", "2")), None)
    else:
        with tempfile.TemporaryDirectory() as td:
            mp.spawn(_worker, args=(2, f"file://{td}/store"), nprocs=2, join=True)
