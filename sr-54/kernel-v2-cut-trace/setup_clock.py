"""Wall seconds for named setup sections. Not the judge's setup or total seconds."""
import time
import torch
import torch.distributed as dist


def start(device):
    torch.cuda.synchronize(device)
    return time.perf_counter()


def finish(begin, device):
    torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter()-begin, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()
