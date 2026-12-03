"""One loaded-batch update, including backward and optimizer, excluding input wait and stats reduction."""
import time
import torch
import torch.distributed as dist


def measure(module, arm, device, update):
    prev = module._MLP_POST_NORMED
    try:
        module._MLP_POST_NORMED = arm
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.perf_counter()
        result = update()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - begin) * 1000
        gib = torch.cuda.max_memory_allocated(device) / 2**30
    finally:
        module._MLP_POST_NORMED = prev
    stats = torch.tensor([ms, gib], device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return result, stats.tolist()
