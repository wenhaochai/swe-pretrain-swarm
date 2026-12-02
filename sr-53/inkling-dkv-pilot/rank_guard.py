"""Publish rank zero's small integer decision or synchronized failure."""
import traceback
import torch
import torch.distributed as dist


def root_status(device,stage,fn):
    distributed=dist.is_initialized()
    code=torch.zeros((),device=device,dtype=torch.int32)
    if not distributed or dist.get_rank()==0:
        try:
            value=fn();code.fill_(0 if value is None else int(value))
        except Exception:
            code.fill_(-1)
            try:traceback.print_exc()
            except Exception:pass
    if distributed:dist.broadcast(code,src=0)
    result=code.item()
    if result<0:raise RuntimeError(f'rank zero failed: {stage}')
    return result
