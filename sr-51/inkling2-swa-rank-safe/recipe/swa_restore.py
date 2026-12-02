"""Install rank zero's complete SWA candidate, or stop all ranks before evaluation/save."""
import torch
import torch.distributed as dist


@torch.no_grad()
def restore_candidate(model, state, label, rank, world, use_ddp):
    error = [None]
    if rank == 0:
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:
            error[0] = f'{type(exc).__name__}: {exc}'
    distributed = use_ddp and world > 1
    if distributed:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f'cannot install SWA {label}: {error[0]}')
    if distributed:
        for tensor in model.state_dict().values():
            if tensor.numel():
                dist.broadcast(tensor, src=0)
