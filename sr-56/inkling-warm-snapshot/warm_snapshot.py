"""Partial snapshot for the owner Inkling trainer's two finite, zero-LR warmup steps."""
import torch


@torch.no_grad()
def snapshot(model, adam_params):
    # Omit only ordinary Adam parameters, not the norm-preserving AdamH head.
    omitted = {id(p) for p in adam_params}
    return {k: v.detach().clone() for k, v in model.state_dict(keep_vars=True).items()
            if id(v) not in omitted}


@torch.no_grad()
def restore(model, saved):
    state = model.state_dict(keep_vars=True)
    for k, v in saved.items():
        state[k].copy_(v)
