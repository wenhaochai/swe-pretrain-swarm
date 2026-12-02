"""For the deterministic, bufferless Inkling pilot, before DDP and optimizer construction."""
import torch
from direct_init import init_weights


def empty_model(M, config, device):
    with torch.device('meta'):
        model = M.Inkling2Mini(config)
    if list(model.buffers()) or len(list(model.named_parameters(remove_duplicate=False))) != len(list(model.parameters())):
        raise ValueError('expected bufferless model with untied parameters')
    return model.to_empty(device=device)


def build(M, config, device, seed):
    model = empty_model(M, config, device)
    init_weights(model, seed)
    return model
