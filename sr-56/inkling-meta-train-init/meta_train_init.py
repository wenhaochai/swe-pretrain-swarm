"""Construct a reviewed native Inkling model from scratch, before creating its optimizer."""
import torch
from direct_init import init_weights


def build(model_cls, config, device, seed):
    with torch.device('meta'):
        model = model_cls(config)
    model.to_empty(device=device)
    init_weights(model, seed)
    return model
