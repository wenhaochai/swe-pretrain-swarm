"""Opt in to inference tensors only on an eval-only, non-adapting Inkling scorer."""
import torch


def static_logits(scorer):
    if scorer.model.training:
        raise ValueError('expected a dedicated eval scorer')
    scorer.logits = torch.inference_mode()(scorer.logits)
    return scorer
