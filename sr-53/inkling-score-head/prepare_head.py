"""Prepare the untied Inkling head of a dedicated static inference instance only."""
import torch


@torch.no_grad()
def prepare_score_head(scorer):
    model = scorer.model
    if model.training or model.embed.weight is model.lm_head.weight:
        raise ValueError('expected an eval-only Inkling with untied head')
    model.lm_head.to(dtype=torch.bfloat16)
    model.lm_head.requires_grad_(False)
    return scorer
