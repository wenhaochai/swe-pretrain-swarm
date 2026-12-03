"""Untimed inference parity for both normalized MLP arms in the stock scoring wrapper."""
import torch
import torch.distributed as dist
from route_probe import verify_route
from score_fixture import make_ids


def check_logits(M, model, tok, arms, device):
    training = model.training
    try:
        with torch.inference_mode():
            window = model.c['sliding_window_size']
            ids = make_ids(model.lm_head.weight.shape[0], model.c['eos_id'], window, device)
            wrapper = M._M(model, tok, device, ids.shape[1]).eval()
            def forward(arm):
                with verify_route(M, arm, len(model.layers)):
                    return wrapper.logits(ids)
            ref = forward(M._MLP_POST_NORMED)
            def error(candidate, target):
                delta = (candidate-target).norm() / target.norm().clamp_min(1e-12)
                return torch.where(torch.isfinite(delta), delta, torch.inf)
            values = []
            for arm in arms:
                logits = forward(arm)
                assert logits.shape == ref.shape
                values.extend((error(logits, ref), error(logits[:, -65:], ref[:, -65:])))
                del logits
            errors = torch.stack(values)
            if dist.is_initialized():
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
            result = errors.tolist()
            if max(result) > .003:
                raise ValueError(f'full/tail logits relative-L2 gate failed: {result}')
            return result
    finally:
        model.train(training)
