"""Late-trajectory averages. Snapshots stay on the host, out of the training graph."""
import torch
from curve import probe


class TailMean:
    def __init__(self):
        self.count = 0
        self.mean = {}

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        for name, p in model.named_parameters():
            value = p.detach().to(device='cpu', dtype=torch.float32, copy=True)
            if self.count == 1:
                self.mean[name] = value
            else:
                self.mean[name].lerp_(value, 1.0 / self.count)

    @torch.no_grad()
    def choose(self, model, tok, fit, validation, device, world):
        final = {k:p.detach().to('cpu',copy=True) for k,p in model.named_parameters()}
        arms = ('endpoint','head','stack','both','swiglu')

        def install(arm):
            for k, p in model.named_parameters():
                use_mean = (arm == 'both' or (arm == 'stack' and k != 'lm_head.weight')
                            or (arm == 'head' and k == 'lm_head.weight')
                            or (arm == 'swiglu' and any(k.endswith('.'+n+'.weight') for n in ('w_gate','w_up','w_down'))))
                p.copy_(self.mean[k] if use_mean else final[k])
            model.mark_weights_dirty()

        fit_scores = []
        val_scores = []
        for arm in arms:
            install(arm)
            fit_scores.append(probe(model,tok,fit,device,world))
            val_scores.append(probe(model,tok,validation,device,world))
        # Validation is report-only. Identical/empty comparisons favor the endpoint.
        best = min(range(4),key=lambda i:fit_scores[i][0])
        install(arms[best])
        return dict(arms=arms, fit=fit_scores,
                    validation=val_scores, chosen=best, snapshots=self.count)
