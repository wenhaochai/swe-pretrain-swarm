"""Conditional interpolation of the LM and a causal, window-local copy expert."""
import torch
import torch.nn as nn


def call_positions(ids, tok):
    opens = ids.eq(tok.token_to_id('<tool_call>'))
    closes = ids.eq(tok.token_to_id('</tool_call>')) | ids.eq(tok.eos_id) | ids.eq(tok.token_to_id('<|eot_id|>'))
    t = torch.arange(1, ids.numel() + 1, device=ids.device)
    return ((opens * t).cummax(0).values > (closes * t).cummax(0).values).nonzero().flatten()


def signals(lg, idx, scores, target=None):
    """Extract compact per-row LM/local signals; never cache full logits or hidden states."""
    logp = lg.float().log_softmax(-1)
    top, token = logp.max(-1)
    return (top, scores, logp.gather(1, idx), idx == token[:, None], idx == idx[:, :1],
            None if target is None else idx == target[:, None],
            None if target is None else logp.gather(1, target[:, None]).squeeze(1))


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.8)
        self.log_precision = nn.Parameter(torch.tensor(3.6))

    def parts(self, sig):
        top, s, lp, match, agr, _, _ = sig
        valid = torch.isfinite(s[:, 0])
        peak = s[:, 0].masked_fill(~valid, 0.)
        gap = (peak[:, None] - s).clamp(0., 1.)
        # All-padding rows get zero local weight, without a softmax over -inf.
        p = (s.masked_fill(~torch.isfinite(s), -100.) * self.log_precision.clamp(1., 6.).exp()).softmax(-1)
        def mean(x): return (p * x).sum(-1)
        summary = torch.stack([(top/4.).clamp(-3., 0.), (peak-.6)*4., gap[:, min(1, s.shape[1]-1)]*12.,
                               gap[:, -1]*6., mean(lp.clamp(-20., 0.))/5., (lp[:, 0]/5.).clamp(-4., 0.),
                               mean(match), mean(agr), p[:, 0], p.square().sum(-1)], dim=1)
        lr = self.net(summary.float()).masked_fill(~valid[:, None], -torch.inf)
        w = torch.cat([torch.zeros_like(lr), lr], dim=1).softmax(1)
        return p, w

    def nll(self, sig):
        p, w = self.parts(sig)
        pk = (p * sig[-2]).sum(-1)
        return -(w[:, 0] * sig[-1].exp() + w[:, 1] * pk).clamp_min(1e-32).log()

    @torch.no_grad()
    def compose(self, lg, idx, scores):
        p, w = self.parts(signals(lg, idx, scores))
        pr = lg.float().softmax(-1) * w[:, :1]
        pr.scatter_add_(1, idx, p * w[:, 1:])
        return pr.clamp_min(1e-32).log()


def fit_gate(records, device, seed):
    if not records: raise ValueError('no held-train argument tokens for interpolation calibration')
    torch.manual_seed(seed + 5637)
    split = max(1, len(records)*4//5)
    def cat(rows): return [torch.cat(v, 0).to(device) for v in zip(*rows)]
    tr = cat(records[:split]); va = cat(records[split:] or records[:split]); g = Blend().to(device)
    opt = torch.optim.AdamW(g.parameters(), lr=.008, weight_decay=.006)
    best = None
    for step in range(321):
        if step % 40 == 0:
            with torch.no_grad():
                loss = g.nll(va).mean().item()
                if best is None or loss < best[0]: best = (loss, {k:v.detach().clone() for k,v in g.state_dict().items()})
        if step == 320: break
        ix = torch.randint(len(tr[0]), (min(2048, len(tr[0])),), device=device)
        loss = g.nll([v[ix] for v in tr]).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    g.load_state_dict(best[1]); g.eval()
    with torch.no_grad():
        _, w = g.parts(va)
        stats = {'base_nll': float(-va[-1].mean()), 'blend_nll': best[0], 'train_rows': len(tr[0]),
                 'check_rows': len(va[0]), 'avg_weights': w.mean(0).tolist(),
                 'precision': float(g.log_precision.clamp(1., 6.).exp())}
    return g, stats
