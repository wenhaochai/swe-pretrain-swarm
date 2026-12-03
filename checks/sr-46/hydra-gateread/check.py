"""Check normalized log probabilities against literal per-prefix substring searches."""
import argparse
import math
from pathlib import Path
import runpy
import torch


def oracle(row, x, eos):
    out = []; prefix = []; v = x.shape[-1]
    for tok, logits in zip(row, x.double(), strict=True):
        if tok == eos: prefix.clear()
        else: prefix.append(tok)
        a = 1.; b = torch.zeros(v, dtype=torch.float64)
        for k in (1,2,4,8):
            if len(prefix) < k: break
            followers = [prefix[j+k] for j in range(len(prefix)-k) if prefix[j:j+k] == prefix[-k:]]
            h = torch.bincount(torch.tensor(followers,dtype=torch.long), minlength=v)
            a *= 4/(len(followers)+4); b = (4*b+h)/(len(followers)+4)
        if a < .2: b *= .8/(1-a); a = .2
        lp = logits.log_softmax(-1); top = logits.argmax(); tail = torch.arange(v) != top
        # Log-space direct convex mixture. Compute 1-pmax by summing non-top probabilities.
        lg = lp[tail].logsumexp(0); la = torch.logaddexp(lp+math.log(a), b.log())
        out.append(torch.logaddexp(lp[top]+lp, lg+la))
    return torch.stack(out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(); cli.add_argument('ranked', type=Path); args = cli.parse_args()
    src = runpy.run_path(str(Path(__file__).with_name('gated.py'))); ranked = src['load_tiles'](args.ranked)
    torch.manual_seed(9231); torch.set_num_threads(1)
    rows = [[1,2,1,3,1,2,1,2]*11+[0,2,2,2,2,0,1,2], [3]*35+[0]*3+[4,7,1,8,2,1,1,2]*7+[2,2]]
    ids = torch.tensor(rows); v = 10
    def calc(x, tokens, chunk=7, tile=13, batch=3):
        return src['mix_'](x.clone(),tokens,0,ranked,chunk,tile,batch)
    worst = 0.
    for mode in ('normal','tied','near-point','point'):
        x = torch.randn(2,96,v)
        if mode == 'tied': x.zero_()
        if mode == 'near-point': x[:,:,3] = 120.
        if mode == 'point': x.fill_(-torch.inf); x[:,:,3] = 0.
        y = calc(x,ids); ly = y.double().log_softmax(-1)
        ref = torch.stack([oracle(row, logits, 0) for row,logits in zip(rows,x,strict=True)])
        torch.testing.assert_close(ly, ref, atol=2e-5, rtol=0)
        finite = ly.isfinite(); worst = max(worst, float((ly[finite]-ref[finite]).abs().max()))
        if mode == 'point': assert torch.equal(y,x)
        for cut in (3,39,90):
            torch.testing.assert_close(calc(x[:,:cut],ids[:,:cut]), y[:,:cut], rtol=0, atol=2e-5)
        torch.testing.assert_close(calc(x.flip(0),ids.flip(0),31,111,19),y.flip(0),rtol=0,atol=2e-5)
    print(f'Passed 768 full-distribution queries, ties, 120-logit gaps, exact point masses, prefix/row and chunk/pack invariance; max finite log-probability error {worst:.8g}.')
