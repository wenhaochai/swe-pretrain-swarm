"""Replace a trained token-conditioned gate by its TRAIN-crop mean, without refitting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF, build_pair, evaluate, fit, load, pilot


def main():
    torch.set_num_threads(2)
    model = load('shared', HERE.parent/'shared-head-gate/model.py')
    windows = load('data_recipe', HALF/'data.py').Windows
    audit = {}
    tok, crops, conf = pilot.dataset(1024, seed=877, crop_seed=881, exclude_seed=(409,571,733), audit=audit)
    tok, conf, sizes, batches, net, _ = build_pair(877, model, model, windows, 8, tok, crops, conf)
    prior = json.loads((HERE.parent/'shared-gate-replication/results.json').read_text())
    assert audit == prior[-1]['fixture'] and int(sizes.sum()) == prior[-1]['bytes']
    scores = fit(net, batches, tok, conf)
    assert all(scores[r['step']].sum()/sizes.sum() == r['shared'] for r in prior)
    intact = scores[128]
    gates = [[] for _ in net.blocks]

    def capture(i):
        def hook(block, args):
            normalized = model.norm(args[0], block.n1)
            gates[i].append((2 * torch.sigmoid(model.F.linear(normalized, block.head_gate).float())).flatten())
        return hook

    hooks = [b.register_forward_pre_hook(capture(i)) for i,b in enumerate(net.blocks)]
    with torch.no_grad():
        for x,_ in batches:
            net.hidden(x[:,:1024])
    for h in hooks: h.remove()
    gates = [torch.cat(g).double() for g in gates]
    assert all(g.numel() == 128*1024 for g in gates)
    means = [g.mean().item() for g in gates]
    # A zero gate row gives an exact unit scale. Multiply the input of o by the
    # frozen scalar: same place in the block as the shared gate, before mixing heads.
    original = [b.head_gate.detach().clone() for b in net.blocks]
    with torch.no_grad():
        for b in net.blocks: b.head_gate.zero_()
    unit = evaluate(net,tok,conf)
    def scale(value):
        return lambda module,args: (args[0]*value,)
    hooks = [b.o.register_forward_pre_hook(scale(m)) for b,m in zip(net.blocks,means)]
    mean = evaluate(net,tok,conf)
    for h in hooks: h.remove()
    with torch.no_grad():
        for b, w in zip(net.blocks, original): b.head_gate.copy_(w)
    assert np.array_equal(evaluate(net,tok,conf), intact)
    ix = np.random.default_rng(317).integers(len(conf),size=(10000,len(conf)))
    def paired(d):
        return dict(delta=d.sum()/sizes.sum(), worse=int((d>0).sum()), interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1), [.025,.975]).tolist())
    report = dict(seed=877,bytes=int(sizes.sum()),scores={k:v.sum()/sizes.sum() for k,v in [('intact',intact),('mean',mean),('unit',unit)]},mean_minus_intact=paired(mean-intact),unit_minus_intact=paired(unit-intact),mean_minus_unit=paired(mean-unit),fit_means=means,fit_sd=[g.std(unbiased=False).item() for g in gates])
    with (HERE/'results.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(report,flush=True)


if __name__=='__main__': main()
