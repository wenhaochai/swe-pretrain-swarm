"""Narrow sliding attention after common initialization; keep full layers unchanged."""
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, G, R


@torch.no_grad()
def narrow(model):
    def linear(module, rows=None, cols=None, gain=1.):
        weight = module.weight.detach()
        if rows is not None:
            weight = weight[rows]
        if cols is not None:
            weight = weight[:,cols]
        module.weight = nn.Parameter((weight*gain).contiguous())
        module.out_features, module.in_features = module.weight.shape
    def channels(heads, width):
        return (heads[:,None]*width+torch.arange(width,device=heads.device)).flatten()
    for b in model.layers:
        if not b.is_sliding:
            continue
        assert b.KV % 2 == 0 and b.H % b.KV == 0
        groups = torch.arange(0,b.KV,2,device=b.q_scale.device)
        heads = channels(groups,b.H//b.KV)
        q,kv,r = channels(heads,b.hd), channels(groups,b.hd), channels(heads,b.d_rel)
        for m in [b.q_proj,b.o_gate_proj]:
            linear(m,rows=q)
        linear(b.o_proj,cols=q,gain=math.sqrt(2.))
        for m in [b.v_proj,b.k_proj]:
            linear(m,rows=kv)
        linear(b.sink_proj,rows=heads)
        linear(b.rel_linear,rows=r)
        b.q_scale=nn.Parameter(b.q_scale[q].detach())
        b.rel_scale=nn.Parameter(b.rel_scale[r].detach())
        b.k_sconv=nn.Parameter(b.k_sconv[...,kv].detach().contiguous())
        b.v_sconv=nn.Parameter(b.v_sconv[...,kv].detach().contiguous())
        b.H//=2; b.KV//=2


def one(arm,seed,spec,lens,train,panel):
    initialize=R.M.Inkling2Mini.init_weights
    def init(model,*args):
        initialize(model,*args)
        if arm.startswith('slim'):
            narrow(model)
    with patch.object(R.M.Inkling2Mini,'init_weights',init):
        return R.run_arm_seed(arm,BASE,seed,spec,lens,train,panel,120 if arm=='slim120' else 100)


def main():
    out=Path(sys.argv[1]);out.mkdir()
    spec,lens,train,panels,scales,audit=G.prepare(skip_panels=5)
    R.save(out/'panel.json',audit);scores={a:[] for a in ('base100','slim100','slim120')}
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        for i in range(2):
            seeds=(36+2*i,37+2*i)
            for a in scores:
                jobs=[pool.submit(one,a,s,spec,lens,train,panels[i]) for s in seeds]
                for s,j in zip(seeds,jobs):
                    row=j.result();row['span_bpb']=row['swa_arg']*scales[i];scores[a].append(row['span_bpb'])
                    R.save(out/f'{a}-{s}.json',row);print(a,s,row['span_bpb'],flush=True)
    R.save(out/'results.json',dict(scores=scores,delta={k:[b-a for a,b in zip(scores['base100'],v)] for k,v in scores.items() if k!='base100'}))


if __name__=='__main__': main()
