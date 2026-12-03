"""Token-conditional diagonal correction to Inkling's final depth query, zero at init."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, G, R


def depth_read(blocks, partial, query, eps, diag):
    last = R.M.unweighted_rms_norm_f32(partial, eps)
    q = (query.float() + last*diag.float()) * query.numel()**-.5
    states = [*blocks, last]
    scores = torch.stack([(s.float()*q).sum(-1) for s in states], -1)
    p = scores.softmax(-1)
    out = p[:, :1]*states[0].float()
    for i, s in enumerate(states[1:],1):
        out = out + p[:,i:i+1]*s.float()
    return out


def run(arm, seed, spec, lens, train, panel):
    orig_init = R.M.Inkling2Mini.init_weights
    orig_read = R.M._BLOCK_AR
    active = {}
    def init(m,*args):
        orig_init(m,*args)
        m.final_query_diag = nn.Parameter(torch.zeros_like(m.final_input_query))
        active['model'] = m
    def read(blocks, partial, query, eps):
        m = active['model']
        if query is not m.final_input_query:
            return orig_read(blocks,partial,query,eps)
        return depth_read(blocks,partial,query,eps,m.final_query_diag)
    if arm == 'static':
        return R.run_arm_seed(arm,BASE,seed,spec,lens,train,panel,100)
    with patch.object(R.M.Inkling2Mini,'init_weights',init),patch.object(R.M,'_BLOCK_AR',read):
        row=R.run_arm_seed(arm,BASE,seed,spec,lens,train,panel,100)
    diag=active['model'].final_query_diag.detach()
    row['diag_rms']=diag.square().mean().sqrt().item(); assert row['diag_rms']>0
    return row


def verify():
    torch.manual_seed(0); D=32
    partial=torch.randn(16,D,requires_grad=True);blocks=[torch.randn_like(partial) for _ in range(4)]
    q=torch.randn(D,requires_grad=True);diagonal=torch.zeros_like(q,requires_grad=True)
    y=depth_read(blocks,partial,q,1e-6,diagonal);ref=R.M._BLOCK_AR(blocks,partial,q,1e-6)
    assert torch.equal(y,ref)
    dy=torch.randn_like(y);a=torch.autograd.grad((dy*y).sum(),(partial,q,diagonal));b=torch.autograd.grad((dy*ref).sum(),(partial,q));
    for x,v in zip(a,b):torch.testing.assert_close(x,v)
    assert a[2].abs().sum()>0


def main():
    verify();out=Path(sys.argv[1]);out.mkdir();spec,lens,train,panels,scales,audit=G.prepare(skip_panels=6)
    R.save(out/'panel.json',audit);scores={a:[] for a in ('static','diag')}
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        for seed in range(40,44):
            i=(seed-40)//2
            jobs={a:pool.submit(run,a,seed,spec,lens,train,panels[i]) for a in scores}
            for a,j in jobs.items():
                r=j.result();r['span_bpb']=r['swa_arg']*scales[i];scores[a].append(r['span_bpb']);R.save(out/f'{a}-{seed}.json',r)
            print(seed,scores['diag'][-1]-scores['static'][-1],flush=True)
    R.save(out/'results.json',dict(scores=scores,delta=[v-u for v,u in zip(scores['diag'],scores['static'])]))

if __name__=='__main__':main()
