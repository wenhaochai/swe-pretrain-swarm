"""Cross two TRAIN crop pools after 64 identical-in-pair prefix updates."""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'checks/sr-45-qwen15-half-rotary'))
from transfer import HALF, evaluate, load, pilot


def main():
    torch.set_num_threads(2)
    seed = 1103
    audit = {}
    tok,crops,held = pilot.dataset(1024, seed=seed, crop_seed=1109, exclude_seed=(409,571,733,877,991), audit=audit)
    sizes = np.array([s for _,_,s in held]); assert sizes.sum()==105615 and len(held)==16
    assert len(set(c.numpy().tobytes() for c in crops))==len(crops)==128
    Model = load('quarter', HERE.parent/'quarter-attention-init/model.py').Net
    Windows = load('sampler', HALF/'data.py').Windows
    def make():
        torch.manual_seed(seed)
        m = Model(dict(dim=64,layers=8,heads=4,inter=192,vocab=tok.vocab_size,context=1024))
        return m,torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.05)
    def update(m,opt,step,idx):
        x,p=Windows([crops[idx].numpy()],tok,seed+13*(step-1)).batch(1,1024)
        opt.param_groups[0]['lr']=.001*min(step/16,1)*max(.1,min(1.,(1-(step-1)/128)/.25))
        opt.zero_grad(set_to_none=True); m(torch.from_numpy(x),torch.from_numpy(p)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True); opt.step()
    prefix={}; arms={}; scores={}; walls={}; timing={}; totals={}
    for j,name in enumerate(('X','Y')):
        m,opt=make()
        for step in range(1,65):update(m,opt,step,j*64+step-1)
        prefix[name]=evaluate(m,tok,held)
        for dest in 'XY':
            key=name+dest; n,o=make();n.load_state_dict(m.state_dict());o.load_state_dict(copy.deepcopy(opt.state_dict()))
            arms[key]=(n,o,{});totals[key]=0.
    for step in range(65,129):
        order=['XX','XY','YX','YY']; k=step%4
        for key in order[k:]+order[:k]:
            t=time.perf_counter();m,opt,avg=arms[key];update(m,opt,step,(key[1]=='Y')*64+step-65)
            if step in (103,111,118,126,128):
                count=(103,111,118,126,128).index(step)+1
                for p,v in m.state_dict().items():
                    if count==1:avg[p]=v.clone()
                    else:avg[p].add_((v-avg[p])/count)
                if step==128:m.load_state_dict(avg)
            totals[key]+=time.perf_counter()-t
            if totals[key]>=1.0 and key not in walls:
                walls[key]=evaluate(m,tok,held);timing[key]=[step,totals[key]]
        if step%32==0:print('completed step',step,flush=True)
    for key,(m,_,_) in arms.items():scores[key]=evaluate(m,tok,held)
    ref=json.loads((HERE.parent/'quarter-init-replication/results.json').read_text())
    assert prefix['X'].sum()/sizes.sum()==ref['scores']['64']['quarter']
    assert scores['XY'].sum()/sizes.sum()==ref['scores']['128']['quarter']
    ix=np.random.default_rng(317).integers(16,size=(10000,16))
    def compare(s):
        a=(s['XX']+s['YY'])/2;b=(s['XY']+s['YX'])/2;d=b-a
        return dict(fixed=a.sum()/sizes.sum(),refresh=b.sum()/sizes.sum(),delta=d.sum()/sizes.sum(),better=int((d<0).sum()),interval=np.quantile(d[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist(),arms={k:v.sum()/sizes.sum() for k,v in s.items()})
    result=dict(fixture=audit,bytes=int(sizes.sum()),step64={k:v.sum()/sizes.sum() for k,v in prefix.items()},postfork_wall=timing,postfork_seconds=totals,wall=compare(walls),step128=compare(scores))
    print(result,flush=True)
    with (HERE/'results.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')

if __name__=='__main__':main()
