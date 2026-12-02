"""Matched full/streamed weighted CE fits. Measures drift, not official dev quality."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).parent))
from check_train_args import measure, t, windows
from pooled_ce import PooledCE, StreamedPooledCE, update_inverse


def panel():
    fit,probe=[],[]; seen=set()
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line); repo=row.get('repo_key') or row.get('repo')
            if not repo or repo in seen: continue
            dest=probe if hashlib.sha256(repo.encode()).digest()[0]%4==0 else fit
            if len(dest)==16: continue
            item=next(windows(row['text'],128),None)
            if item is not None:
                dest.append(item); seen.add(repo)
            if len(seen)==32: return fit,probe
    raise RuntimeError('insufficient distinct repositories')


def run(fit,probe,seed,method,chunk):
    c=dict(t.M.CONFIG,loop_num_passes=1,checkpoint_loop=True,vocab=256,hidden=32,inter=48,
           layers=7,loop_start=3,loop_end=6,heads=2,kv_heads=1,head_dim=16,d_rel=4,
           rel_extent=64,sliding_window_size=64,seq_len=128)
    model=t.M.Inkling2Mini(c); model.init_weights(seed); t.freeze_unused(model); opt=t.MuonH(model)
    order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
    for k,i in enumerate(order):
        ids,start=fit[i]; cu=torch.tensor([0,len(ids)],dtype=torch.int32)
        h=model.hidden(ids,cu)[:-1].bfloat16(); w=torch.ones(len(h)); w[start-1:]=1.5
        loss=method.apply(h,model.lm_head.weight,ids[1:],w,update_inverse(w.sum()),chunk,t._ce_chunk)
        loss.backward(); factor=min(1.,(len(order)-k)/(len(order)//2))
        opt.step(.01*factor,.004*factor); model.zero_grad(set_to_none=True)
    trunk=torch.cat([p.detach().flatten() for p in model.parameters() if p is not model.lm_head.weight]); head=model.lm_head.weight.detach()
    return measure(model,probe),trunk,head


def main():
    torch.set_num_threads(1); fit,probe=panel()
    print('fit/probe repos: 16/16; probe argument bytes:',sum(len(x)-s for x,s in probe),flush=True)
    for seed in (5612,5613,5614):
        ref=run(fit,probe,seed,PooledCE,16); streamed=run(fit,probe,seed,StreamedPooledCE,16)
        # Remove chunking in both arms: the optimizer trajectories should then coincide.
        ctrl=run(fit,probe,seed,PooledCE,128); single=run(fit,probe,seed,StreamedPooledCE,128)
        torch.testing.assert_close(ctrl,single,atol=0,rtol=0)
        print(json.dumps(dict(seed=seed,full_bpb=ref[0],stream_bpb=streamed[0],
              trunk_rel_l2=((streamed[1]-ref[1]).norm()/ref[1].norm()).item(),
              head_rel_l2=((streamed[2]-ref[2]).norm()/ref[2].norm()).item(),single_chunk_exact=True)),flush=True)


if __name__=='__main__': main()
