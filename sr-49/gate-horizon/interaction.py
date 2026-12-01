"""Repository-paired interval for the change in gate benefit between two training horizons."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import load_script


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('early','late','output'): p.add_argument(k,type=Path)
    p.add_argument('--seed',type=int,choices=(0,1),help='score only this seed in a separate output file')
    a=p.parse_args(); here=Path(__file__).resolve().parent; repo=here.parents[1]
    sys.path[:0]=[str(a.early/'1'),'/task']; torch.set_num_threads(1)
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    panel=load_script('confirm',repo/'sr-49/static-head-scale/confirm.py').select(score)
    ref=json.loads((here/'results.json').read_text()); out=[]
    for seed in ((0,1) if a.seed is None else (a.seed,)):
        nets=[]; codecs=[]; rows=[]; targets=0
        for run in (a.early,a.late):
            for arm in (0,1):
                path=run/'checkpoints'/f'{seed}-{arm}'; mod=load_script(f'arm{arm}',a.early/str(arm)/'model.py')
                nets.append(mod.load(path,'cpu')); codecs.append((path/'tokenizer.json').read_bytes())
        assert len(set(codecs))==1
        m=nets[0]
        for text,spans,nb in panel:
            ids=m.tokenize(text); assert m.detokenize(ids)==text
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); bits=np.zeros(4); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=pos[(pos>=max(start,lo+1-int(pre)))&(pos<hi)]
                if not len(at): continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1); seen+=len(at)
                for i,net in enumerate(nets): bits[i]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
            assert seen==len(pos); targets+=seen; rows.append([nb,*bits])
        data=np.asarray(rows); t=data.sum(0); r=ref[seed]; assert targets==r['targets'] and t[0]==r['nbytes']
        np.testing.assert_allclose(t[1:]/t[0],[r['control']-r['change_control'],r['gated']-r['change_gated'],r['control'],r['gated']],rtol=0,atol=1e-7)
        contrast=data[:,4]-data[:,3]-data[:,2]+data[:,1]; est=contrast.sum()/t[0]; assert abs(est-r['delta_change'])<1e-7
        draw=np.random.default_rng(49).integers(len(data),size=(5000,len(data))); sims=contrast[draw].sum(1)/data[:,0][draw].sum(1)
        out.append(dict(seed=seed,repos=len(data),argument_bytes=int(t[0]),targets=targets,interaction=est,positive_repos=int((contrast>0).sum()),interval=np.quantile(sims,[.025,.975]).tolist())); print(out[-1],flush=True)
    with a.output.open('x') as f: json.dump(out,f,indent=2); f.write('\n')


if __name__=='__main__': main()
