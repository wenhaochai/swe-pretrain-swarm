"""Freeze the learned linear gate and clamp gains to the sigmoid range at inference only."""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch


def module(name,file):
    spec=importlib.util.spec_from_file_location(name,file); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('linear_run',type=Path); p.add_argument('scratch',type=Path); a=p.parse_args()
    here=Path(__file__).resolve().parent; root=a.scratch.resolve(); root.mkdir(); run=a.linear_run.resolve(); code=run/'linear'; sys.path.insert(0,str(code)); torch.set_num_threads(1)
    src=(code/'model.py').read_text(); old='gain = 1 + 0.5 * F.linear(normalized,self.head_gate).float()'; assert src.count(old)==1
    clip=root/'clipped.py'; clip.write_text(src.replace(old,old+'\n        gain = gain.clamp(0,2)'))
    raw=module('linear_gate',code/'model.py'); bounded=module('clipped_gate',clip); paired=module('panel',here.parents[1]/'checks/sr-49-qwen-head-gate/fresh_panel.py')
    sys.path.insert(0,'/task'); from nanotb import score,bpb
    from nanotb.appl import decode_offsets
    import numpy as np
    panel=paired.panel(score); refs=json.loads((here/'results.json').read_text()); out=[]
    for seed in (0,1):
        ck=run/'checkpoints'/f'{seed}-1'; m=raw.load(ck,'cpu'); c=bounded.load(ck,'cpu'); counts=np.zeros((len(m.net.blocks),3),dtype=np.int64); rows=[]; targets=0
        def record(i):
            def hook(b,args):
                gain=1+.5*torch.nn.functional.linear(raw.norm(args[0],b.n1),b.head_gate).float(); counts[i]+=[gain.numel(),int((gain<0).sum()),int((gain>2).sum())]
            return hook
        handles=[b.register_forward_pre_hook(record(i)) for i,b in enumerate(m.net.blocks)]
        for text,spans,nb in panel:
            ids=m.tokenize(text); assert m.detokenize(ids)==text
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); sums=np.zeros(2); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=pos[(pos>=max(start,lo+1-int(pre)))&(pos<hi)]
                if not len(at): continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1)
                for k,net in enumerate((m,c)): sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen+=len(at)
            assert seen==len(pos); targets+=seen; rows.append([nb,*sums])
        for h in handles: h.remove()
        b=np.asarray(rows); total=b.sum(0); ref=refs[seed]; assert targets==ref['targets'] and total[0]==ref['nbytes'] and abs(total[1]/total[0]-ref['linear'])<1e-7
        boot=b[np.random.default_rng(49).integers(len(b),size=(5000,len(b)))].sum(1); delta=(total[2]-total[1])/total[0]
        out.append(dict(seed=seed,repos=len(b),targets=targets,argument_bytes=int(total[0]),linear=total[1]/total[0],clipped=total[2]/total[0],clipped_minus_linear=delta,interval=np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975]).tolist(),clipped_wins=int((b[:,2]<b[:,1]).sum()),layer_counts_total_negative_above_two=counts.tolist())); print(out[-1],flush=True)
    with (root/'results.json').open('x') as f: json.dump(out,f,indent=2); f.write('\n')


if __name__=='__main__': main()
