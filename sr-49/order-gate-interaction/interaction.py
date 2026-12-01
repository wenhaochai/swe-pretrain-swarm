"""Paired change in gate benefit for serial vs parallel FFN input."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'gate-horizon'))
from compare import load_script


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('plain','gated','serial_gated','serial_plain','output'): p.add_argument(k,type=Path)
    p.add_argument('--seed',type=int,choices=(0,1),help='score only this seed in a separate output file')
    a=p.parse_args(); here=Path(__file__).resolve().parent; repo=here.parents[1]
    sys.path[:0]=[str(a.gated/'1'),'/task']; torch.set_num_threads(1)
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    panel=load_script('fresh',repo/'checks/sr-49-qwen-head-gate/fresh_panel.py').panel(score)
    refs=[json.loads((here.parent/f).read_text()) for f in ('gate-width128/context-plain-results.json','serial-gated-block/results.json')]; out=[]
    for seed in ((0,1) if a.seed is None else (a.seed,)):
        nets=[]; codecs=[]; rows=[]; targets=0
        cases=((a.plain,'plain',0),(a.gated,'1',1),(a.serial_plain,'serial',1),(a.serial_gated,'serial',1))
        for i,(run,recipe,arm) in enumerate(cases):
            path=run/'checkpoints'/f'{seed}-{arm}'; mod=load_script(f'cell{i}',run/recipe/'model.py')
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
        data=np.asarray(rows); t=data.sum(0); c,b=[r[seed] for r in refs]
        assert targets==c['targets']==b['targets'] and t[0]==c['nbytes']==b['nbytes'] and len(rows)==24
        np.testing.assert_allclose(t[[1,2,4]]/t[0],[c['plain'],c['per_head'],b['serial']],rtol=0,atol=1e-7)
        draw=np.random.default_rng(49).integers(len(data),size=(5000,len(data))); den=data[:,0][draw].sum(1)
        rec=dict(seed=seed,repos=len(rows),targets=targets,argument_bytes=int(t[0]))
        rec['cell_bpb']=dict(zip(('parallel_plain','parallel_gated','serial_plain','serial_gated'),(t[1:]/t[0]).tolist()))
        parallel=data[:,2]-data[:,1]; serial=data[:,4]-data[:,3]
        for name,bits in [('parallel_gate_effect',parallel),('serial_gate_effect',serial),('plain_order_penalty',data[:,3]-data[:,1]),('interaction',serial-parallel)]:
            rec[name]=dict(delta=float(bits.sum()/t[0]),positive_repos=int((bits>0).sum()),interval=np.quantile(bits[draw].sum(1)/den,[.025,.975]).tolist())
        assert abs(rec['interaction']['delta']-(b['delta']-rec['plain_order_penalty']['delta']))<1e-7
        out.append(rec); print(rec,flush=True)
    with a.output.open('x') as f: json.dump(out,f,indent=2); f.write('\n')


if __name__=='__main__': main()
