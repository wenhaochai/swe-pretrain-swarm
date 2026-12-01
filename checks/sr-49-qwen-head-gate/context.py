"""Fixed-checkpoint, exact-target test of whether the gate advantage transfers to longer windows."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from fresh_panel import panel


def evaluate(nets, cap, ids, pos, bpb):
    sums = np.zeros(2); seen = []
    bos = nets[0].bos_id
    for lo,hi,start,pre in bpb.plan(len(ids),cap-1,bos,ids[0]):
        at = pos[(pos>=max(start,lo+1-int(pre))) & (pos<hi)]
        if not len(at): continue
        x = torch.tensor(([bos] if pre else [])+ids[lo:hi])[None]
        j = torch.tensor(at-lo+int(pre)-1)
        for k,net in enumerate(nets):
            sums[k] += bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
        seen.extend(at)
    np.testing.assert_array_equal(seen,pos)
    return sums


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('control','gated','checkpoints','output'): p.add_argument(k,type=Path)
    a=p.parse_args(); torch.set_num_threads(1)
    repo=here.parents[1]; sys.path[:0]=[str(repo/'sr-52/qwen15-parallel'),str(a.gated),'/task']
    from score_caps import extended
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    ref=json.loads((here/'depth-results.json').read_text()); texts=panel(score); reports=[]
    for seed in (0,1):
        paths=[a.checkpoints/f'{seed}-{i}' for i in (0,1)]
        assert (paths[0]/'tokenizer.json').read_bytes()==(paths[1]/'tokenizer.json').read_bytes()
        nets=[extended(code,path,512) for code,path in zip((a.control,a.gated),paths)]
        m=nets[0]; rows=[]; count=0
        for text,spans,nbytes in texts:
            ids=m.tokenize(text); assert m.detokenize(ids)==text
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); assert len(pos)
            rows.append([nbytes,*evaluate(nets,128,ids,pos,bpb),*evaluate(nets,512,ids,pos,bpb)]); count+=len(pos)
        rows=np.array(rows); totals=rows.sum(0); s=totals[1:]/totals[0]
        assert count==ref[seed]['targets'] and totals[0]==ref[seed]['nbytes']
        np.testing.assert_allclose(s[:2],[ref[seed]['control'],ref[seed]['gated']],rtol=0,atol=1e-8)
        b=rows[np.random.default_rng(49).integers(len(rows),size=(5000,len(rows)))].sum(1); boot=b[:,1:]/b[:,:1]
        contrasts=np.array([[0,0,-1,1],[1,-1,-1,1],[-1,0,1,0],[0,-1,0,1]])
        report=dict(seed=seed,repos=len(rows),targets=count,nbytes=int(totals[0]),
                    scores=dict(zip(('control128','gated128','control512','gated512'),s.tolist())),
                    wins512=int((rows[:,4]<rows[:,3]).sum()),contrasts={})
        for name,coef in zip(('gate_delta512','gate_delta512_minus128','context_effect_control','context_effect_gated'),contrasts):
            report['contrasts'][name]=dict(value=float(coef@s),interval=np.quantile(boot@coef,[.025,.975]).tolist())
        reports.append(report); print(json.dumps(report),flush=True)
    with a.output.open('x') as f: json.dump(reports,f,indent=2);f.write('\n')


if __name__=='__main__':main()
