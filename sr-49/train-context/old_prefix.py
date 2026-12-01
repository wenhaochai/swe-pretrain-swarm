"""Frozen TRAIN-only old-prefix intervention. Units are bits per eligible argument token, not BPB."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path); p.add_argument('out',type=Path); a=p.parse_args()
    sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'checks/sr-49-qwen-head-gate'),str(a.run/'1'),'/task']
    from fresh_panel import panel
    from model import load  # identical score graph in both arms; only training forward differed
    from nanotb import score,bpb
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1); texts=panel(score); reports=[]
    for seed in (0,1):
        paths=[a.run/'checkpoints'/f'{seed}-{arm}' for arm in (0,1)]
        assert (paths[0]/'tokenizer.json').read_bytes()==(paths[1]/'tokenizer.json').read_bytes()
        nets=[load(path,'cpu') for path in paths]; m=nets[0]; rng=np.random.default_rng(49065)
        sessions=[m.tokenize(t) for t,_,_ in texts]; rows=[]; nt=nw=eligible=0; replaced=[]
        for i,(text,spans,_) in enumerate(texts):
            ids=sessions[i]; assert m.detokenize(ids)==text
            donor=sessions[(i+1)%len(sessions)]; left=len(donor)//2; other=torch.tensor(donor[left:left+64]); assert other.shape==(64,)
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); windows=[]
            for lo,hi,start,pre in bpb.plan(len(ids),255,m.bos_id,ids[0]):
                if hi-lo+int(pre)!=256: continue
                at=pos[(pos>=max(start,lo+193-int(pre))) & (pos<hi)]
                if len(at):windows.append((lo,hi,pre,at))
            assert windows; chosen=rng.choice(len(windows),min(12,len(windows)),replace=False)
            # Denominator is known exactly. Weight only sampled bit totals by inverse window inclusion probability.
            den=sum(len(w[3]) for w in windows); sums=np.zeros(4); eligible+=len(windows)
            for k in chosen:
                lo,hi,pre,at=windows[k]; x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi]); assert x[0]==m.bos_id
                z=x.clone(); z[1:65]=other; replaced.append(int((z!=x).sum())); j=torch.tensor(at-lo+int(pre)-1)
                assert int(j.min())>=192 and torch.equal(z[65:],x[65:]); y=x[j+1]
                for arm,net in enumerate(nets):
                    for intervention,v in enumerate((x,z)):
                        sums[2*arm+intervention]+=bpb._bits_of(net.logits(v[None])[0,j],y).sum()
                nt+=len(at); nw+=1
            rows.append([den,*(sums*len(windows)/len(chosen))])
        rows=np.array(rows); total=rows.sum(0); means=total[1:]/total[0]
        b=rows[np.random.default_rng(49).integers(len(rows),size=(5000,len(rows)))].sum(1); boot=b[:,1:]/b[:,:1]
        report=dict(seed=seed,repos=len(rows),eligible_targets=int(total[0]),sampled_targets=nt,eligible_windows=eligible,sampled_windows=nw,mean_replaced_positions=float(np.mean(replaced)),units='bits per eligible argument token',contrasts={})
        for name,c in [('authentic_train256_minus128',[-1,0,1,0]),('corrupt_minus_authentic128',[-1,1,0,0]),('corrupt_minus_authentic256',[0,0,-1,1]),('interaction',[1,-1,-1,1])]:
            report['contrasts'][name]=dict(estimate=float(means@c),interval=np.quantile(boot@c,[.025,.975]).tolist())
        reports.append(report); print(json.dumps(report),flush=True)
    with a.out.open('x') as f: json.dump(reports,f,indent=2);f.write('\n')


if __name__=='__main__': main()
