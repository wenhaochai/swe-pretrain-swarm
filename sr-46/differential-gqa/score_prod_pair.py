"""Paired held-TRAIN score from sampled argument positions (not dev)."""
import sys,json,gzip
from pathlib import Path
import numpy as np
import torch
sys.path.append('/task')
from nanotb import score,bpb


def main(base,arm,panel,root):
    torch.set_num_threads(1); root=Path(root); want=set(map(int,np.load(Path(panel)/'eval_ids.npy'))); rows=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if i in want: rows.append(json.loads(line)['text'])
            if len(rows)==len(want): break
    out=[]
    for seed in (0,1):
        ck=[root/f'{seed}-{s}' for s in ('base','arm')]; assert all(p.exists() for p in ck)
        assert (ck[0]/'custom_tok.json').read_bytes()==(ck[1]/'custom_tok.json').read_bytes()
        ms=[score.load_model(code,str(p),torch.device('cpu')) for code,p in zip((base,arm),ck)]
        m=ms[0]; rng=np.random.default_rng(527); per=[]
        for r in rows:
            ids=m.tokenize(r); spans=score.tool_args_spans(r,score.tool_call_spans(r,score.assistant_spans(r))); bs=score.span_bytes(r,spans); pos=np.flatnonzero(score.model_output_mask(r,np.asarray(m.token_offsets(r)),spans)); sample=np.sort(rng.choice(pos,min(96,len(pos)),replace=False)); sums=np.zeros(2);seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context,None,ids[0]):
                at=sample[(sample>=max(start,lo+1))&(sample<hi)];
                if not len(at):continue
                x=torch.tensor(ids[lo:hi])[None]; j=torch.tensor(at-lo-1)
                for k,net in enumerate(ms):sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen+=len(at)
            assert seen==len(sample) and seen>0; per.append([bs,*(sums*len(pos)/seen)])
        p=np.array(per); boots=p[np.random.default_rng(46).integers(len(rows),size=(4000,len(rows)))].sum(1); total=p.sum(0); scores=(total[1:]/total[0]).tolist(); rec={'seed':seed,'steps':256,'slots':131072,'repos':len(rows),'bytes':int(total[0]),'bpb':scores,'diff_minus_control':scores[1]-scores[0],'repo_wins':int((p[:,2]<p[:,1]).sum()),'conditional_ci95':np.quantile((boots[:,2]-boots[:,1])/boots[:,0],[.025,.975]).tolist()};out.append(rec);print(rec,flush=True);(root/'eval.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main(*sys.argv[1:])
