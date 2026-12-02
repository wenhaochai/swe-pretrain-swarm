"""Score held-TRAIN argument draws in batches of fixed-length windows."""
import sys,gzip,json
from pathlib import Path
import numpy as np
import torch
sys.path.append('/task');from nanotb import score,bpb

def main(base,arm,panel,root,seed):
    torch.set_num_threads(1);root=Path(root);seed=int(seed)
    want=set(map(int,np.load(Path(panel)/'eval_ids.npy')))
    ck=[root/f'{seed}-{s}' for s in ('base','arm')]
    assert (ck[0]/'custom_tok.json').read_bytes()==(ck[1]/'custom_tok.json').read_bytes()
    ms=[score.load_model(code,str(p),torch.device('cpu')) for code,p in zip((base,arm),ck)];m=ms[0]; rng=np.random.default_rng(527);per=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for idx,line in enumerate(f):
            if idx not in want:continue
            r=json.loads(line)['text']; ids=m.tokenize(r); assert m.detokenize(ids)==r
            spans=score.tool_args_spans(r,score.tool_call_spans(r,score.assistant_spans(r))); bs=score.span_bytes(r,spans); pos=np.flatnonzero(score.model_output_mask(r,np.asarray(m.token_offsets(r)),spans));sample=np.sort(rng.choice(pos,min(96,len(pos)),replace=False)); sums=np.zeros(2); n=0; wins=[]; locs=[]
            def flush():
                x=torch.tensor(wins); row=torch.tensor([j for j,a in enumerate(locs) for _ in a]); col=torch.tensor(np.concatenate(locs)); y=x[row,col+1]
                for k,model in enumerate(ms):sums[k]+=bpb._bits_of(model.logits(x)[row,col],y).sum()
                wins.clear();locs.clear()
            for lo,hi,start,pre in bpb.plan(len(ids),m.context,None,ids[0]):
                at=sample[(sample>=max(start,lo+1))&(sample<hi)]
                if not len(at):continue
                wins.append(ids[lo:hi]+[m.eos_id]*(m.context-(hi-lo)));locs.append(at-lo-1);n+=len(at)
                if len(wins)>=8:flush()
            if wins:flush()
            assert n==len(sample) and n>0;per.append([bs,*(sums*len(pos)/n)]);
            if len(per)==len(want):break
    p=np.array(per);boots=p[np.random.default_rng(46).integers(len(p),size=(4000,len(p)))].sum(1);total=p.sum(0);scores=(total[1:]/total[0]).tolist();rec={'seed':seed,'steps':256,'slots':131072,'repos':len(p),'bytes':int(total[0]),'bpb':scores,'delta':scores[1]-scores[0],'repo_wins':int((p[:,2]<p[:,1]).sum()),'conditional_ci95':np.quantile((boots[:,2]-boots[:,1])/boots[:,0],[.025,.975]).tolist()};print(rec,flush=True);(root/f'eval-{seed}.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
