"""Head-gradient noise for role-proportional sampling vs uniform sampling of the same pairs.
Usage: python -I variance.py FROZEN_CHECKPOINT /data [seed]. CPU-only diagnostic.
"""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).parent/'recipe'),'/task']
import model as M
from train import SourceDecoder, ToolArgsTokenTagger, load_source_tokens


def run(path,root,seed):
    torch.set_num_threads(1);device=torch.device('cpu');m=M.load(path,device)
    toks,off=load_source_tokens(root/'train');dec=SourceDecoder(root/'tokenizer/tokenizer.json');rng=np.random.default_rng(seed)
    tag=ToolArgsTokenTagger(m.tok); rows=[];W=m.model.lm_head.weight.float();assert not m.dyn_cfg.get('enabled')
    # This diagnostic uses a fixed weight vector from the short parent before cooldown; ignores MTP and conjugate targets.
    wlut=torch.tensor([.11,.04,.28,.20,.28,.36,1.24,.96,.42]);n=256
    for d in rng.choice(len(off),96,replace=False):
        text,hb,he=dec.decode_body(toks,*map(int,off[d]));ids=np.asarray(m.tokenize(('<|begin_of_text|>' if hb else '')+text));cats=tag.tag_session_slice(ids,0,len(ids))
        if len(ids)<=n:continue
        # One uniform crop and one anchored to an argument. Report separately; no claimed corpus average.
        args=np.flatnonzero((cats==6)|(cats==7));starts=[int(rng.integers(len(ids)-n))]; starts+=([int(np.clip(rng.choice(args)-n//2,0,len(ids)-n-1))] if len(args) else [])
        for stratum,start in enumerate(starts):
            x=torch.tensor(ids[start:start+n]).long().view(1,-1);target=torch.tensor(ids[start+1:start+n+1]).long();w=wlut[torch.tensor(cats[start+1:start+n+1].astype(np.int64))]; order=w.argsort(stable=True);a,b=order[:n//2],order[n//2:].flip([0]);W0=w[a];W1=w[b]
            cu,_,pos,dk=M.doc_boundaries_and_pos(x,eos_id=m.eos_id); cos,sin=[z.index_select(0,pos) for z in m._rope];xf=x.flatten();h=m.model.hidden(xf,cos,sin,dk,cu,n,log_pos=torch.log1p(pos.float()/16),sink_local=(~dk)|(xf==m.eot_id)).float()
            U=(h@W.T).softmax(-1);U[torch.arange(n),target]-=1.
            # A row contributes G_i = (p_i - y_i) outer h_i to unweighted head gradient.
            D=U.square().sum(1)*h.square().sum(1);I=(U[a]*U[b]).sum(1)*(h[a]*h[b]).sum(1)
            # Independent pairs => sum trace(Cov) = E||g_hat-g||^2; common negative cross term accounted for.
            ps=((W0*W1)*(D[a]+D[b]-2*I)).sum();uniform=(W0**2*D[a]+W1**2*D[b]-2*W0*W1*I).sum()
            g=(U*w[:,None]).T@h; z=w.sum().square();rows.append([stratum,float(ps/z),float(uniform/z),float(g.square().sum()/z)])
    for k in (0,1):
        rr=np.asarray(rows);rr=rr[rr[:,0]==k];p,u,g=rr[:,1:].sum(0);print('stratum',k,'windows',len(rr),'role/uniform variance',p/u,'squared noise/signal',p/g,u/g)


if __name__=='__main__':
    with torch.no_grad():run(Path(sys.argv[1]),Path(sys.argv[2]),54540 if len(sys.argv)<4 else int(sys.argv[3]))
