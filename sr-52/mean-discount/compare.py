"""Compare frozen CPU arms on identical sampled, judge-aligned held-TRAIN targets."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from train import SourceDecoder, load_source_tokens
import model
from nanotb import bpb
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
from nanotb.appl import decode_offsets


def compare(root, fixture, arms, draws, loaders=None):
    cpu=torch.device('cpu'); loaders=loaders or [model.load]*len(arms)
    mods=[load(str(d),cpu) for load,d in zip(loaders,arms,strict=True)]
    assert len({(d/'custom_tok.json').read_bytes() for d in arms})==1, 'tokenizer changed between arms'
    m=mods[0]; assert all(a.bos_id is None and a.context==m.context for a in mods)
    r=np.random.default_rng(527); perdoc=[]; nrows=0
    root=Path(root);src,off=load_source_tokens(root/'train'); dec=SourceDecoder(str(root/'tokenizer/tokenizer.json'))
    contributions=np.zeros((len(arms),2)); counts=np.zeros(2)
    for i in np.load(Path(fixture)/'eval_ids.npy'):
        a,b=off[i];seq=src[a:b];seq=seq[:-1] if seq[-1]==dec.eos_id else seq
        text=b''.join(map(dec.pb.__getitem__,seq.tolist())).decode()
        ids=m.tokenize(text); assert m.detokenize(ids)==text
        spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        nb=span_bytes(text,spans);mask=model_output_mask(text,decode_offsets(m,ids,text),spans);mask[0]=False
        pos=np.flatnonzero(mask);n=len(pos); sel=np.sort(r.choice(pos,size=min(draws,n),replace=False))
        if not n or not nb:continue
        bits=np.zeros(len(arms)); observed=0
        for lo,hi,s,prefix in bpb.plan(len(ids),m.context,None,ids[0]):
            at=sel[(sel>=max(1,s)) & (sel<hi)]
            if not len(at):continue
            observed+=len(at); x=torch.tensor([ids[lo:hi]]); u=torch.tensor(at-lo); y=x[0,u]
            # Gold is used only to partition losses, never passed back into a prediction.
            visible=torch.tensor([bool((x[0,:p]==target).any()) for p,target in zip(u,y)])
            counts += np.bincount(visible.numpy().astype(int),minlength=2)*n/len(sel)
            for j,net in enumerate(mods):
                with torch.no_grad():
                    z=net.logits(x)[0,u-1].float()
                    losses=torch.nn.functional.cross_entropy(z,y,reduction='none').double().numpy()/np.log(2)
                bits[j]+=losses.sum()
                contributions[j]+=np.bincount(visible.numpy().astype(int),weights=losses,minlength=2)*n/len(sel)
        assert observed==len(sel);nrows+=observed;perdoc.append([nb,*(bits*n/observed)])
    data=np.array(perdoc);tot=data.sum(axis=0); print('repos, sampled targets, bytes',len(data),nrows,int(tot[0]));print('arms',*[a.name for a in arms]);print('estimated pooled BPB',tot[1:]/tot[0]);g=np.random.default_rng(52);res=data[g.integers(len(data),size=(2000,len(data)))].sum(axis=1); bp=res[:,1:]/res[:,:1]
    np.testing.assert_allclose(contributions.sum(1),tot[1:])
    print('fraction of weighted targets absent / visible',counts/counts.sum())
    print('absent / visible BPB contributions by arm',contributions/tot[0])
    print('absent / visible BPB changes vs first arm',(contributions-contributions[:1])/tot[0])
    for j in range(len(arms)):
        for k in range(j):print('contrast',j,k, 'delta, paired repo-bootstrap interval', (tot[j+1]-tot[k+1])/tot[0],np.quantile(bp[:,j]-bp[:,k],[.025,.975]),'repo wins',int((data[:,j+1]<data[:,k+1]).sum()))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('fixture');p.add_argument('arms',nargs='+',type=Path);p.add_argument('--draws',type=int,default=192);compare(**vars(p.parse_args()))
