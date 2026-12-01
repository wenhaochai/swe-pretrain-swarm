"""Train-only fixed-checkpoint screen. No fitted constants are used in a recipe."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'attempt-novelty/recipe'))
import model
from train import SourceDecoder, load_source_tokens
from nanotb import bpb
from nanotb.appl import decode_offsets
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask


@torch.no_grad()
def collect(root, eval_ids, checkpoint):
    net = model.load(str(checkpoint), torch.device('cpu'))
    assert net.bos_id is None
    lens = torch.as_tensor(net.tok.pb_lens).double().clamp_min(1).log()
    rng = np.random.default_rng(527)
    t, offs = load_source_tokens(root/'train')
    dec = SourceDecoder(str(root/'tokenizer/tokenizer.json'))
    docs = []
    for i in eval_ids:
        a,b = offs[i]; seq = t[a:b]; seq = seq[:-1] if seq[-1]==dec.eos_id else seq
        text = b''.join(map(dec.pb.__getitem__, seq.tolist())).decode()
        ids = net.tokenize(text); assert net.detokenize(ids)==text
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        mask = model_output_mask(text, decode_offsets(net,ids,text), spans); mask[0]=False
        pos = np.flatnonzero(mask); at = np.sort(rng.choice(pos, size=min(len(pos),192), replace=False))
        assert len(at)>0
        zs,ys = [],[]
        for lo,hi,s,_ in bpb.plan(len(ids),net.context,None,ids[0]):
            u = torch.as_tensor(at[(at>=max(1,s)) & (at<hi)]-lo)
            if not len(u): continue
            x = torch.tensor([ids[lo:hi]])
            zs.append(net.logits(x)[0,u-1].double()); ys.append(x[0,u])
        z,y = torch.cat(zs),torch.cat(ys); assert len(y)==len(at) and z.shape[1]==len(lens)
        docs.append((z,y,torch.full(y.shape,len(pos)/len(y),dtype=torch.float64),span_bytes(text,spans)))
    return docs,lens


def fit(docs, lens, use_length):
    z,y,w = [torch.cat([d[i] for d in docs]) for i in range(3)]; w=w/w.sum()
    params = np.array([1.,0.]); lower=np.array([.5,-1.]);upper=np.array([2.,1.]); k=2 if use_length else 1
    def loss(v): return (w*F.cross_entropy(z*v[0]+lens*v[1],y,reduction='none')).sum().item()
    for _ in range(50):
        p=(z*params[0]+lens*params[1]).softmax(1); ez=(p*z).sum(1); el=p@lens
        grad=np.array([w@(ez-z.gather(1,y[:,None])[:,0]),w@(el-lens[y])]); zz=z-ez[:,None]; ll=lens-el[:,None]
        h01=w@((p*zz*ll).sum(1)); H=np.array([[w@((p*zz.square()).sum(1)),h01],[h01,w@((p*ll.square()).sum(1))]])
        free=np.flatnonzero((np.arange(2)<k) & ~((params==lower)&(grad>0)) & ~((params==upper)&(grad<0)))
        if not len(free) or np.max(abs(grad[free]))<1e-8: break
        step=np.zeros(2);step[free]=np.linalg.solve(H[np.ix_(free,free)],grad[free]); old=loss(params)
        for i in range(30):
            new=np.clip(params-step*(.5**i),lower,upper)
            if loss(new)<old: break
        else: raise RuntimeError('line search failed')
        params=new
    else: raise RuntimeError('fit did not converge')
    return params


def screen(docs,lens):
    rows=[]
    for fold in (0,1):
        fit_docs=docs[fold::2]; test_docs=docs[1-fold::2]
        arms=[(1.,0.),fit(fit_docs,lens,False),fit(fit_docs,lens,True)]; print('fit fold',fold,'params',arms,flush=True)
        for z,y,w,nb in test_docs:
            rows.append([nb,*[float(w@F.cross_entropy(z*b+lens*g,y,reduction='none'))/np.log(2) for b,g in arms]])
    data=np.asarray(rows); total=data.sum(0); print('bytes',int(total[0]),'cross-fit identity / temp / temp+length',total[1:]/total[0], 'length delta',(total[3]-total[2])/total[0],'repo wins',sum(data[:,3]<data[:,2]),'/',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path);p.add_argument('fixture',type=Path);p.add_argument('checkpoint',type=Path);args=p.parse_args()
    screen(*collect(args.root,np.load(args.fixture/'eval_ids.npy'),args.checkpoint))
