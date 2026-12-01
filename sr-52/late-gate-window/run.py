"""Score frozen eight-block CPU arms at both judge window caps, pairing target draws."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


def extended(code, ckpt, cap):
    spec = importlib.util.spec_from_file_location('arm', code/'model.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = mod.load(ckpt, 'cpu')
    cfg = json.loads((ckpt/'config.json').read_text()); assert cfg['layers']==8
    net = mod.Net(dict(cfg,context=cap)).eval()
    net.load_state_dict(base.net.state_dict(),strict=True)
    for key in ('cos','sin'):
        assert torch.equal(getattr(base.net,key),getattr(net,key)[:base.context])
    base.net=net; base.context=cap
    return base


def main():
    ap=argparse.ArgumentParser()
    for k in ('plain','gated','checkpoints','panel','output'): ap.add_argument(k,type=Path)
    a=ap.parse_args(); sys.path[:0]=[str(a.gated),'/task']; torch.set_num_threads(1)
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    from data import SourceDecoder
    dec=SourceDecoder('/data/tokenizer/tokenizer.json'); raw=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offsets=np.load('/data/train/offsets.npy')
    caps=(256,2048); reports=[]; orig=json.loads((Path(__file__).resolve().parents[1]/'late-gate-context/results.json').read_text())
    for seed in (0,1):
        nets=[extended(code,a.checkpoints/f'{seed}-{i}',max(caps)) for i,code in enumerate((a.plain,a.gated))]; m=nets[0]
        assert (a.checkpoints/f'{seed}-0/tokenizer.json').read_bytes()==(a.checkpoints/f'{seed}-1/tokenizer.json').read_bytes()
        rng=np.random.default_rng(527); rows=[]; count=0
        for doc in np.load(a.panel/'eval_ids.npy'):
            lo,hi=offsets[doc]; hi-=int(raw[hi-1]==dec.eos_id); text=b''.join(map(dec.pb.__getitem__,raw[lo:hi].tolist())).decode(); ids=m.tokenize(text); assert m.detokenize(ids)==text
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); nb=score.span_bytes(text,spans)
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); sel=np.sort(rng.choice(pos,min(len(pos),96),replace=False)); assert len(sel)>0
            row=[nb]; count+=len(sel)
            for cap in caps:
                sums=np.zeros(2); seen=0
                for lo,hi,start,pre in bpb.plan(len(ids),cap-1,m.bos_id,ids[0]):
                    at=sel[(sel>=max(start,lo+1-int(pre)))&(sel<hi)]
                    if not len(at): continue
                    x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1); y=x[0,j+1]
                    for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.logits(x)[0,j],y).sum()
                    seen+=len(at)
                assert seen==len(sel); row.extend(sums*len(pos)/seen)
            rows.append(row)
        p=np.array(rows); total=p.sum(0); means=total[1:]/total[0]; np.testing.assert_array_equal(means[:2],orig[seed]['bpb']); assert count==orig[seed]['draws'] and int(total[0])==orig[seed]['bytes']
        ix=np.random.default_rng(52).integers(len(p),size=(2000,len(p))); b=p[ix].sum(1); boot=b[:,1:]/b[:,:1]
        contrasts=np.array([[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1]])
        reports.append(dict(seed=seed,draws=count,bytes=int(total[0]),repos=len(p),scores=means.tolist(),order='plain256,gated256,plain2048,gated2048',delta256_delta2048_interaction=(contrasts@means).tolist(),conditional_repo_intervals=np.quantile(boot@contrasts.T,[.025,.975],axis=0).T.tolist(),wins2048=int((p[:,4]<p[:,3]).sum())))
        print(reports[-1],flush=True)
    with a.output.open('x') as f: json.dump(reports,f,indent=2); f.write('\n')


if __name__=='__main__': main()
