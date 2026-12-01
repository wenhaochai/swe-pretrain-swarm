"""Run after qwen32k-vocab-check/reproduce.py: python -IB reproduce.py PRIOR PANEL NEW_DIR."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


@torch.inference_mode()
def main():
    prior,panel,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
    code=prior/'directed'; sys.path[:0]=[str(code),'/task']
    from data import SourceDecoder
    from model import load
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(4); orig=json.loads((prior/'results/results.json').read_text())
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_MODE='speedrun',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    names=['ordinary','input','output','both']; codes={}
    for name,w in [('input','input_weight,di,al'),('output','output_weight,do,ar')]:
        d=out/name; shutil.copytree(code,d,ignore=shutil.ignore_patterns('__pycache__')); codes[name]=d
        p=d/'count_init.py'; s=p.read_text(); both='((input_weight,di,al),(output_weight,do,ar))'; assert s.count(both)==1; p.write_text(s.replace(both,f'(({w}),)'))
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offs=np.load('/data/train/offsets.npy',allow_pickle=False); dec=SourceDecoder('/data/tokenizer/tokenizer.json'); texts=[]
    for idx in np.load(panel/'eval_ids.npy',allow_pickle=False):
        lo,hi=offs[idx]; hi-=int(src[hi-1]==dec.eos_id); texts.append(b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode())
    results=[]
    for seed in (0,1):
        paths=[prior/'results'/f'{seed}-0',out/f'{seed}-input',out/f'{seed}-output',prior/'results'/f'{seed}-1']
        for name,dst in zip(names[1:3],paths[1:3]):
            subprocess.run([sys.executable,'-IB',str(codes[name]/'train.py'),'--data',str(prior/'fixture'),'--out',str(dst),'--seed',str(seed),'--smoke','--steps','192'],check=True,env=env)
        stats=[json.loads((d/'train_stats.json').read_text()) for d in paths]; assert all(all(a[k]==stats[0][k] for k in ('steps','seed','parameters','input_tokens','swa_steps')) for a in stats); assert len({(d/'tokenizer.json').read_bytes() for d in paths})==1
        nets=[load(d,'cpu') for d in paths]; m=nets[0]; rng=np.random.default_rng(527); per=[]
        for text in texts:
            ids=m.tokenize(text); assert m.detokenize(ids)==text; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); n=score.span_bytes(text,spans)
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans));sel=np.sort(rng.choice(pos,min(len(pos),32),replace=False)); sums=np.zeros(4); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=sel[(sel>=max(start,lo+1-int(pre)))&(sel<hi)]
                if not len(at):continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:at[-1]])[None]; j=torch.tensor(at-lo+int(pre)-1); targets=torch.tensor([ids[i] for i in at]); seen+=len(j)
                for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.net.head(net.net.hidden(x)[0,j]),targets).sum()
            assert seen==len(sel) and seen>0; per.append([n,*(sums*len(pos)/seen)])
        p=np.array(per); tot=p.sum(0); vals=tot[1:]/tot[0]; assert np.allclose(vals[[0,3]],orig[seed]['bpb'],rtol=0,atol=1e-5)
        boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1); b=boot[:,1:]/boot[:,0,None]; contrasts={}
        for i,j in [(1,0),(2,0),(3,1),(3,2),(1,2)]:
            contrasts[f'{names[i]}_minus_{names[j]}']=dict(delta=float(vals[i]-vals[j]),interval=np.quantile(b[:,i]-b[:,j],[.025,.975]).tolist(),wins=int((p[:,i+1]<p[:,j+1]).sum()))
        row=dict(seed=seed,order=names,bpb=vals.tolist(),contrasts=contrasts);results.append(row);print(row,flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__': main()
