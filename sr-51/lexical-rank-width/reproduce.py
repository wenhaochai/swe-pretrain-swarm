"""Run after qwen32k-vocab-check/reproduce.py: python -IB reproduce.py PRIOR PANEL NEW_DIR [128|512]."""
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
    prior,panel,out=map(lambda p:Path(p).resolve(),sys.argv[1:4]); ctx=int(sys.argv[4]) if len(sys.argv)>4 else 128; assert ctx in (128,512); batch=2 if ctx==128 else 1; out.mkdir()
    code=prior/'directed'; sys.path[:0]=[str(code),'/task']
    from data import SourceDecoder
    from model import load
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(4)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_MODE='speedrun',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    names=['rank32','rank128']
    here=Path(__file__).resolve().parent
    assert (code/'count_init.py').read_bytes()==(here.parent/'qwen15-directed/recipe/count_init.py').read_bytes()
    for name in names:
        arm=out/name; shutil.copytree(code,arm,ignore=shutil.ignore_patterns('__pycache__'))
        p=arm/'train.py'; s=p.read_text(); rank="r=max(1,c['dim']//16)"; assert s.count(rank)==1
        if name=='rank128': s=s.replace(rank,"r=max(1,c['dim']//4)")
        for old,new in [('T,B=(128,2)',f'T,B=({ctx},{batch})'),('context=128 if tiny',f'context={ctx} if tiny'),('dim=128,heads=2','dim=512,heads=8'),('inter=384,layers=4','inter=1536,layers=8'),('    while True:', '    import hashlib\n    samples=hashlib.sha256()\n    while True:'),('        # Short fixed-step', '        for v in (rows,picks): samples.update(v.numpy().tobytes())\n        # Short fixed-step'),('stats=dict(seed=', 'stats=dict(batch_sha256=samples.hexdigest(),seed=')]:
            assert s.count(old)==1; s=s.replace(old,new)
        p.write_text(s)
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offs=np.load('/data/train/offsets.npy',allow_pickle=False); dec=SourceDecoder('/data/tokenizer/tokenizer.json'); texts=[]
    for idx in np.load(panel/'eval_ids.npy',allow_pickle=False):
        lo,hi=offs[idx]; hi-=int(src[hi-1]==dec.eos_id); texts.append(b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode())
    results=[]
    for seed in (0,1):
        paths=[out/f'{seed}-{name}' for name in names]
        for name,dst in zip(names,paths):
            with (out/f'{seed}-{name}.log').open('x') as log:
                subprocess.run([sys.executable,'-IBu',str(out/name/'train.py'),'--data',str(prior/'fixture'),'--out',str(dst),'--seed',str(seed),'--smoke','--steps','96'],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        stats=[json.loads((d/'train_stats.json').read_text()) for d in paths]; assert all(all(a[k]==stats[0][k] for k in ('steps','seed','parameters','input_tokens','swa_steps','batch_sha256')) for a in stats)
        assert stats[0]['steps']==96 and stats[0]['input_tokens']==96*ctx*batch and len(stats[0]['swa_steps'])==5
        assert all((d/'tokenizer.json').read_bytes()==(prior/'results'/f'{seed}-1/tokenizer.json').read_bytes() for d in paths)
        configs=[json.loads((d/'config.json').read_text()) for d in paths]; assert configs[0]==configs[1] and [configs[0][k] for k in ('dim','heads','inter','layers','vocab','context')]==[512,8,1536,8,32768,ctx]
        nets=[load(d,'cpu') for d in paths]; m=nets[0]; rng=np.random.default_rng(527); per=[]
        for text in texts:
            ids=m.tokenize(text); assert m.detokenize(ids)==text; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); n=score.span_bytes(text,spans)
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans));sel=np.sort(rng.choice(pos,min(len(pos),32),replace=False)); sums=np.zeros(2); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=sel[(sel>=max(start,lo+1-int(pre)))&(sel<hi)]
                if not len(at):continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:at[-1]])[None]; j=torch.tensor(at-lo+int(pre)-1); targets=torch.tensor([ids[i] for i in at]); seen+=len(j)
                for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.net.head(net.net.hidden(x)[0,j]),targets).sum()
            assert seen==len(sel) and seen>0; per.append([n,*(sums*len(pos)/seen)])
        p=np.array(per); tot=p.sum(0); vals=tot[1:]/tot[0]
        boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1); b=boot[:,1:]/boot[:,0,None]; contrasts={}
        for i,j in [(1,0)]:
            contrasts[f'{names[i]}_minus_{names[j]}']=dict(delta=float(vals[i]-vals[j]),interval=np.quantile(b[:,i]-b[:,j],[.025,.975]).tolist(),wins=int((p[:,i+1]<p[:,j+1]).sum()))
        row=dict(context=ctx,batch=batch,seed=seed,parameters=stats[0]['parameters'],batch_sha256=stats[0]['batch_sha256'],train_seconds=[a['trainer_elapsed_s'] for a in stats],steps=stats[1]['steps'],input_tokens=stats[1]['input_tokens'],swa_steps=stats[1]['swa_steps'],repos=len(p),bytes=int(tot[0]),order=names,bpb=vals.tolist(),contrasts=contrasts);results.append(row);print(row,flush=True)
        (out/f'{seed}-result.json').write_text(json.dumps(row,indent=2)+'\n')
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__': main()
