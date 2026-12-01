"""Complete the 2x2 TRAIN panel. Inputs: gain-cross root, multilag root, fresh output root."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


def main():
    gain,prior,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir(); plain=out/'plain'
    shutil.copytree(gain/'control',plain,ignore=shutil.ignore_patterns('__pycache__'))
    p=plain/'model.py'; s=p.read_text(); assert s.count('z=8*self.embed(x)')==1; p.write_text(s.replace('z=8*self.embed(x)','z=self.embed(x)'))
    for seed in (0,1):
        subprocess.run([sys.executable,'-IB',str(plain/'train.py'),'--data',str(gain/'fixture'),'--out',str(out/f'plain-{seed}'),'--seed',str(seed),'--smoke','--steps','384'],check=True)
    # The primary paired run is independent; wait for its own checks and final score.
    import time
    for _ in range(120):
        if (gain/'results/results.json').is_file(): break
        time.sleep(10)
    sys.path[:0]=[str(plain),'/task']; from data import SourceDecoder
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1); dec=SourceDecoder('/data/tokenizer/tokenizer.json'); src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offs=np.load('/data/train/offsets.npy',allow_pickle=False)
    panel=np.load(gain/'panel/eval_ids.npy'); assert np.array_equal(panel,np.load(prior/'panel/eval_ids.npy')); res=[]
    for seed in (0,1):
        dirs=[out/f'plain-{seed}',prior/'results'/f'{seed}-0',gain/'results'/f'{seed}-0',gain/'results'/f'{seed}-1']; codes=[plain,prior/'control',gain/'control',gain/'treatment']; nets=[]
        stats=[json.loads((d/'train_stats.json').read_text()) for d in dirs]; assert all(all(t[k]==stats[0][k] for k in ('steps','seed','input_tokens','parameters','swa_steps')) for t in stats)
        assert len({(d/'tokenizer.json').read_bytes() for d in dirs})==1
        for i,(d,code) in enumerate(zip(dirs,codes)):
            spec=importlib.util.spec_from_file_location(f'arm{i}',code/'model.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod); nets.append(mod.load(d,'cpu'))
        rng=np.random.default_rng(527); per=[]
        for i in panel:
            lo,hi=offs[i]; hi-=int(src[hi-1]==dec.eos_id); text=b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode();m=nets[0];ids=m.tokenize(text); assert m.detokenize(ids)==text
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); nb=score.span_bytes(text,spans); pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans)); sel=np.sort(rng.choice(pos,min(96,len(pos)),replace=False)); sums=np.zeros(4); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=sel[(sel>=max(start,lo+1-int(pre)))&(sel<hi)]
                if not len(at): continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1)
                for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen+=len(at)
            assert seen==len(sel) and seen>0; per.append([nb,*(sums*len(pos)/seen)])
        v=np.array(per); total=v.sum(0); scores=total[1:]/total[0]; idx=np.random.default_rng(52).integers(len(v),size=(10000,len(v))); boot=v[idx].sum(1); b=boot[:,1:]/boot[:,0,None]
        # Positive interaction means the benefit of count init is smaller under stronger gain.
        c=np.array([1,-1,-1,1]); ci=np.quantile(b@c,[.025,.975]); ref=json.loads((gain/'results/results.json').read_text())[seed]; old=json.loads((prior/'results/results.json').read_text())[seed]; assert np.allclose(scores[2:],ref['bpb'],atol=1e-8,rtol=0) and abs(scores[1]-old['bpb'][0])<1e-8
        res.append(dict(seed=seed,order=['plain','directed','gain','gain_directed'],bpb=scores.tolist(),interaction=float(scores@c),repo_bootstrap_interval=ci.tolist(),nbytes=int(total[0]),repo_bytes_bits=per)); print(seed,scores,scores@c,ci,flush=True)
    (out/'results.json').write_text(json.dumps(res,indent=2)+'\n')


if __name__=='__main__': main()
