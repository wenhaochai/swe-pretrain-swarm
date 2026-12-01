"""Test whole fresh tokenizer fits and the nested system-body discovery interval."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace

import numpy as np

here=Path(__file__).resolve().parent
repo,data=map(lambda s:Path(s).resolve(),sys.argv[1:])
sha=lambda b:hashlib.sha256(b).hexdigest()
pin=['09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf','857602e9a0998cf53297e412268fa998bfbbf6bb1805576fec62bbf7ba4110a6']

def load(root,k):
    root.mkdir()
    for name in 'train model cuda_kernels triton_kernels fit_pointer pointer optim_zero1'.split():
        (root/(name+'.py')).write_bytes(subprocess.check_output(['git','-C',str(repo),'show',f'd0609844:sr-53/system-body-token/{name}.py']))
    if k:subprocess.run(['git','apply',str(here/'train.patch')],cwd=root,check=True)
    raw=(root/'train.py').read_bytes();assert sha(raw)==pin[k];s=raw.decode(); a=s.index('    # Compress only repeatedly observed');b=s.index('    n_bpe =',a)
    # Identical pair of clock reads at entry/exit of discovery. No per-row profiling on timed fits.
    body=s[a:b];s=s[:a]+'    global _interval\n    _start=(time.perf_counter(),time.process_time())\n'+body+'    _interval=(time.perf_counter()-_start[0],time.process_time()-_start[1])\n'+s[b:];(root/'train.py').write_text(s)
    sys.path.insert(0,str(root));name=f'trainer{k}';spec=importlib.util.spec_from_file_location(name,root/'train.py');mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    ns=vars(mod).copy();exec('def discover(src_toks,src_offs,cand_idxs,src_dec,specials):\n'+body+'    return counts,bodies\n',ns);return mod,ns['discover']

class Count:
    def __init__(self,dec): self.dec=dec;self.eot_id=dec.eot_id;self.calls=0
    def decode_body(self,*args):self.calls+=1;return self.dec.decode_body(*args)

def probe(fs,src,offs,ids,dec,specials):
    counts=[]; results=[]
    for f in fs:
        d=Count(dec);counter,bodies=f(src,offs,ids,d,specials);results.append((list(counter.items()),bodies));counts.append(d.calls)
    assert results[0]==results[1];return counts,results[0][1]

def edge(fs,mod):
    # Different ID encodings may decode to the same body. Preserve insertion order across threshold/count ties.
    header=mod.M.SYSTEM_HEADER; words={1:header+'a'*130,2:header+'a'*130,3:'not a system message',4:header+'b'*130,5:header+'x',6:header+'c'*130+'<special>',7:header+'d'*130,8:header+'e'*130,9:header+'f'*130};dec=SimpleNamespace(eot_id=99,decode_body=lambda x,l,h:(''.join(words[int(i)] for i in x[l:h]),False,False))
    xs=[[i,99] for i in [1,2,4,7,8,9]*4+[3,3,5,6]]+[[5],[99]];e=np.cumsum([0]+[len(x) for x in xs]);off=np.column_stack((e[:-1],e[1:]));src=np.array(sum(xs,[]),np.uint32);calls,bodies=probe(fs,src,off,range(len(xs)),dec,['<special>']);assert bodies==[c*130 for c in 'abde'];return calls

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);mods,fs=zip(*(load(root/str(k),k) for k in range(2)));src,offs=mods[0].load_source_tokens(data/'train');dec=mods[0].SourceDecoder(str(data/'tokenizer/tokenizer.json'));edge_calls=edge(fs,mods[0]);rows=[]
    for seed in (56,57):
        sample=offs[np.random.default_rng(seed).choice(len(offs),256,replace=False)];ids=np.random.default_rng(seed+1337).choice(len(sample),128,replace=False);pairs=[];base=None
        for i in range(4):
            pair=[None,None]
            for k in ((seed+i)%2,(seed+i+1)%2):
                m=mods[k];t=time.perf_counter();c=time.process_time();tok=m.fit_copy_tokenizer(src,sample,dec,4096,64,seed,slice_toks=1024,max_mb=4.);cpu=time.process_time()-c;wall=time.perf_counter()-t
                path=root/f'tok-{seed}-{i}-{k}.json';tok.save(str(path));sig=sha(path.read_bytes());base=base or sig;assert sig==base
                pair[k]=dict(fit_wall=wall,fit_cpu=cpu,body_wall=m._interval[0],body_cpu=m._interval[1]);
            if i:pairs.append(pair)
        calls,bodies=probe(fs,src,sample,ids,dec,list(tok.special_tokens));assert bodies==list(tok.system_bodies);rows.append(dict(seed=seed,dictionary_size=len(bodies),calls=calls,tokenizer_sha=base,pairs=pairs,median_paired={k:median(a[k]/b[k] for a,b in pairs) for k in pairs[0][0]}));print('finished',seed,file=sys.stderr,flush=True)
    print(json.dumps(dict(edge_calls=edge_calls,rows=rows),indent=2))
