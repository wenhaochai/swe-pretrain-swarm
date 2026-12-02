"""Train-only window counts and equal-checkpoint end-to-end evaluator comparison."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
RECIPE='sr-53/macro-static-trunk/recipe'
sys.path.insert(0,str(HERE.parents[1]/RECIPE))
import train as T
import trunk_eval as alt


class Observe:
    def __init__(self): self.count=0; self.elements=0
    def __getattr__(self,k): return getattr(np,k)
    def asarray(self,a,*args,**kwargs):
        if kwargs.get('dtype')==np.int64:
            self.count+=1; self.elements+=a.size
        return np.asarray(a,*args,**kwargs)


def run(ck,tmp):
    torch.set_num_threads(1); wrap=T.M.load(str(ck),'cpu'); tok=wrap.tok; model=wrap.model
    source=subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+RECIPE+'/trunk_eval.py']); ns={}; exec(compile(source,'parent_eval','exec'),ns)
    fns=[ns['eval_trunk_bpb'],alt.eval_trunk_bpb]; tagger=T.ToolArgsTokenTagger(tok)
    src,off=T.load_source_tokens('/data/train'); dec=T.SourceDecoder('/data/tokenizer/tokenizer.json'); idx=np.linspace(0,len(off)-1,64,dtype=np.int64)
    T._FUSED_SETUP_CTX=(src,off,dec,tok,tagger,idx,str(tmp)); _,lens,*_=T._fused_worker_pass1((0,0,len(idx))); T._FUSED_SETUP_CTX=None
    ends=lens.cumsum(); offs=np.column_stack((ends-lens,ends)); ids=np.memmap(tmp/'tok_0.u16',np.uint16,'r'); cats=np.memmap(tmp/'cat_0.u8',np.uint8,'r'); assert len(ids)==len(cats)==ends[-1]
    coverage=[]
    for t in (512,16384,32768):
        count=skip=slots=saved=0
        for a,b in offs:
            n=int(b-a)-int(b>a and ids[b-1]==tok.eos_id); prev=0
            if n<2: continue
            for lo in range(0,n,max(1,t//2)):
                hi=min(lo+t,n); start=lo+max(1,prev-lo); c=cats[a+start:a+hi]; empty=not np.any((c==6)|(c==7)); count+=1; skip+=empty; slots+=hi-lo; saved+=(hi-lo)*empty
                if hi==n: break
                prev=hi
        coverage.append(dict(t=t,windows=count,empty=int(skip),positions=int(slots),saved=int(saved)))
    # Unmodified tokens/categories, only caps at prefix ends. Include a real tool-argument region if prefixes are empty.
    regions=[(int(a),min(int(a)+1537,int(b))) for a,b in offs[:8]]
    first=int(np.flatnonzero((cats==6)|(cats==7))[0]); doc=int(np.searchsorted(ends,first,side='right')); regions.append((max(int(offs[doc,0]),first-256),min(int(ends[doc]),first+769)))
    def measure(tokens,categories,bounds):
        args=(model,tok,tokens,categories,np.array(bounds,dtype=np.int64),list(range(len(bounds))),0,1); observed=[]; outputs=[]
        for fn in fns:
            counter=Observe(); globals_=fn.__wrapped__.__globals__; real=globals_['np']; globals_['np']=counter
            try: outputs.append(fn(*args))
            finally: globals_['np']=real
            observed.append((counter.count,counter.elements))
        assert outputs[0]==outputs[1]; return args,outputs[0],observed
    args,result,observed=measure(ids,cats,regions); assert result[1]>0 and observed[1][1]<observed[0][1]
    # Final EOS excluded; labels on each side of half-stride, first token, last scored token and empty rows.
    rng=np.random.default_rng(5497); ti=rng.integers(0,tok.vocab_size,1027,dtype=np.uint16); ti[-1]=tok.eos_id
    for positions in ([],[0],[1,256,511,512,768,1025,1026]):
        cs=np.zeros_like(ti,dtype=np.uint8); cs[positions]=7; _,r,_=measure(ti,cs,[(0,0),(0,1),(0,len(ti))]); assert bool(r[1])==bool(len(positions)>1)
    rows=[]
    for k in range(6):
        row=[None,None]
        for j in (k%2,1-k%2):
            wall,cpu=time.perf_counter_ns(),time.process_time_ns(); out=fns[j](*args); row[j]=[(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]; assert out==result
        rows.append(row)
    print(json.dumps(dict(docs=len(idx),positions=len(ids),coverage=coverage,crop_score=result,observed_calls_elements=observed,ms=rows)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp: run(Path(sys.argv[1]),Path(tmp))
