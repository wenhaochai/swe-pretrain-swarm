"""Compare EOS-delimited v2 attention-cost estimates on native and extra TRAIN rows."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def load(slug):
    spec=importlib.util.spec_from_file_location(slug,HERE.parent/slug/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);assert m.t is t;return m

def main():
    native=load('data-native-pack-modes');extra=load('data-extra-packed-density');assert Path(t.__file__).resolve().parent==HERE.parent/'data-ref-v2-15m/recipe'
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    T=a.seq_len;assert T==32768 and a.loop_passes==1;windows=[-1 if i%a.full_attn_every==a.full_attn_offset%a.full_attn_every else a.sliding_window for i in range(a.layers)]
    tok,ids,cats,offs,hs,_=native.prepare();bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=bool(a.one_win_per_sess),sess_hashes=hs,ctx_warmup=a.ctx_warmup,epoch=0,win_jitter=bool(a.win_jitter),adaptive_multi_win=bool(a.adaptive_multi_win));info=t.ES.auto_discover_subsets('/data/train');tag=t.ToolArgsTokenTagger(tok)
    def row(v,c,e):
        cu,mx,_,_=t.M.doc_boundaries_and_pos_np(v[None,:],eos_id=tok.eos_id);assert cu[-1]==T and cu[0]==0 and mx==max(np.diff(cu));segs=[(0,int(lo),int(hi),0) for lo,hi in zip(cu,cu[1:])];area=float(t.compute_bin_costs([segs],T,windows)[0]);_,cat,ok=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);return [area,int(mx),int((ok&np.isin(cat,[6,7])).sum())]
    def summary(rows):
        ar,mx,args=np.array(rows).T;return dict(n=len(rows),mean_area=ar.mean(),area_quantiles=np.quantile(ar,[0,.25,.5,.75,1]).tolist(),full_length=int((mx==T).sum()),mean_longest=mx.mean(),arg_targets=int(args.sum()))
    nr=[row(*t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id)) for b in bins];er=[];groups=[]
    for r in range(4):
        for w in range(2):
            sample=[];observed=extra.measure(info,tok,tag,r,T,w,lambda *arrays:sample.append(row(*arrays)));s=summary(sample);assert observed['args']==s['arg_targets'] and s['n']==16;groups.append(dict(rank=r,worker=w,**s));er.extend(sample)
    ns=summary(nr);es=summary(er);print(json.dumps(dict(T=T,layer_windows=windows,native=ns,extra=es,groups=groups,extra_to_native_mean_area=es['mean_area']/ns['mean_area'],scope='v2 stock estimator applied to actual model cu boundaries, normalized by full global area. Native: uniform 128 TRAIN sessions, unsharded epoch-zero one-window pack, no resampling. Extra: first 16 actual windows per isolated worker, ranks 0..3, no exclusions. Not actual displaced rows, rank maxima, GPU timing, or BPB.'),indent=2))

if __name__=='__main__':main()
