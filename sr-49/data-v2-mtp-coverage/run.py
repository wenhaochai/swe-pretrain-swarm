"""Measure how much argument supervision survives per-row MTP top-k on TRAIN."""
import ast
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('area',HERE.parent/'data-v2-row-area/run.py');area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area);t=area.t

def panel(ranks,**prepare_kwargs):
    native=area.load('data-native-pack-modes');extra=area.load('data-extra-packed-density');torch.manual_seed(49);torch.set_num_threads(1)
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    T=a.seq_len;cap=min(a.mtp_cap,T);assert a.batch==8 and a.stage3_double_batch<=0 and a.mtp2_weight>0 and a.mtp3_weight>0
    tree=ast.parse(Path(t.__file__).read_bytes());node,=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='mtp_cat_lut'];lut=torch.tensor(ast.literal_eval(node.value.args[0]));assert lut.tolist()==[0,0,0,0,0,.5,1,1,0]
    tok,ids,cats,offs,hs,_=native.prepare(**prepare_kwargs);bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=bool(a.one_win_per_sess),sess_hashes=hs,epoch=0,ctx_warmup=a.ctx_warmup,win_jitter=bool(a.win_jitter),adaptive_multi_win=bool(a.adaptive_multi_win));info=t.ES.auto_discover_subsets('/data/train');tag=t.ToolArgsTokenTagger(tok)
    def row(v,c,e):
        _,cat,ok=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);r=Counter(rows=1,args=int((ok&np.isin(cat,[6,7])).sum()))
        for h in (2,3):
            valid=np.logical_and.reduce([ok[j:j+T-h+1] for j in range(h)]);wt=lut[torch.from_numpy(cat[h-1:].astype(np.int64))]*torch.from_numpy(valid);chosen=wt[torch.topk(wt+torch.rand_like(wt)*(1e-4*(wt>0)),cap,sorted=False).indices];n=int((wt==1).sum());k=int((chosen==1).sum());shell=int((chosen==.5).sum());assert k==min(cap,n) and shell==min(cap-k,int((wt==.5).sum()));r.update({f'h{h}_eligible':n,f'h{h}_selected':k,f'h{h}_shell_selected':shell,f'h{h}_arg_over_cap_rows':int(n>cap)})
        return r
    nr=sum((row(*t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id)) for b in bins),Counter());groups=[];er=Counter()
    for rank in ranks:
        for w in range(2):
            g=Counter();obs=extra.measure(info,tok,tag,rank,T,w,lambda *xs:g.update(row(*xs)));assert obs['args']==g['args'];er.update(g);groups.append(dict(rank=rank,worker=w,counts=dict(g)))
    return nr,er,groups,cap

def main():
    nr,er,groups,cap=panel(range(4));old=json.loads((area.HERE/'results.json').read_text());assert all(r['args']==old[n]['arg_targets'] and r['rows']==old[n]['n'] for r,n in [(nr,'native'),(er,'extra')]);print(json.dumps(dict(native=dict(nr),extra=dict(er),groups=groups,cap=cap,scope='Previously measured TRAIN rows; no optimizer, loss or GPU. Counts per active MTP step: stock priority classes, one row per rank, replicated torch topk + jitter; within-class selected IDs need not match GPU. Native unsharded uniform-session epoch-zero pack, extra isolated prefixes; not an actual training mixture.'),indent=2))

if __name__=='__main__':main()
