"""Independent 1024-context TRAIN trunk, with two matched scoring-window controls."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from pair import CODE, FLAGS, AsyncMetadataScanner, build, collect, fit_score, score, select, variant


def measure(m,data,fit,conf,cap):
    assert cap <= m.context
    fr,tr=collect(m,data,fit,cap); cr,te=collect(m,data,conf,cap)
    size=np.array([r['bytes'] for r in cr])*math.log(2); base=sum(r['base_nats'] for r in cr)/size.sum()
    boot=np.random.default_rng(317).integers(len(cr),size=(10000,len(cr))); res=[]
    for start in (41,71,97):
        x,y=[np.array(fit_score(tr,te,start,arm,cr)) for arm in (0,1)]
        d=y-x; ci=np.quantile(d[boot].sum(1)/size[boot].sum(1),[.025,.975]); res.append(dict(start=start,old_bpb=base+x.sum()/size.sum(),new_bpb=base+y.sum()/size.sum(),delta=d.sum()/size.sum(),better_sessions=int((d<0).sum()),ci=ci.tolist(),extra_nats_old=x.tolist(),extra_nats_new=y.tolist())); print(cap,start,res[-1]['delta'],flush=True)
    return dict(fit=fr,confirmation=cr,base_bpb=base,results=res)


def with_trunk(run):
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1');torch.set_num_threads(2)
    src=Path('/data'); off=np.load(src/'train/offsets.npy'); meta,_,err=AsyncMetadataScanner(str(src/'train'),len(off),180).join(); assert err is None
    seed=173; ids,fit,conf,desc=select(off,meta,seed); prev,_,pc,_=select(off,meta,137); a_docs,b_docs=set(ids[conf]),set(prev[pc]); a_repos,b_repos=({meta[1][i] for i in v} for v in (a_docs,b_docs)); overlap=dict(docs=len(a_docs&b_docs),repos=len(a_repos&b_repos))
    with tempfile.TemporaryDirectory(prefix='sr45-depth-1024-',dir='/tmp') as td:
        w=Path(td);data=w/'data';out=w/'out';build(src,data,off,meta,ids);flags=list(FLAGS);flags[flags.index('--seed')+1]=str(seed);flags[flags.index('--seq_len')+1]='1024'
        subprocess.run([sys.executable,'-I','-B',str(CODE/'train.py'),'--data',str(data),'--out',str(out),*flags,'--prog_3stage','0','--max_steps','128'],cwd=w,env=dict(os.environ,TMPDIR=td),check=True,timeout=540)
        cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];tc=s['temperature_calibration'];assert (s['total_tokens'],s['steps'])==(128*1024,128) and tc['fit']['source_ids']==fit and tc['confirmation']['source_ids']==conf
        m=score.load_model(str(CODE),str(variant(out,w,'raw',cfg,None,False)),torch.device('cpu')); assert m.pointer is not None and m.bonus is None and m.context==1024
        return run(m,data,fit,conf),dict(seed=seed,steps=s['steps'],tokens=s['total_tokens'],context=m.context,split=desc['group_disjoint'],confirmation_overlap_with_137=overlap)


def compare_caps(m,data,fit,conf):
    res={cap:measure(m,data,fit,conf,cap) for cap in (256,1024)}
    for split in ('fit','confirmation'):
        def signature(cap): return [(r['source_id'],r['targets'],r['bytes']) for r in res[cap][split]]
        assert signature(256)==signature(1024)
    return res


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    res,report=with_trunk(compare_caps);report['caps']=res
    with a.report.open('x') as f: json.dump(report,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__': main()
