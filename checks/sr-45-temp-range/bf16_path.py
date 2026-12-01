"""CPU BF16 native TRAIN fit/reload regression. Read-only instrumentation; not a submission."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from preflight import FLAGS, train_slice, score_window, variant


def observe(torch):
    counts=Counter()
    def pre(module, args):
        if type(module).__name__=='SessionPointer':
            _,h,_,lm,*rest=args
            target=bool(len(rest)>1 and rest[1] is not None)
            counts[(str(h.dtype),str(lm.dtype),target,torch.is_grad_enabled())]+=1
    handle=torch.nn.modules.module.register_module_forward_pre_hook(pre)
    return counts,handle


def serialize(counts):
    return [dict(hidden=h,logits=z,target=t,grad=g,calls=n) for (h,z,t,g),n in sorted(counts.items())]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--code',type=Path,default=HERE.parents[1]/'sr-45/temp-range');p.add_argument('--report',type=Path,required=True);p.add_argument('--fit',type=Path);p.add_argument('--all-bf16',action='store_true',help='also force BF16 during CPU trunk training; reproduces the unsupported CE workspace mismatch');a=p.parse_args()
    code=a.code.resolve(strict=True);sys.path[:0]=[str(code),'/task']; import torch
    torch.set_num_threads(2)
    if a.fit:
        import train
        if not a.all_bf16:
            # The CPU CE workspace is FP32. Switch modes only when the native
            # post-training pointer fit starts; all later trunk forwards are BF16.
            os.environ['NANOTB_CPU_BF16_TEST']='0'
            native=train.PTR.fit_session_pointer
            def fit(*args,**kwargs):
                os.environ['NANOTB_CPU_BF16_TEST']='1'
                return native(*args,**kwargs)
            train.PTR.fit_session_pointer=fit
        counts,handle=observe(torch)
        sys.argv=[str(code/'train.py'),'--data',str(a.fit/'data'),'--out',str(a.fit/'out'),*FLAGS,'--max_steps','17']
        train.main();handle.remove();assert counts[('torch.bfloat16','torch.float32',True,True)]>0,counts
        a.report.write_text(json.dumps(serialize(counts)));return
    from nanotb import bpb,score
    import numpy as np
    with tempfile.TemporaryDirectory(prefix='sr45-bf16-',dir='/tmp') as td:
        root=Path(td);os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='1',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1',TMPDIR=td)
        data=root/'data'; out=root/'out';train_slice(Path('/data'),data)
        subprocess.run([sys.executable,'-I','-B',__file__,'--code',str(code),'--fit',td,'--report',str(root/'fit.json'),*(['--all-bf16'] if a.all_bf16 else [])],cwd=root,check=True,timeout=420)
        cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary']; assert s['steps']==17 and s['pointer']['enabled'] and s['temperature_calibration']['status']=='fit'
        counts,handle=observe(torch);m=score.load_model(str(code),str(out),torch.device('cpu')); x,mask=score_window(data,m,score)
        bits=bpb.token_bits(m,x,'cpu',max_window=256);assert np.isfinite(bits[mask]).all()
        causal=bpb.causal_check(m,x,'cpu',seed=33,max_window=256);assert causal['ok'],causal
        xt=torch.tensor(x)[None];z=m.logits(xt); pos=int(np.flatnonzero(mask)[8]); changed=xt.clone();changed[:,pos+1:]=m.eos_id; delta=float((z[:,:pos+1]-m.logits(changed)[:,:pos+1]).abs().max());assert delta<=1e-3
        # Truncation can change CPU kernel shapes; report separately from same-shape mutation.
        trunc=float((z[:,:pos+1]-m.logits(xt[:,:pos+1])).abs().max())
        adaptive=score.load_model(str(code),str(variant(out,root,'force-adapt',cfg,{'beta':1.,'adaptive':True},False)),torch.device('cpu'))
        adapt_check=bpb.causal_check(adaptive,x,'cpu',seed=33,max_window=256);assert adapt_check['ok']
        az=adaptive.logits(xt);ad=float((az[:,:pos+1]-adaptive.logits(changed)[:,:pos+1]).abs().max());assert ad<=1e-3 and torch.isfinite(az).all()
        handle.remove();assert counts[('torch.bfloat16','torch.float32',False,False)]>0,counts
        res=dict(trunk_training_dtype='float32',forced_adaptive_judge_max_delta=adapt_check['max_diff'],forced_adaptive_inside_call_delta=ad,steps=s['steps'],temperature=s['temperature_calibration']['selected'],fit_pointer=json.loads((root/'fit.json').read_text()),reloaded_pointer=serialize(counts),arg_tokens=int(mask.sum()),finite_arg_bits=True,causal=causal,inside_call_suffix_delta=delta,inside_call_truncation_delta=trunc)
        with a.report.open('x') as f:json.dump(res,f,indent=2,allow_nan=False);f.write('\n')
        print(res)


if __name__=='__main__': main()
