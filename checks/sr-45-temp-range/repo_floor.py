"""TRAIN-only source-length exposure audit (#bf86cfa); no score or exported membership."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
CODE=HERE.parents[1]/'sr-45/temp-range'
sys.path[:0]=[str(HERE),str(CODE),'/task']
from train import AsyncMetadataScanner, compute_selection_plan, GoldenEpochResampler


def audit(p,repo,eff,hold):
    sampler=GoldenEpochResampler(p,repo,hold,777)
    idx=sampler.always_idx; n=np.bincount(repo[p>0],minlength=repo.max()+1)[repo[idx]]
    # Expectation over random starting phase; compare with a finite consecutive-epoch replay.
    adj=(1-p[idx].astype(float))*eff[idx]; mass=float(p.astype(float)@eff)
    counts=np.zeros(len(p),np.int32); epochs=128
    for e in range(epochs): counts+=sampler.sample_mask(e)
    return dict(docs=len(p),eligible=int((p>0).sum()),repos_with_eligible_docs=len(idx),
                forced_below_one=int((p[idx]<1).sum()),singletons_below_one=int(((n==1)&(p[idx]<1)).sum()),
                planned_tokens=mass,extra_floor_tokens=float(adj.sum()),extra_from_singletons=float(adj[n==1].sum()),
                extra_above_peer_threshold=float(adj[p[idx]>=.999].sum()),expected_excess_pct=float(100*adj.sum()/mass),
                replay_tokens_per_epoch=float(counts.astype(float)@eff/epochs),epochs=epochs)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--report',type=Path,required=True); a=ap.parse_args()
    split=Path('/data/train'); off=np.load(split/'offsets.npy',allow_pickle=False)
    meta,_,err=AsyncMetadataScanner(str(split),len(off),180).join(); assert meta is not None,err
    # Distinct fallback hashes for missing instance IDs; no held-out exclusions in the source-length proxy.
    p,r,st=compute_selection_plan(off,meta,np.arange(len(off)),set(),32768,True,.75,.5,.16,.22)
    full=audit(p,r,np.minimum(off[:,1]-off[:,0],32768),set()); full['metadata_flags']=st
    # Run actual miniature selection with its absent metadata, fitted tokenizer, prompt hashes and exclusions.
    import train, subprocess
    from preflight import train_slice, FLAGS
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='floor-audit-') as td:
        root=Path(td); train_slice(Path('/data'),root/'data'); out=root/'out'
        flags=list(FLAGS);flags[flags.index('--seed')+1]='73'
        code="""import sys,runpy,json,numpy as np
sys.path[:0]=[sys.argv.pop(1),sys.argv.pop(1),'/task']
import repo_floor as aud,train
old=train.compute_selection_plan
def checked(offs,meta,hashes,hold,**kw):
 p,r,st=old(offs,meta,hashes,hold,**kw); m=aud.audit(p,r,np.minimum(offs[:,1]-offs[:,0],kw['T']),hold);m['metadata_flags']=st;print('AUDIT_PLAN='+json.dumps(m),flush=True);return p,r,st
train.compute_selection_plan=checked
train.main()
"""
        cmd=[sys.executable,'-I','-B','-c',code,str(HERE),str(CODE),'--data',str(root/'data'),'--out',str(out),*flags,'--max_steps','17']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_CPU_BF16_TEST='0',NANOTB_TRITON_CPU='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1',NANOTB_ROOT='/task',TMPDIR=td)
        proc=subprocess.run(cmd,capture_output=True,text=True,env=env,cwd=td,timeout=420)
        if proc.returncode: raise RuntimeError(proc.stderr[-2000:]+proc.stdout[-1000:])
        mini=json.loads(next(s[11:] for s in proc.stdout.splitlines() if s.startswith('AUDIT_PLAN=')))
    result=dict(source_length_proxy=full,miniature_native=mini);print(json.dumps(result,indent=2))
    with a.report.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
