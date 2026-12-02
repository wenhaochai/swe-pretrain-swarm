"""Observe post-broadcast installed state on both CPU trainer ranks."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

repo, archive, data = map(lambda x: Path(x).resolve(), sys.argv[1:])
parent = subprocess.check_output(['git','-C',str(repo),'show','2ed06198:sr-56/fasttag-late-meta/check.py'])
assert hashlib.sha256(parent).hexdigest() == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
h = {}; exec(compile(parent.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'),h)

def observe(src):
    h['instrument'](src)
    p=src/'train.py'; s=p.read_text()
    tag='                    cur_stage_idx += 1'
    probe='''                    sample_state = {k: v.tolist() if isinstance(v,np.ndarray) else v for k,v in vars(resampler_box[0]).items()}
                    with open(os.path.join(args.out, f'plan-{rank}-{cur_stage_idx}.json'),'w') as pf:
                        json.dump(dict(state=sample_state,excluded=sorted(train_excl_set),fit=list(ptr_fit_docs),val=list(val_eval_docs),
                                       p=p_inc.tolist(),repos=repo_ids.tolist(),status=hs_pkg[0],pending=meta_pending,
                                       cache=len(epoch_cache),same_object=(resampler_box[0] is original_sampler),backend=dist.get_backend()),pf)
'''
    for a,b in [('dist.init_process_group("gloo")', 'dist.init_process_group("gloo",init_method="file://"+os.environ["PROBE_STORE"],rank=rank,world_size=world)'),(tag,probe+tag),('        epoch_cache = {}','        original_sampler = resampler_box[0]\n        epoch_cache = {}')]:
        assert s.count(a)==1;s=s.replace(a,b)
    p.write_text(s)

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); ds=root/'fixture'; src=root/'src'; h['ns']['export'](archive,1,src); observe(src); meta=h['fixture'](ds); results=[]
    env=dict(os.environ,NANOTB_ROOT='/task',NANOTB_TOKENIZER=str(ds/'tokenizer.json'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1')
    for good in (True,False):
        out=root/('valid' if good else 'short')
        with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
            for m in meta if good else meta[:-1]: f.write(json.dumps(m)+'\n')
        cmd=[sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*h['ns']['FLAGS']]
        logs=[root/f'rank-{i}.log' for i in range(2)]; procs=[]
        try:
            for i,log in enumerate(logs):
                with log.open('w') as f: procs.append(subprocess.Popen(cmd,cwd=root,env=dict(env,RANK=str(i),LOCAL_RANK=str(i),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',PROBE_STORE=str(root/f'store-{out.name}')),stdout=f,stderr=subprocess.STDOUT))
            import time
            start=time.monotonic()
            while any(p.poll() is None for p in procs):
                if any(p.returncode not in (None,0) for p in procs) or time.monotonic()-start>480: break
                time.sleep(.5)
            if any(p.poll()!=0 for p in procs): raise RuntimeError('\n'.join(p.read_text()[-5000:] for p in logs))
        finally:
            for p in procs:
                if p.poll() is None: p.kill()
                p.wait()
        rows=[[json.loads((out/f'plan-{r}-{i}.json').read_text()) for i in range(2)] for r in range(2)]
        keys=('state','excluded','fit','val','p','repos')
        for i,(a,b) in enumerate(zip(*rows)):
            assert all(a[k]==b[k] for k in (*keys,'status','pending','same_object','backend'))
            for x in (a,b):
                assert x['backend']=='gloo' and x['status']==('running' if not i else 'swapped' if good else 'failed')
                assert x['pending']==(i==0) and x['same_object']==(not (i and good))
                assert (x['cache']==0)==bool(i and good)
        for a,b in rows:
            assert any(a[k]!=b[k] for k in keys)==good
        if not good: assert 'count_mismatch:111!=112' in logs[0].read_text()
        s=json.loads((out/'config.json').read_text())['train_summary'];steps=[t['steps'] for t in s['stages']];assert steps==[2,3,1] and s['total_tokens']==7168
        w=torch.load(out/'model.pt',weights_only=True,map_location='cpu');assert all(torch.isfinite(x).all() for x in w.values());assert torch.isfinite(torch.load(out/'head_fisher.pt',weights_only=True,map_location='cpu')).all()
        results.append(dict(case=out.name,stages=steps,exposure=s['total_tokens'],model_tensors=len(w),handoffs=[x['status'] for x in rows[0]],cache_sizes=[[x['cache'] for x in pair] for pair in rows],changed=[k for k in keys if rows[0][0][k]!=rows[0][1][k]],ranks_matching=True));print('checked',out.name,file=sys.stderr,flush=True)
    print(json.dumps(results,indent=2))
