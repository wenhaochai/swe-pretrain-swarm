# The shared fixture path comes from the outer driver; never pass it to train.py.
"""Train and score a reduced configuration from the verified archive, without source edits."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import torch

repo, archive, data = [Path(s).resolve() for s in sys.argv[1:]]
here = Path(__file__).resolve().parent
manifest = json.loads((here.parent/'fasttag-safe-900'/'archive.json').read_text())
sha = lambda data: hashlib.sha256(data).hexdigest()
assert sha(archive.read_bytes()) == manifest['sha256']
source = subprocess.check_output(['git','-C',str(repo),'show','2ed06198:sr-56/fasttag-late-meta/check.py'])
assert sha(source) == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
# The inherited train-only fixture builder takes its paths from argv; it does not export the code.
h = {}; exec(compile(source.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'), h)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); src=root/'payload'; src.mkdir(); ds=root/'fixture'; out=root/'ckpt'
    with tarfile.open(archive) as t:
        members=t.getmembers(); assert len(members)==8 and {m.name for m in members}==set(manifest['members'])
        for m in members:
            assert m.isfile() and Path(m.name).name==m.name and m.name.endswith('.py')
            raw=t.extractfile(m).read(); assert sha(raw)==manifest['members'][m.name]; (src/m.name).write_bytes(raw)
    meta=h['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
        for row in meta: f.write(json.dumps(row)+'\n')
    assert len(meta)==112
    env=dict(os.environ,NANOTB_MODE='speedrun',NANOTB_ROOT='/task',NANOTB_TOKENIZER=str(ds/'tokenizer.json'),CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1');env.pop('NANOTB_TRAIN_SECONDS',None);env.pop('CHECK_FIXTURE')
    seed = int(os.environ['CHECK_SEED']); weight = float(os.environ['CHECK_TC_FRAC'])
    assert seed in (56,57) and weight in (0.,0.1)
    flags=[*h['ns']['FLAGS'], '--max_steps','48','--w_tool','0.11','--tok_fit_tc_frac',str(weight),'--ptr_enable','1','--ptr_steps','1','--ptr_force_save','1']
    # Request isolated mode for launcher and workers (run.py --no-python uses the explicit executable).
    cmd=[sys.executable,'-IB','-m','torch.distributed.run','--standalone','--local-addr=127.0.0.1','--nproc_per_node=2','--no-python',sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed',str(seed),*flags]
    log=root/'trainer.log'
    with log.open('w') as f:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try: p.wait(timeout=1200)
        finally:
            if p.poll() is None: os.killpg(p.pid,signal.SIGKILL);p.wait()
    if p.returncode: raise RuntimeError(log.read_text()[-6000:])
    cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];assert s['pointer']['saved'] and s['steps']==48 and not cfg['dyn_eval']['enabled']
    clock=[json.loads(x) for x in (out/'clock.jsonl').read_text().splitlines()];steps=[x for x in clock if 'dt' in x];assert [x['step'] for x in steps]==list(range(1,49)) and abs(steps[-1]['total']-s['clock_s'])<.001 and clock[0]['world_size']==2
    sys.path[:0]=[str(src),'/task']; import train
    from nanotb import score
    from nanotb.appl import decode_offsets
    from nanotb.bpb import token_bits, plan, window_len
    panels={}
    for panel in ('fresh','old'):
        fixture=Path(os.environ['CHECK_FIXTURE'])/(panel+'.jsonl'); docs=score.read_sessions(str(fixture))
        device=torch.device('cpu'); path=str(src/'model.py'); cap=512
        r=score.worker(path,str(out),str(fixture),0,1,None,device=device,max_window=cap,causal=True,stateless=True)
        assert r['sessions']==48 and r['bytes_args']>0 and np.isfinite(r['bits_args']) and r['bits_args']>0
        assert r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped'] and not r['test_time_adaptation'] and not r['offset_failures'] and not r['roundtrip_failures']
        model=score.load_model(path,str(out),device); rows=[]; targets=0
        if hasattr(model,'eval'): model.eval()
        for doc in docs:
            text=doc['text']; ids=list(model.tokenize(text)); off=decode_offsets(model,ids,text)
            assert len(plan(len(ids),window_len(model,cap),model.bos_id,ids[0]))==1
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            mask=score.model_output_mask(text,off,spans); bits=token_bits(model,ids,device,max_window=cap)
            assert mask.any() and np.isfinite(bits[mask]).all()
            targets+=int(mask.sum())
            rows.append([score.span_bytes(text,spans),float(bits[mask].sum())])
        assert sum(x[0] for x in rows)==r['bytes_args'] and abs(sum(x[1] for x in rows)-r['bits_args'])<1e-6
        panels[panel]=dict(digest=sha(fixture.read_bytes()),bytes=r['bytes_args'],bits=r['bits_args'],bpb=r['bits_args']/r['bytes_args'],arg_tokens=targets,tokens=r['tokens'],rows=rows,checks=len(r['causal']['checks']))
    print(json.dumps(dict(seed=seed,tc_frac=weight,panels=panels,vocab=cfg['model']['vocab'],tokenizer=sha((out/'custom_tok.json').read_bytes()),stage=[x['steps'] for x in s['stages']],padded=s['total_tokens'])))
