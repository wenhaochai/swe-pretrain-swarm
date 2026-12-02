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
manifest = json.loads((here/'archive.json').read_text())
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
    env=dict(os.environ,NANOTB_MODE='speedrun',NANOTB_ROOT='/task',NANOTB_TOKENIZER=str(ds/'tokenizer.json'),CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1');env.pop('NANOTB_TRAIN_SECONDS',None)
    flags=[*h['ns']['FLAGS'],'--ptr_enable','1','--ptr_steps','1','--ptr_force_save','1']
    # Request isolated mode for launcher and workers (run.py --no-python uses the explicit executable).
    cmd=[sys.executable,'-IB','-m','torch.distributed.run','--standalone','--local-addr=127.0.0.1','--nproc_per_node=2','--no-python',sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*flags]
    log=root/'trainer.log'
    with log.open('w') as f:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try: p.wait(timeout=300)
        finally:
            if p.poll() is None: os.killpg(p.pid,signal.SIGKILL);p.wait()
    if p.returncode: raise RuntimeError(log.read_text()[-6000:])
    cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];assert s['pointer']['saved'] and s['steps']==6 and s['total_tokens']==7168 and not cfg['dyn_eval']['enabled']
    clock=[json.loads(x) for x in (out/'clock.jsonl').read_text().splitlines()];steps=[x for x in clock if 'dt' in x];assert [x['step'] for x in steps]==list(range(1,7)) and abs(steps[-1]['total']-s['clock_s'])<.001 and clock[0]['world_size']==2
    sys.path[:0]=[str(src),'/task']; import train
    from nanotb import score
    toks,offs=train.load_source_tokens(str(data/'train'));decoder=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'));docs=[];nbytes=0
    for i in np.random.default_rng(5600).permutation(len(offs)):
        if i<len(meta):continue
        text=decoder.decode_body(toks,*map(int,offs[i]))[0]
        for m in score.ASST_RE.finditer(text):
            turn=m.group()
            if not 128<=len(turn.encode())<=1024:continue
            count=score.span_bytes(turn,score.tool_args_spans(turn,score.tool_call_spans(turn,score.assistant_spans(turn))))
            if count:docs.append({'id':str(i),'text':turn});nbytes+=count;break
        if len(docs)==16:break
    assert len(docs)==16
    fixture=root/'turns.jsonl';fixture.write_text(''.join(json.dumps(x)+'\n' for x in docs));r=score.worker(str(src/'model.py'),str(out),str(fixture),0,1,None,device=torch.device('cpu'),max_window=512,causal=True,stateless=True)
    assert r['sessions']==16 and r['bytes_args']==nbytes and np.isfinite(r['bits_args']) and r['bits_args']>0 and r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped'] and not r['roundtrip_failures'] and not r['offset_failures'] and not r['test_time_adaptation']
    print(json.dumps(dict(archive_sha256=manifest['sha256'],trainer_steps=s['steps'],stage_steps=[x['steps'] for x in s['stages']],padded_positions=s['total_tokens'],clock_records=len(steps),clock_source_sha256=clock[0]['clock_sha256'],worker_sessions=r['sessions'],arg_bytes=nbytes,arg_bits=r['bits_args'],train_excerpt_bpb_args=r['bits_args']/nbytes,causal_checks=len(r['causal']['checks']),stateless_ok=True,offset_failures=0,roundtrip_failures=0),indent=2))
