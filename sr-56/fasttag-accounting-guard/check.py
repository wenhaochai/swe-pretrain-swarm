"""Full reduced trainer cases. Never terminate a peer just because the other exited."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

repo, archive, data = (Path(p).resolve() for p in sys.argv[1:])
here = Path(__file__).resolve().parent
base = '0dc0ca2f6278f8c49db0a05e4b890ed8caa0d070'
clock_sha = 'c50fd98c8def86fa3a8ad0754ab8a06f60ac19368349851fb419dc6eb3d4fd25'


def blob(spec):
    return subprocess.check_output(['git', '-C', str(repo), 'show', spec])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(Path('/task/nanotb/clock.py')) == clock_sha
fixture = blob('2ed06198:sr-56/fasttag-late-meta/check.py')
assert hashlib.sha256(fixture).hexdigest() == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
h = {}; exec(compile(fixture.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'), h)


def prepare(src):
    h['ns']['export'](archive, 1, src)
    for row in blob(base + ':sr-56/fasttag-guard-stack/pins.txt').decode().splitlines():
        rev, path = row.split()
        subprocess.run(['git','apply','-'],cwd=src,input=blob(rev+':'+path),check=True)
    train = src/'train.py'
    assert sha(train) == 'dca956403016dda726f9e6b7d66d070e17588c9d2649128947d9999b24c23982'
    assert sha(src/'fit_pointer.py') == 'f0232e31455773450f53b87392e66dbe417ed2f201b9f4cb06ec9fe6b4b3b773'
    subprocess.run(['git','apply',str(here/'train.patch')],cwd=src,check=True)
    digest = sha(train)
    old = 'dist.init_process_group("gloo")'; s = train.read_text(); assert s.count(old) == 1
    train.write_text(s.replace(old,'dist.init_process_group("gloo",init_method="file://"+os.environ["STORE"],rank=rank,world_size=world)'))
    return digest


def check(case, root, src, ds):
    out = root/case
    small = case in ('spent','end')
    env = dict(os.environ, TMPDIR='/tmp', NANOTB_ROOT='/task', NANOTB_TOKENIZER=str(ds/'tokenizer.json'),
               NANOTB_TRAIN_SECONDS='0' if small else '900', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               WORLD_SIZE='2', GLOO_SOCKET_IFNAME='lo', STORE=str(root/f'store-{case}'), CASE=case)
    cmd = [sys.executable,'-IB',str(here/'probe.py'),str(src/'train.py'),'--data',str(ds),'--out',str(out),
           '--seed','56',*h['ns']['FLAGS'],'--ptr_enable','1','--ptr_steps','1','--ptr_force_save','1']
    paths = [root/f'{case}-{r}.log' for r in range(2)]; ps = []
    try:
        for r,path in enumerate(paths):
            with path.open('w') as f:
                ps.append(subprocess.Popen(cmd,cwd=root,env=dict(env,RANK=str(r),LOCAL_RANK=str(r)),stdout=f,stderr=subprocess.STDOUT))
        deadline = time.monotonic()+480
        for p in ps: p.wait(timeout=max(.01, deadline-time.monotonic()))
    finally:
        for p in ps:
            if p.poll() is None: p.kill(); p.wait()
    logs = [p.read_text() for p in paths]; codes = [p.returncode for p in ps]
    ok = case in ('normal','spent'); io = case in ('init','step','end')
    try:
        assert codes == ([0,0] if ok else [1,1])
        events = [json.loads(line) for line in (out/'clock.jsonl').read_text().splitlines()]
        steps = [e['step'] for e in events if 'step' in e]
        n = {'normal':6,'spent':1,'end':1,'step':1,'init':0,'decision_error':0}[case]
        assert steps == list(range(1,n+1))
        assert [e.get('event','step') for e in events] == (([] if case == 'init' else ['init']) + ['step']*n + (['end'] if case=='spent' else []))
        if events:
            assert events[0]['clock_sha256']==clock_sha and events[0]['world_size']==2 and events[0]['clock_path']=='/task/nanotb/clock.py'
        decisions = {'normal':[1]*6,'spent':[0],'end':[0],'step':[1,1],'init':[],'decision_error':[]}[case]
        transcript = ['init '+str(int(case=='init'))]
        for i,d in enumerate(decisions):
            transcript.extend([f'decision {d}', 'stop '+str(int(io and i==len(decisions)-1))])
        for log in logs:
            assert [x.removeprefix('PROBE returned ') for x in log.splitlines() if x.startswith('PROBE returned ')] == transcript
        artifacts = sorted(p.name for p in out.iterdir() if p.name in ('model.pt','config.json','head_fisher.pt','pointer.pt'))
        assert ('[done]' in logs[0]) == ok
        if ok:
            assert all('Traceback' not in log for log in logs)
            assert artifacts == sorted(['model.pt','config.json','head_fisher.pt']+(['pointer.pt'] if case=='normal' else []))
            summary = json.loads((out/'config.json').read_text())['train_summary']; assert summary['steps']==n
            if case=='normal': assert [v['steps'] for v in summary['stages']]==[2,3,1] and summary['total_tokens']==7168
            import model
            runner = model.load(str(out),torch.device('cpu')); assert torch.isfinite(runner.head_fisher).all()
            assert (runner.pointer is not None) == (case=='normal')
            for obj in (runner.model,runner.pointer):
                if obj is not None: assert all(torch.isfinite(x).all() for x in obj.state_dict().values())
        else:
            assert not artifacts
            if io:
                op = 'init' if case=='init' else 'stop'
                msg = ('ValueError: I/O operation on closed file' if case=='end' else 'OSError: injected clock file '+case+' write')
                assert logs[0].index('Traceback') < logs[0].index(msg) < logs[0].index(f'PROBE send {op} 1')
                assert msg not in logs[1] and all(f'RuntimeError: rank 0 clock.{op} accounting failed' in log for log in logs)
            else:
                assert 'OSError: injected decision transport error' in logs[0] and 'PROBE send stop' not in logs[0]
                assert all('accounting failed' not in log for log in logs)
        return dict(case=case, exits=codes, decision_bits=decisions, step_records=n, end_record=case=='spent',
                    final_artifacts=artifacts, root_io_traceback_before_error_status=True if io else None)
    except Exception:
        print('\n'.join(log[-5000:] for log in logs),file=sys.stderr); raise


os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
    root=Path(tmp); src=root/'src'; ds=root/'fixture'; digest=prepare(src); meta=h['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
        for m in meta: f.write(json.dumps(m)+'\n')
    sys.path.insert(0,str(src)); rows=[]
    for case in ('normal','init','step','spent','end','decision_error'):
        rows.append(check(case,root,src,ds)); print('checked '+case,file=sys.stderr,flush=True)
    print(json.dumps(dict(clock_sha256=clock_sha,patched_train_sha256=digest,cases=rows),indent=2))
