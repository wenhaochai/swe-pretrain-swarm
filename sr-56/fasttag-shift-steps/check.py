"""Paired CPU replay from two pinned recipe archives. Emit metrics only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import numpy as np
import torch
from tokenizers import Tokenizer

ARCHIVE = '3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0'
TRAIN = ('3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8', '2308641b69bb521e27d439fc84021bbd30d816809426098b2ba73bdac21d4363')
FLAGS = '--max_steps 6 --seq_len 512 --batch 1 --layers 4 --hidden 128 --mlp_dim 256 --heads 2 --kv_heads 2 --target_vocab 2048 --tok_fit_docs 32 --tok_fit_slice_toks 1024 --tok_fit_max_mb 4 --ce_chunk 128 --ptr_enable 0 --dyn_eval 0 --compile 0 --log_every 1'.split()


def fixture(data, dest):
    dest.mkdir(); split=dest/'train'; split.mkdir(); (dest/'tokenizer.json').symlink_to(data/'tokenizer/tokenizer.json')
    tok=Tokenizer.from_file(str(dest/'tokenizer.json')); role=tok.encode('tool',add_special_tokens=False).ids; sh=tok.token_to_id('<|start_header_id|>')
    offs=np.load(data/'train/offsets.npy',allow_pickle=False); src=np.memmap(data/'train/tokens.bin',np.uint32,'r'); end=0; indices=[]
    with (split/'tokens.bin').open('wb') as f:
        for i in np.linspace(0,len(offs)-1,min(96,len(offs)),dtype=int):
            a,b=offs[i]; row=src[a:b]; c=next((int(p) for p in np.flatnonzero(row==sh) if row[p+1:p+1+len(role)].tolist()==role),0); part=row[max(0,c-1536):min(len(row),c+4096)]; part.tofile(f);indices.append((end,end+len(part)));end+=len(part)
    np.save(split/'offsets.npy',np.asarray(indices,np.int64));return end


def export(path, idx, dst):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ARCHIVE; dst.mkdir()
    allow=set('cuda_kernels fit_pointer model optim_zero1 pointer train triton_kernels'.split()); allow.add('atomic_tagger')
    with tarfile.open(path) as t:
        for f in t:
            name=f.name.removeprefix('./'); assert f.isfile() and name.endswith('.py') and name[:-3] in allow; allow.remove(name[:-3]); (dst/name).write_bytes(t.extractfile(f).read())
    assert not allow


def instrument(dst, arm, patch):
    path = dst/'train.py'
    if arm:
        subprocess.run(['git', 'apply', str(patch)], cwd=dst, check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TRAIN[arm]
    s = path.read_text()
    # Report row counts actually reaching the auxiliary heads; warm-up ignores return values.
    for old,new in [
        ('            total_loss = loss_main','            m2 = m3 = 0\n            total_loss = loss_main'),
        ('            return loss_main, st\n','            return loss_main, st, m2, m3\n'),
        ('            loss, st = run_step(', '            begin = time.perf_counter_ns()\n            loss, st, m2, m3 = run_step('),
        ('            should_finalize_now =', '            elapsed = time.perf_counter_ns() - begin\n            print(f"REPLAY {step} {m2} {m3} {elapsed}", flush=True)\n            should_finalize_now =')]:
        assert s.count(old)==1
        s=s.replace(old,new)
    path.write_text(s)


def train(src, out, data, seed, cwd):
    env=dict(os.environ,NANOTB_ROOT='/task',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',NANOTB_TOKENIZER=str(data/'tokenizer.json'))
    cmd=[sys.executable,'-IB',str(src/'train.py'),'--data',str(data),'--out',str(out),'--seed',str(seed),*FLAGS]
    start=time.perf_counter()
    p=subprocess.run(cmd,cwd=cwd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    process_wall=time.perf_counter()-start
    if p.returncode: raise RuntimeError(p.stdout[-5000:])
    summary=json.loads((out/'config.json').read_text())['train_summary']; stage=[{k:s[k] for k in ('T','B','steps','handoff') if k in s} for s in summary['stages']]; assert [(s['T'],s['B'],s['steps']) for s in stage]==[(256,2,2),(512,1,3),(512,2,1)],stage
    losses=re.findall(r'^step=\s*(\d+) .*?loss=([\d.]+) args_nll=([\d.]+)',p.stdout,re.M); assert len(losses)==6
    trace=[tuple(map(int,r.split()[1:])) for r in p.stdout.splitlines() if r.startswith('REPLAY ')]
    assert [r[0] for r in trace]==list(range(1,7)),trace
    assert any(r[1] and r[2] for r in trace) and trace[-1][1:3]==(0,0),trace
    counts=ast.literal_eval(re.search(r'probe9=(\[[^\]]+\])',p.stdout).group(1));return dict(stage=stage,losses=losses,counts=counts,tokens=summary['total_tokens'],selection=summary['selection'],tokenizer=hashlib.sha256((out/'custom_tok.json').read_bytes()).hexdigest(),heads=[r[1:3] for r in trace],timing=dict(step_ns=[r[3] for r in trace],process_s=process_wall,summary_s=summary['wall_s']))


if __name__=='__main__':
    archive,patch,data=map(lambda p:Path(p).resolve(),sys.argv[1:]);torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); cpu=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,cpu[:min(4,len(cpu))]); data_out=root/'fixture';nt=fixture(data,data_out);src=[root/'p',root/'c'];rows=[]
        for arm,dst in enumerate(src):
            export(archive,arm,dst);instrument(dst,arm,patch)
        for seed,order in [(56,[0,1]),(57,[1,0])]:
            metrics=[None,None];out=[root/f'o{seed}-{k}' for k in range(2)]
            for k in order:metrics[k]=train(src[k],out[k],data_out,seed,root)
            keys=[k for k in metrics[0] if k!='timing'];match={k:metrics[0][k]==metrics[1][k] for k in keys};tensors={}
            for f in ('model.pt','head_fisher.pt'):
                a,b=[torch.load(p/f,map_location='cpu',weights_only=True) for p in out];
                if torch.is_tensor(a):a,b={'tensor':a},{'tensor':b}
                assert a.keys()==b.keys();bad=[n for n in a if a[n].dtype!=b[n].dtype or not torch.equal(a[n],b[n])];tensors[f]=dict(count=len(a),different=bad)
            rows.append(dict(seed=seed,arms=metrics,equal=match,tensors=tensors))
        print(json.dumps(dict(source_tokens=nt,rows=rows),indent=2));sys.exit(int(any(not all(r['equal'].values()) or any(t['different'] for t in r['tensors'].values()) for r in rows)))
