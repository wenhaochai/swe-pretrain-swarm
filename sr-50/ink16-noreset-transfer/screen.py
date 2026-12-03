"""CPU-only isolated transfer; the published Fourier worker is imported unchanged."""
import sys, json, inspect, os, subprocess, tempfile, fcntl, math, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'ink16-fourier-matched'
sys.path.insert(0, str(PRIOR))
import fit as f
PIN = '41ed02fa6ffe142361a925626a75281d5feb834f'
SRC = f.ROOT/f.ARMS['fourier'][0]
LOCK = '/tmp/sr50-prefix-loss-control.lock'
NEW = '        residual = block_residual.float() + a_f32\n'
OLD = '        residual = a_f32\n'

def setup():
    assert not f.git('diff', PIN, '--', PRIOR, SRC)
    pre = json.loads((PRIOR/'prereg.json').read_text())
    assert f.H((PRIOR/'fit.py').read_bytes()) == pre['code_sha256']
    assert f.H(Path('/workspace/sr50-16-dsir-fourier.tar.gz').read_bytes()) == f.ARCH
    for name, digest in json.loads((SRC/'attempt.json').read_text())['archive_members_sha256'].items():
        assert f.H((SRC/name).read_bytes()) == digest
    sys.path.insert(0,str(SRC))
    import inkling_trunk as T
    src = inspect.getsource(T._ckpt_post)
    assert src.count(OLD)==1
    # Prove the in-memory replacement is exactly the published patch applied to the pinned trunk.
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)/'sr-50/ink16-dsir-fourier/inkling_trunk.py'; dest.parent.mkdir(parents=True);dest.write_bytes((SRC/'inkling_trunk.py').read_bytes())
        subprocess.run(['git','apply',str(HERE/'boundary.patch')],cwd=td,check=True)
        assert dest.read_text()==(SRC/'inkling_trunk.py').read_text().replace(src,src.replace(OLD,NEW))
    ns={};exec(compile(src.replace(OLD,NEW),str(HERE/'boundary.patch'),'exec'),T.__dict__,ns)
    return pre,T,ns['_ckpt_post']

def validate(row, ref, plan):
    assert all(row[k]==v for k,v in plan.items())
    assert all(row[k]==ref[k] for k in ('init_sha','cfg_sha','params','optimizer_sha','torch_version','stream_sha','held_sha','input_sha','code_sha','commit'))
    assert row['local_arg_bpb']==row['arg_bits']/plan['arg_bytes'] and math.isfinite(row['arg_bits']) and row['arg_bits']>0

def worker(arm,seed):
    fd=int(os.environ['SCREEN_LOCK_FD']);assert os.path.samefile(LOCK,f'/proc/self/fd/{fd}');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pre,T,changed=setup(); ref=json.loads((PRIOR/f'fourier-{seed}.json').read_text());plan,_,_=f.plan(f.dataset(f.CACHE),seed)
    assert plan==pre['pairs'][f.SEEDS.index(seed)]
    if arm=='carry': T._ckpt_post=changed
    else: assert arm=='replay' and seed==f.SEEDS[0]
    row=f.worker('fourier',seed,f.CACHE);validate(row,ref,plan)
    if arm=='replay': assert all(v==ref[k] for k,v in row.items() if k!='elapsed_s')
    row.update(arm=arm,transfer_worker_sha=f.H(Path(__file__).read_bytes()),patch_sha=f.H((HERE/'boundary.patch').read_bytes()));f.out(HERE/f'{arm}-{seed}.json',row)

def resume():
    assert f.git('branch','--show-current')=='sr-50/ink16-noreset-transfer'
    assert not f.git('diff','HEAD','--',HERE/'screen.py',HERE/'boundary.patch')
    pre=json.loads((PRIOR/'prereg.json').read_text());data=f.dataset(f.CACHE);pairs=[]
    with open(LOCK,'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm,seed in [('replay',41501)]+[('carry',s) for s in f.SEEDS]:
            dest=HERE/f'{arm}-{seed}.json';ref=json.loads((PRIOR/f'fourier-{seed}.json').read_text());plan,_,_=f.plan(data,seed);assert plan==pre['pairs'][f.SEEDS.index(seed)]
            if not dest.exists(): subprocess.run([sys.executable,'-I',__file__,arm,str(seed)],pass_fds=(lock.fileno(),),env=dict(os.environ,SCREEN_LOCK_FD=str(lock.fileno())),timeout=1200,check=True)
            row=json.loads(dest.read_text());validate(row,ref,plan);assert row['arm']==arm and row['transfer_worker_sha']==f.H(Path(__file__).read_bytes()) and row['patch_sha']==f.H((HERE/'boundary.patch').read_bytes())
            if arm=='replay': assert all(row[k]==v for k,v in ref.items() if k not in ('arm','elapsed_s'))
            else: pairs.append(dict(seed=seed,arg_bytes=plan['arg_bytes'],arg_tokens=plan['arg_tokens'],reset_bits=ref['arg_bits'],carry_bits=row['arg_bits'],reset_bpb=ref['local_arg_bpb'],carry_bpb=row['local_arg_bpb'],delta=row['local_arg_bpb']-ref['local_arg_bpb']))
            f.git('add','--',dest)
            if f.git('diff','--cached','--name-only','--',dest): f.git('commit','--only','-m',f'Save {arm} endpoint for seed {seed}','-m','Builds-on: sr-50/ink16-fourier-matched@41ed02fa6f; /447@99623e55.','-m',f.ATTR,'--',dest)
            f.git('push','origin','HEAD:refs/heads/sr-50/ink16-noreset-transfer')
    ds=[p['delta'] for p in pairs];f.out(HERE/'results.json',dict(pairs=pairs,mean_delta=sum(ds)/4,wins=sum(d<0 for d in ds),gate=all(d<0 for d in ds)))
if __name__=='__main__':
    if sys.argv[1]=='resume':resume()
    else:worker(sys.argv[1],int(sys.argv[2]))
