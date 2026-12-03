"""Recompute the historical audit, fill only missing EC endpoints, analyze paired contrasts."""
import fcntl
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CARRY = HERE.parent / 'ink16-noreset-transfer'
MATCH = HERE.parent / 'ink16-fourier-matched'
sys.path.insert(0, str(MATCH))
import fit as f

BRANCH = 'sr-50/ink16-carry-by-fourier'
LOCK = '/tmp/sr50-prefix-loss-control.lock'
PATCH = CARRY / 'boundary.patch'
MATCH_PIN = '41ed02fa6ffe142361a925626a75281d5feb834f'
CARRY_PIN = 'dc7aac2a8ad7bf8dd08e17635a68847620045819'
SHARED = ('init_sha', 'params', 'cfg_sha', 'optimizer_sha', 'torch_version', 'stream_sha', 'held_sha', 'code_sha', 'input_sha')


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return f.H(path.read_bytes())


def old(seed):
    return {k:load(p / f'{arm}-{seed}.json') for k,p,arm in (
        ('ER',MATCH,'exact'), ('FR',MATCH,'fourier'), ('FC',CARRY,'carry'))}


def check(row, cell, plan, ref):
    arm = 'exact' if cell in ('ER','EC') else 'fourier'
    assert all(row[k] == v for k,v in plan.items()) and all(row[k] == ref[k] for k in SHARED)
    assert row['arm'] == {'FC':'carry','EC':'exact-carry'}.get(cell,arm)
    folder, commit = f.ARMS[arm]
    assert row['commit'] == commit and row['code_sha'] == digest(MATCH/'fit.py')
    assert row['optimizer_sha'] == digest(f.ROOT/folder/'optim_zero1.py')
    assert row['input_sha'] == f.INPUT and row['params'] == 568896
    assert row['mid_grad_min'] > 0 and (row['unvisited_grad_max'] > 0 if arm == 'fourier' else row['unvisited_grad_max'] == 0)
    assert math.isfinite(row['arg_bits']) and row['arg_bits'] > 0 and row['local_arg_bpb'] == row['arg_bits']/plan['arg_bytes']
    if cell in ('FC','EC'):
        assert row['patch_sha'] == digest(PATCH)
        assert row['transfer_worker_sha'] == digest(CARRY/'screen.py' if cell == 'FC' else Path(__file__))


def audit():
    for pin,folder in [(MATCH_PIN,MATCH),(CARRY_PIN,CARRY)]+[(c,f.ROOT/p) for p,c in f.ARMS.values()]:
        assert not f.git('diff',pin,'--',folder)
    d = f.dataset(f.CACHE)
    pre = load(MATCH/'prereg.json')
    den = load(CARRY/'denominators.json')
    assert pre['windows_sha256'] == den['windows_sha256'] == f.INPUT and pre['code_sha256'] == digest(MATCH/'fit.py')
    replay = load(CARRY/'replay-41501.json')
    assert all(replay[k]==v for k,v in old(41501)['FR'].items() if k not in ('arm','elapsed_s'))
    for i,s in enumerate(f.SEEDS):
        plan,_,sel = f.plan(d,s); tag = plan['panel']; span = den['pairs'][i]
        assert plan == pre['pairs'][i] and span['seed']==s and span['panel']==tag and span['rows_half_open']==plan['rows']
        assert span['window_arg_bytes']==d[tag+'bytes'][sel].tolist() and span['window_arg_tokens']==d[tag+'mask'][sel].sum(1).tolist()
        assert plan['arg_bytes']==sum(span['window_arg_bytes'])==[1820,1795,1938,1820][i]
        cells = old(s)
        for k,row in cells.items(): check(row,k,plan,cells['ER'])
        for folder,x,y in [(MATCH,'FR','ER'),(CARRY,'FC','FR')]:
            r = load(folder/'results.json'); diffs=[p['delta'] for p in r['pairs']]
            assert diffs[i]==cells[x]['local_arg_bpb']-cells[y]['local_arg_bpb']
            assert r['mean_delta']==sum(diffs)/4 and r['wins']==sum(v<0 for v in diffs) and r['gate']==all(v<0 for v in diffs)
    return d


def worker(seed):
    fd=int(os.environ['SCREEN_LOCK_FD']); assert os.path.samefile(LOCK,f'/proc/self/fd/{fd}')
    fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    src = f.ROOT / f.ARMS['exact'][0]; sys.path.insert(0,str(src))
    import inkling_trunk as T
    assert Path(T.__file__).resolve().parent==src
    body = inspect.getsource(T._ckpt_post)
    hunk = PATCH.read_text().splitlines(keepends=True)[3:]
    before,after = (''.join(l[1:] for l in hunk if l[0] in ' '+sign) for sign in '-+')
    assert body.count(before)==1
    changed=body.replace(before,after)
    assert changed==body.replace('        residual = a_f32\n','        residual = block_residual.float() + a_f32\n',1)
    ns={}; exec(compile(changed,str(PATCH),'exec'),T.__dict__,ns); T._ckpt_post=ns['_ckpt_post']
    row=f.worker('exact',seed,f.CACHE)
    row.update(arm='exact-carry',patch_sha=digest(PATCH),transfer_worker_sha=digest(Path(__file__)))
    plan,_,_=f.plan(f.dataset(f.CACHE),seed); check(row,'EC',plan,old(seed)['ER'])
    f.out(HERE/f'exact-carry-{seed}.json',row)


def run():
    assert f.git('branch','--show-current')==BRANCH and not f.git('diff','HEAD','--',HERE)
    d=audit(); pairs=[]
    with open(LOCK,'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in f.SEEDS:
            cells=old(s); path=HERE/f'exact-carry-{s}.json'; plan,_,_=f.plan(d,s)
            if not path.exists():
                subprocess.run([sys.executable,'-I',__file__,'worker',str(s)],check=True,timeout=1200,pass_fds=(lock.fileno(),),env=dict(os.environ,SCREEN_LOCK_FD=str(lock.fileno())))
            cells['EC']=load(path); check(cells['EC'],'EC',plan,cells['ER'])
            b={k:r['local_arg_bpb'] for k,r in cells.items()}; er,ec,fr,fc=(b[k] for k in ('ER','EC','FR','FC'))
            contrasts=dict(carry_exact=ec-er,carry_fourier=fc-fr,fourier_reset=fr-er,fourier_carry=fc-ec,interaction=(fc-fr)-(ec-er))
            assert math.isclose(contrasts['interaction'],(fc-ec)-(fr-er),abs_tol=1e-14)
            pairs.append(dict(seed=s,arg_bytes=plan['arg_bytes'],arg_tokens=plan['arg_tokens'],bits={k:r['arg_bits'] for k,r in cells.items()},bpb=b,contrasts=contrasts))
    means={k:sum(p['contrasts'][k] for p in pairs)/4 for k in contrasts}
    negative={k:sum(p['contrasts'][k]<0 for p in pairs) for k in contrasts}
    f.out(HERE/'results.json',dict(pairs=pairs,mean_paired=means,negative_pairs=negative))

if __name__=='__main__':
    if sys.argv[1:] == ['run']: run()
    elif sys.argv[1:] == ['audit']: audit()
    elif len(sys.argv)==3 and sys.argv[1]=='worker': worker(int(sys.argv[2]))
    else: sys.exit('choose audit or run')
