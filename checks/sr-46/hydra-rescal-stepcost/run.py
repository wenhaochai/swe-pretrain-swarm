"""Replay two pinned age46 trajectories with late, inference-only readouts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
AGE = Path('/workspace/hydra-rescal-age46')
PARENT = Path('/workspace/hydra-rescal46')
SEEDS = (46211, 46212)
STEPS = (240, 248, 252, 256)
PINS = {'run.py': '01cc94adccde0022915b9c38de9eb5c71c4b437fb934e3a0b12c9c0cc0f2bac3',
        'check.py': 'b195f67f683b873b4434dcc77cff6c71cd98f91ceaa6324f69c97c583839de65',
        'seed46211.json': '5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff',
        'seed46212.json': 'e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08'}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def worker(out, seed, cpu):
    os.sched_setaffinity(0, {cpu})
    # Reuse the pinned parent panel, optimizer loop, refit, and paired scoring literally.
    src = (AGE/'run.py').read_text()
    edits = [('checkpoints=[32,96,256]', 'checkpoints=[240,248,252,256]'),
             ("('raw','matched_prior','early','refit')", "('raw','refit')"),
             ('(0.,prior,frozen,bias)', '(0.,bias)')]
    for old,new in edits:
        assert src.count(old)==1
        src = src.replace(old,new)
    sys.argv = [__file__, str(out), str(seed)]
    exec(compile(src, str(AGE/'run.py'), 'exec'), {'__file__': __file__})

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    assert {k:sha(AGE/k) for k in PINS} == PINS
    if len(sys.argv)==5 and sys.argv[1]=='--worker':
        return worker(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    out = Path(sys.argv[1]) if len(sys.argv)==2 else ROOT/'aggregate.json'
    assert len(sys.argv)<=2 and not out.exists(), 'use a fresh output path'
    subprocess.run([sys.executable,'-IB', AGE/'check.py', PARENT/'result.json'], check=True, stdout=subprocess.DEVNULL)
    result = dict(age_sha256=PINS, source_sha256=sha(ROOT/'run.py'), seeds={})
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp)/f'{s}.json' for s in SEEDS]
        workers = [subprocess.Popen([sys.executable,'-IB',__file__,'--worker',p,str(s),str(cpu)]) for p,s,cpu in zip(paths,SEEDS,(25,29))]
        status = [w.wait() for w in workers]
        for p,s in zip(paths,SEEDS):
            if not p.exists(): continue
            a=json.loads(p.read_bytes()); old=json.loads((AGE/p.name.replace(str(s),f'seed{s}')).read_bytes()); base=old['runs']['256']['raw']
            # Keep only completed readouts, even if a bounded worker stopped early.
            runs=a['runs']; comparisons={}
            for step,cell in runs.items():
                comparisons[step]={}
                for kind,values in cell.items():
                    entry={}; comparisons[step][kind]=entry
                    for bucket,n in [('arg_bits',sum(old['per_repo_bytes'])),('other_bits',sum(old['other_tokens']))]:
                        d=[x-y for x,y in zip(values[bucket],base[bucket])]; entry[bucket]=dict(delta_bits=d, delta_rate=sum(d)/n, wins=sum(x<0 for x in d))
            result['seeds'][str(s)]=dict(checkpoints=runs,vs_archive_raw256=comparisons,other_tokens=old['other_tokens'],arg_bytes=old['per_repo_bytes'],seconds=a.get('seconds'))
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        assert status==[0,0], status

if __name__=='__main__': main()
