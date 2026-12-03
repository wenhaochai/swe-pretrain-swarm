"""Compare 2*novel+copy versus novel+copy at fixed two-candidate count."""
import ast, shutil, sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'dataref-third-replication'));import repeat as R
S=R.S
old='return np.count_nonzero(((r == 6) | (r == 7)) & (toks[start:end] != eos) & (toks[start-1:end-1] != eos))'
new='valid = (toks[start:end] != eos) & (toks[start-1:end-1] != eos)\n        return 2 * np.count_nonzero((r == 6) & valid) + np.count_nonzero((r == 7) & valid)'

def prepare(out):
    S.prepare(out);assert S.load(R.ref/'panel.json')==S.load(out/'panel.json');src=S.sources['selector'];dst=out/'src';dst.mkdir()
    for n in S.load(S.sources['control'].parent/'source-hashes.json'):shutil.copyfile(src/n,dst/n)
    p=dst/'train.py';text=p.read_text();assert text.count(old)==1;p.write_text(text.replace(old,new));ns={'np':np};fn=next(n for n in ast.parse(p.read_text()).body if getattr(n,'name',None)=='choose_argument_window');exec(compile(ast.Module([fn],[]),str(p),'exec'),ns)
    rng=np.random.default_rng(521);changed=0
    for length in range(33,321):
        lo=3;hi=lo+length;t=32;n=(length-t+15)//16+1;c=rng.integers(4,9,hi);x=rng.integers(0,10,hi)
        for w in range(n):
            ix=(w,(w+n//2)%n);weighted=[];raw=[]
            for i in ix:
                a=min(lo+i*16,hi-t);tags=[c[j] for j in range(a+(8 if i else 1),a+t) if x[j] and x[j-1]];weighted.append(2*tags.count(6)+tags.count(7));raw.append(tags.count(6)+tags.count(7))
            got=ns[fn.name](w,n,lo,hi,t,8,c,x,0);assert got==ix[int(weighted[1]>weighted[0])];changed+=got!=ix[int(raw[1]>raw[0])]
    assert changed;print('synthetic choices changed:',changed,flush=True);S.save(out/'trainer.json',S.sha(p))
    for s in S.seeds:
        d=R.ref/f'{s}-selector';assert S.sha(d/'model.pt')==R.models[s] and S.sha(R.ref/f'pair{s}.json')==R.scores[s];(out/f'{s}-control').symlink_to(d,target_is_directory=True)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in S.seeds and S.sha(out/'src'/'train.py')==S.load(out/'trainer.json');S.sources['control']=S.sources['selector'];S.sources['selector']=out/'src'
        if cmd=='fit':S.fit(out,s,'selector')
        else:
            S.pair(out,s);a=np.asarray(S.load(out/f'pair{s}.json'));b=np.asarray(S.load(R.ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
