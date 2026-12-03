"""TRAIN-only nested third choice versus the frozen two-choice baseline."""
import ast,shutil,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'dataref-window-transfer'));import study as S
assert S.sha(Path(S.__file__))=='fe542d90a8a8a8a66a370bd6cc795e9f1b8b4e609d75d9cb3af02c5da892474a'
ref=Path('/tmp/sr51-dataref-newpanel-v1');models={8:'e21177c7230e688c660d55a10a8dd65c9c3c98b22ee7c8e6956f77400cdcff15',9:'0a5a5fa1aa906cf9567c31e8b51851e657424a9f38ea7780f1e7b0ccb1a711bc'};scores={8:'7a7bd3c88aff8cccafdec2bcd34490efa47f74316de3f6bdbcba0f48a61db3db',9:'905835a8d358b3104857dd02e108c50e4bf9ec6e98c013883b44a94fbe4cb8d5'}
old='    return alt if value(alt) > value(w) else w';new='''    winner, best = w, value(w)
    candidates = (alt, (w + (3 * n_win) // 4) % n_win)
    for j, index in enumerate(candidates):
        if index == w or (j and index == alt):
            continue
        score = value(index)
        if score > best:
            winner, best = index, score
    return winner'''

def validate(t):
    fn=next(n for n in ast.parse(t).body if getattr(n,'name',None)=='choose_argument_window');scope={'np':np};exec(compile(ast.Module([fn],[]),'<selector>','exec'),scope);choose=scope[fn.name];rng=np.random.default_rng(700);changed=0
    for length in range(33,601,3):
        T=32;warm=8;s=7;e=s+length;n=(length-T+15)//16+1;cats=rng.integers(0,9,e);ids=rng.integers(0,11,e)
        for w in range(n):
            choices=[w,(w+n//2)%n,(w+(3*n)//4)%n];values=[]
            for i in choices:
                lo=s if i==0 else e-T if i==n-1 else s+i*16
                values.append(sum(cats[k] in (6,7) and ids[k]!=0 and ids[k-1]!=0 for k in range(lo+max(1,warm if i else 0),lo+T)))
            got=choose(w,n,s,e,T,warm,cats,ids,0);assert got==choices[np.argmax(values)];changed+=int(values[2]>max(values[:2]))
    assert changed;print('strict third-choice synthetic wins:',changed,flush=True)

def prepare(out):
    out.mkdir();S.prepare(out/'parent-check');assert S.sha(ref/'panel.json')=='1b0d95c358deffa21785a9a2d6cea4fa065b6908e99f82f6f9f53516fdfe6619' and S.sha(ref/'provenance.json')=='299dde7cafe6ebfd4f745c0d4002ebec8e82b500111a852626e0c55d55da064f';assert all(S.sha(ref/'data'/'train'/n)==h for n,h in S.load(ref/'provenance.json')['files'].items());S.save(out/'panel.json',S.load(ref/'panel.json'));src=S.sources['selector'];dst=out/'src';dst.mkdir()
    for n in S.load(S.sources['control'].parent/'source-hashes.json'):shutil.copyfile(src/n,dst/n)
    p=dst/'train.py';t=p.read_text();assert t.count(old)==1;p.write_text(t.replace(old,new));validate(p.read_text());S.save(out/'trainer.json',S.sha(p))
    for s in S.seeds:
        base=ref/f'{s}-selector';assert S.sha(base/'model.pt')==models[s] and S.sha(ref/f'pair{s}.json')==scores[s];(out/f'{s}-control').symlink_to(base,target_is_directory=True)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in S.seeds;S.data=ref/'data';S.sources['control']=S.sources['selector'];S.sources['selector']=out/'src';assert S.sha(out/'src'/'train.py')==S.load(out/'trainer.json')
        if cmd=='fit':S.fit(out,s,'selector')
        else:
            S.pair(out,s);a=np.array(S.load(out/f'pair{s}.json'));b=np.array(S.load(ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
