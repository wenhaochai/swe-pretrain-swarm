"""Repeat the three-vs-two screen on the first reference panel, unchanged rule."""
import shutil,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'dataref-three-windows'));import third as T
S=T.S;ref=Path('/tmp/sr51-ref-window-quality-v1');models={8:'378800f53a6f736e34a8c6b59448b9ef91af0cd71909eaf949c9bf9a49bb3ebe',9:'ef0a1446a20f16b80f029aa51ee5f4e50fc4092c5dca576ebf4ff453ece53f6e'};scores={8:'6b04ec9f7ec5e554812477a6bff4c1cf11c54f0c831533301c8c8018fac51b69',9:'bc0a66f63b36356478eb440f379ab4ee56b627a2f1d09ae7c8bce5a8a25dcce6'};trainer='71c2f7ce2dd996dbfa54c016da8becae0c8523693137212421b05ef8d770e234'
assert S.sha(Path(T.__file__))=='5f1aec4f10be4dcf2dc5ac21b9fe1f0f87854a27a1608ad29b8181337979d085'

def prepare(out):
    S.prepare(out);assert S.load(ref/'panel.json')==S.load(out/'panel.json');src=S.sources['selector'];dst=out/'src';dst.mkdir()
    for n in S.load(S.sources['control'].parent/'source-hashes.json'):shutil.copyfile(src/n,dst/n)
    p=dst/'train.py';text=p.read_text();assert text.count(T.old)==1;p.write_text(text.replace(T.old,T.new));assert S.sha(p)==trainer
    for s in S.seeds:
        d=ref/f'{s}-selector';assert S.sha(d/'model.pt')==models[s] and S.sha(ref/f'pair{s}.json')==scores[s];(out/f'{s}-control').symlink_to(d,target_is_directory=True)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in S.seeds and S.sha(out/'src'/'train.py')==trainer;S.sources['control']=S.sources['selector'];S.sources['selector']=out/'src'
        if cmd=='fit':S.fit(out,s,'selector')
        else:
            S.pair(out,s);a=np.array(S.load(out/f'pair{s}.json'));b=np.array(S.load(ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').exists() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
