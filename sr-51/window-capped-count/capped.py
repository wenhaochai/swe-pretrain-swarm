"""Compare capped token counts against the frozen raw-count selector on TRAIN."""
import sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-context512'));import context as C
assert C.sha(Path(C.__file__))=='3e89b11c64305d4c86c04ca6a4908c47ab09d21f5bd0fcd5e17e4acbada63489'
models={4:'bebbc2132e6777722ef348f374c6f75fbcd436649054cf49b948da7130fc4870',5:'05cc440710919a82a9e2152152612c4ea58ac1511b2cd7dcdfc1355193195b7c'}
pairs={4:'66fa8091a342ed74cb9a86c896043c7ced5c3c023206ffdf64a9b54872b5f5ff',5:'f83a60cbdefbb1413ba5c0cca7e3ccd4adf3c14dd1835f301851c227324d9256'}

def prepare(out,ref):
    C.P.prepare(out,Path(C.load(ref/'prior.json')));C.save(out/'reference.json',str(ref));assert C.load(out/'panel.json')==C.load(ref/'panel.json')
    for s in C.R.seeds:
        src=ref/f'{s}-bridge';assert C.sha(src/'model.pt')==models[s] and C.sha(ref/f'pair{s}.json')==pairs[s] and (ref/f'matched{s}').is_file();(out/f'{s}-control').symlink_to(src,target_is_directory=True)
    p=out/'src'/'train.py';t=p.read_text();old='r=cats[start:end];return np.count_nonzero(((r==6)|(r==7))&(tokens[start:end]!=eos)&(tokens[start-1:end-1]!=eos))';new='r=cats[start:end];ids=tokens[start:end];mask=((r==6)|(r==7))&(ids!=eos)&(tokens[start-1:end-1]!=eos)\n        counts=np.unique(ids[mask],return_counts=True)[1];return np.minimum(counts,4).sum()';assert t.count(old)==1;p.write_text(t.replace(old,new))

def pair(out,s):
    C.pair(out,s);ref=Path(C.load(out/'reference.json'));assert C.sha(ref/f'pair{s}.json')==pairs[s];a=np.array(C.load(out/f'pair{s}.json'));b=np.array(C.load(ref/f'pair{s}.json'));assert np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,4],rtol=1e-7,atol=1e-7);(out/f'matched{s}').touch(exist_ok=False)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out,Path(sys.argv[3]).resolve())
    elif cmd in ('work','pair'):
        s=int(sys.argv[3]);assert s in C.R.seeds
        if cmd=='work':C.fit(out,s,'bridge')
        pair(out,s)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in C.R.seeds);C.R.report(out)
    else:raise ValueError(cmd)
