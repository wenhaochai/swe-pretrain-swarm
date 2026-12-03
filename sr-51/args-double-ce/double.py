"""Matched main-loss argument weighting; no changes to the MTP or scoring paths."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-capped-count'));import capped as K
C=K.C
assert C.sha(Path(K.__file__))=='fbd27fc0628bdccec4dc3aa059c0c94efd9ca696e75635dd0c9043768ce77ee8'

def prepare(out,ref):
    C.P.prepare(out,Path(C.load(ref/'prior.json')));C.save(out/'reference.json',str(ref));assert C.load(out/'panel.json')==C.load(ref/'panel.json')
    for s in C.R.seeds:
        src=ref/f'{s}-bridge';assert C.sha(src/'model.pt')==K.models[s] and C.sha(ref/f'pair{s}.json')==K.pairs[s] and (ref/f'matched{s}').is_file();(out/f'{s}-control').symlink_to(src,target_is_directory=True)
    p=out/'src'/'train.py';text=p.read_text()
    for term in ('w6_cur * w_synth_lut','w7_cur * w_copy_lut'):
        assert text.count(term)==1;text=text.replace(term,'2.0 * '+term)
    p.write_text(text)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out,Path(sys.argv[3]).resolve())
    elif cmd in ('fit','pair'):
        s=int(sys.argv[3]);assert s in C.R.seeds
        if cmd=='fit':C.fit(out,s,'bridge')
        else:K.pair(out,s)
    elif cmd=='report':
        assert all((out/f'matched{s}').is_file() for s in C.R.seeds);C.R.report(out)
    else:raise ValueError(cmd)
