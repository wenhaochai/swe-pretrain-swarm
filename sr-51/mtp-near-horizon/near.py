"""Fixed-weight near-horizon MTP comparison, evaluated on held TRAIN only."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-capped-count'));import capped as K
C=K.C
assert C.sha(Path(K.__file__))=='fbd27fc0628bdccec4dc3aa059c0c94efd9ca696e75635dd0c9043768ce77ee8'

def prepare(out,ref):
    C.P.prepare(out,Path(C.load(ref/'prior.json')));C.save(out/'reference.json',str(ref));assert C.load(out/'panel.json')==C.load(ref/'panel.json')
    for s in C.R.seeds:
        src=ref/f'{s}-bridge';assert C.sha(src/'model.pt')==K.models[s] and C.sha(ref/f'pair{s}.json')==K.pairs[s] and (ref/f'matched{s}').is_file();(out/f'{s}-control').symlink_to(src,target_is_directory=True)
    # Change only the two MTP defaults; C.fit enables the unchanged raw selector.
    p=out/'src'/'train.py';text=p.read_text()
    for flag,old,new in [('mtp2_weight','0.12','0.18'),('mtp3_weight','0.06','0.0')]:
        line=f'ap.add_argument("--{flag}", type=float, default={old})';assert text.count(line)==1;text=text.replace(line,line.replace('default='+old,'default='+new))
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
