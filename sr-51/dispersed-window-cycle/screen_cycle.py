"""CPU-only ablation in the args8 trainer, with frozen prior controls."""
import hashlib,shutil,sys
from pathlib import Path
here=Path(__file__).resolve().parent;donor=here.parent/'mtp-stratified-ties'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(donor/'study.py')=='02a33c71ad92c03d8c4c3229ba1a35969c33ff1a171ad7f010651b80d746f6cc';sys.path[:0]=[str(here),str(donor)];import study as D,cycle
Q=D.Q

def prepare(out,prior):
    cycle.test();assert sha(prior/'panel.json')=='d7c573bfdf2c666a0e1bc0530603b2a5db970959c591bbc37d425552b42d326b' and Q.load(prior/'fixture.json')=='/tmp/sr51-eb-smoke/data';out.mkdir();src=out/'src';src.mkdir();p=Q.stock/'train.py';assert sha(p)=='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664'
    for f in Q.stock.iterdir():
        if f.is_file() and f!=p:shutil.copyfile(f,src/f.name)
    shutil.copyfile(here/'cycle.py',src/'cycle.py');c=p.read_text();old='w = (int(epoch) + hv) % n_win';assert c.count(old)==1;c=c.replace(old,'from cycle import stride\n            w = (int(epoch)*stride(n_win) + hv) % n_win');compile(c,str(p),'exec');(src/'train.py').write_text(c)
    for name in ('panel.json','fixture.json'):(out/name).symlink_to((prior/name).resolve())
    for s,pins in D.PINS.items():
        ctrl=prior/f'{s}-control';scores=prior/f'pair{s}.json';assert tuple(sha(x) for x in (ctrl/'model.pt',ctrl/'custom_tok.json',ctrl/'config.json',scores))==pins and (ctrl/'done').exists();(out/f'{s}-control').symlink_to(ctrl.resolve());(out/f'old{s}.json').symlink_to(scores.resolve())
    # Exercise the actual stock and candidate bin builders including tail anchoring.
    import ast,heapq,numpy as np
    def extract(text):
        node=next(n for n in ast.parse(text).body if getattr(n,'name',None)=='build_eval_aligned_bins');env=dict(np=np,heapq=heapq);exec(compile(ast.Module(body=[node],type_ignores=[]),'bin','exec'),env);return env[node.name]
    a,b=extract(p.read_text()),extract(c);off=np.array([[0,512],[512,557],[557,1026]]);assert a(off,64,epoch=0)==b(off,64,epoch=0)
    for i,(lo,hi) in enumerate(off):
        n=max(1,(hi-lo-64+31)//32+1);rows=lambda fn:[tuple(fn(off,64,[i],epoch=e)[0][0]) for e in range(n)];x,y=rows(a),rows(b);assert sorted(x)==sorted(y) and (n<=3 or x!=y)
    (out/'verified').touch(exist_ok=False)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    else:
        assert (out/'verified').exists()
        if cmd=='train':Q.train(out,int(sys.argv[3]),'bridge')
        elif cmd=='pair':D.pair(out,int(sys.argv[3]))
        elif cmd=='report':
            assert all((out/f'matched{s}').is_file() for s in D.PINS);Q.report(out)
        else:raise ValueError(cmd)
