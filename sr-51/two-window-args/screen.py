"""Controlled two-window experiment; no dispersed epoch stride or MTP change."""
import hashlib,shutil,sys
from pathlib import Path
here=Path(__file__).resolve().parent;donor=here.parent/'mtp-stratified-ties'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(donor/'study.py')=='02a33c71ad92c03d8c4c3229ba1a35969c33ff1a171ad7f010651b80d746f6cc';sys.path[:0]=[str(here),str(donor)];import study as D,pick
Q=D.Q

def prepare(out,prior):
    pick.test();assert sha(prior/'panel.json')=='d7c573bfdf2c666a0e1bc0530603b2a5db970959c591bbc37d425552b42d326b' and Q.load(prior/'fixture.json')=='/tmp/sr51-eb-smoke/data';out.mkdir();src=out/'src';src.mkdir();p=Q.stock/'train.py';assert sha(p)=='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664'
    for f in Q.stock.iterdir():
        if f.is_file() and f!=p:shutil.copyfile(f,src/f.name)
    shutil.copyfile(here/'pick.py',src/'pick.py');text=p.read_text()
    for old,new,k in [('    ctx_warmup: int = 8192,','    ctx_warmup: int = 8192,\n    choice=None,',1),('            if w == 0:', '''            if choice is not None:
                from pick import choose
                stock_w = w
                w = choose(w,n_win,slo,shi,T,warm,*choice)
                print(f'[window] epoch={epoch} changed={int(w!=stock_w)}',flush=True)
            if w == 0:''',1),('    layer_windows=None,\n):\n    keep_mask','    layer_windows=None, choice=None,\n):\n    keep_mask',1),('sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,','sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, choice=choice,',2),('                layer_windows=logical_windows,','                layer_windows=logical_windows, choice=(cats_mmap,toks,ctok.eos_id),',1)]:
        assert text.count(old)==k;text=text.replace(old,new)
    compile(text,'train.py','exec');(src/'train.py').write_text(text)
    for name in ('panel.json','fixture.json'):(out/name).symlink_to((prior/name).resolve())
    for s,pins in D.PINS.items():
        ctrl=prior/f'{s}-control';scores=prior/f'pair{s}.json';assert tuple(sha(x) for x in (ctrl/'model.pt',ctrl/'custom_tok.json',ctrl/'config.json',scores))==pins and (ctrl/'done').exists();(out/f'{s}-control').symlink_to(ctrl.resolve());(out/f'old{s}.json').symlink_to(scores.resolve())
    (out/'verified').touch(exist_ok=False)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    else:
        assert (out/'verified').exists()
        if cmd=='train':Q.train(out,int(sys.argv[3]),'bridge')
        elif cmd=='pair':D.pair(out,int(sys.argv[3]))
        elif cmd=='report':
            assert all((out/f'matched{s}').exists() for s in D.PINS);Q.report(out)
        else:raise ValueError(cmd)
