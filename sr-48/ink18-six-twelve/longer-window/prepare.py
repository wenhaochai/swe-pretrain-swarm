"""Generate the 512-token research runner from its registered confirmation parent."""
from pathlib import Path
import sys
src, dst = map(Path, sys.argv[1:]); dst.mkdir()
for f in ('base.sha256','apply.py','model.py.patch','run.sh','summarize.py','run.py'):
    t=(src/f).read_text()
    if f=='run.sh': t=t.replace('confirm-six-twelve.XXXXXXXX','long-six-twelve.XXXXXXXX')
    if f=='run.py':
        for old,new in [
            ('T,D,STEPS=256,96,64','T,D,STEPS=512,96,64'),('==(18,1,6,96,256)','==(18,1,6,96,512)'),
            ('right-aligned 256-token','right-aligned 512-token'),
            ('    for n,(m,opt,_) in arms.items():', '''    short=[]
    for repo,x,q,nb in panel:
        start=max(0,len(x)-256); assert q.min().item()>=start
        short.append((repo,x[start:],q-start,nb))
    for n,(m,opt,_) in arms.items():'''),
            ('live=evaluate(m,opt,panel);opt.sync_avg_to_model', 'live=evaluate(m,opt,panel);live_short=evaluate(m,opt,short);opt.sync_avg_to_model'),
            ("avg=evaluate(m,opt,panel)","avg=evaluate(m,opt,panel);avg_short=evaluate(m,opt,short)"),
            ('*(2*len(panel))','*(4*len(panel))'),('pema=avg,pema_count','pema=avg,live_short=live_short,pema_short=avg_short,pema_count'),
            ('checked_eval_forwards_per_arm=2*len(panel)','checked_eval_forwards_per_arm=4*len(panel)'),
            ('boundaries={','longer_calls=sum(len(x)>256 for _,x,_,_ in panel),boundaries={')]:
            assert t.count(old)==1,old;t=t.replace(old,new)
    if f=='summarize.py':
        t=t.replace("for endpoint in ('pema', 'live'):","for endpoint in ('pema', 'live', 'pema_short', 'live_short'):")
        t=t.replace("    assert r['steps']==64", "    assert r['model']['seq_len']==512 and r['longer_calls']>0 and r['boundaries']=={'nine':[0,9],'six12':[0,6]}\n    assert r['steps']==64")
    (dst/f).write_text(t)
