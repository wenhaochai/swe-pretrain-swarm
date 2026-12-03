"""Check window-work and aligned-history totals without tokenizer or corpus access."""
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); r=json.loads(p.read_text()); d=r['docs']; L=32768; S=L//2
for name,key in [('run.py','script_sha256'),('plan.json','plan_sha')]:
    assert hashlib.sha256(p.with_name(name).read_bytes()).hexdigest()==r[key]
assert len(d)==12 and sum(z['arg_bytes'] for z in d)==134943 and sum(z['arg_targets'] for z in d)==39800
for z in d:
    for side in ('before','after'):
        v=z[side]; n=v['tokens']; calls=1+max(0,(n-L+S-1)//S)
        assert calls==v['windows'] and n+(calls-1)*S==v['forward_positions']
    delta=z['before']['tokens']-z['after']['tokens']; assert 0<=delta<S and bool(delta)==z['matched'];assert z['earlier']+z['same']+z['later']==z['arg_targets']
    # A compressed target crossing to the preceding window gains a stride minus the prefix saving,
    # or one full stride if the new start is zero. Otherwise a noninitial start loses delta.
    assert z['later']*delta==z['history_lost']; extra=z['history_gained']-(S-delta)*z['earlier']; assert 0<=extra<=z['earlier']*delta and (not delta or extra%delta==0)
for key in ('tokens','windows','forward_positions'):
    a,b=(sum(z[side][key] for z in d) for side in ('before','after'));print(key,a,b,(a-b)/a)
for key in ('arg_targets','earlier','same','later','history_gained','history_lost'): print(key,sum(z[key] for z in d))
