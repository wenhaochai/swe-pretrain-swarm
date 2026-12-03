"""Rerun a pinned gate panel with one extra arm (not clipped at one)."""
import sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
pins={'six':('run.py','584a2ca76e28c40f56b23ba0d35870137226567dbc8406739c6d4ba3724914d1','const','z'), 'twelve':('transfer.py','6c9ef7ad72d368183f5cd78e7dfa7536cd76d9652cde1da017747359daefb57f','constant','xx')}
name,h,level,token=pins[sys.argv.pop(1)]; p=root/name; assert hashlib.sha256(p.read_bytes()).hexdigest()==h
source=p.read_text(); arm="('token',gate["+token+"].unsqueeze(-1))"; modes="('raw','full','constant','token')"
for old,new in [(modes,"('raw','full','constant','token','unit_mean')"),(arm,arm+",('unit_mean',(gate["+token+"]/"+level+").unsqueeze(-1))")]:
    assert source.count(old)==1; source=source.replace(old,new)
exec(compile(source,str(p),'exec'),{'__file__':str(p),'__name__':'__main__'})
