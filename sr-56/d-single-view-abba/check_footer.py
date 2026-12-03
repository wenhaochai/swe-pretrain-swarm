"""Roundtrip actual replay JSON and reject missing/corrupted evidence. python -I check_footer.py OUT"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import zlib

root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root/'job')]
from audit_footer import audit
from view_footer import encode

out=Path(sys.argv[1]); rows=json.loads((out/'replay.json').read_text()); summary=json.loads((out/'config.json').read_text())['train_summary']['replay']
e=dict(rows=rows,world=8,hardware='cpu',operator=None,admission=None,width=32)
line=encode(e); info=audit('[replay_summary] '+json.dumps(summary)+'\n'+line)
assert info['ratios_by_order']==summary['ratios_by_order'] and not info['positive_h100_pair']
assert not audit(line)['summary_present'] and len(line)<2000
for text in (line[:-8], line+line, line+'\n'+line, '[replay_summary] '+json.dumps(dict(summary,parity_ok=False))+'\n'+line):
    try: audit(text)
    except (ValueError,zlib.error): pass
    else: raise AssertionError('accepted damaged or contradictory evidence')
# Deliberately synthetic timing and hardware fields, solely for exercising the gate.
f=deepcopy(e); f.update(world=8,hardware='synthetic H100',width=1024,operator=[[d,q,[0,0,0]] for d,q in ((1,1),(2,3),(4,3),(4,1))],admission=[[1,1,v,55,0,0] for v in ('stock','squeeze')]);
for i,r in enumerate(f['rows']): r.update(ms=[999]*3+[10 if i in (0,3) else 5]*8,peak_gib=55)
assert audit(encode(f))['positive_h100_pair']
for key,value in [('operator',None),('world',2),('admission',f['admission'][:1]),('width',512),('hardware','cpu')]:
    assert not audit(encode(dict(f,**{key:value})))['positive_h100_pair']
f['rows'][3]['ms'][-8:]=[4]*8; assert not audit(encode(f))['positive_h100_pair']
print('PASS raw replay roundtrip, conflicting/missing evidence and reverse-order controls; footer bytes',len(line))
