import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent; p=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r=json.loads((root/'results.json').read_bytes());ref=json.loads(p.read_bytes());assert r['source_sha']==sha(root/'run.py') and r['reference_sha']==sha(p) and r['seconds']>0 and r['fit']==ref['fit'] and r['check']==ref['check']
den=r['check']['counts']['total'];assert (den['arg_bytes'],den['nonarg_tokens'])==(5743,7466)
for name,cell in r['models'].items():
    for field,key in [('raw','raw'),('argument','own')]:assert max(abs(x-y) for x,y in zip(cell[field],ref['models'][name]['bits'][key]))<1e-7
    for k,(a,b) in cell.items():assert all(math.isfinite(q) and q>0 for q in (a,b));print(name,k,a/5743,b/7466,(a-cell['raw'][0])/5743,(b-cell['raw'][1])/7466)
