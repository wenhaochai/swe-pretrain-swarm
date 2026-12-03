"""Check oracle-base bounds and show how much comes from incorrect supported copies."""
from pathlib import Path
import hashlib,json,math
root=Path(__file__).resolve().parent; prior=Path('/workspace/hydra-no1long46');res=json.loads((root/'floor.json').read_bytes()); ref=json.loads((prior/'aggregate.json').read_bytes()); assert len(res['docs'])==24
for path,key in ((root/'run.py','source_sha'),(prior/'model.py','model_sha')):assert hashlib.sha256(path.read_bytes()).hexdigest()==res[key]
for j,b in enumerate(('arg','other')):
    for k,name in enumerate(('full','no1')):
        den=0;zero=pos=loss=0.; over=0
        for d in res['docs']:
            den+=d['den'][j]; z,p,l=d['bits'][j][k]; assert z>=0 and p>=0 and math.isfinite(l) and z+p<=l+1e-6;zero+=z;pos+=p;loss+=l;over+=(z+p)>.1*d['den'][j]
        r=ref[b];assert den==r['denominator'] and abs(zero-r['floor'][name]['bits'])<1e-6 and abs(loss-r['bits'][name])<1e-6
        print(b,name,'den',den,'unsupported/supported/total floors',*(f'{v/den:.9f}' for v in (zero,pos,zero+pos)), 'actual unigram-backed',f'{loss/den:.9f}',(f'sessions strictly above .100 floor {over}/24' if j==0 else ''))
