"""Recover exact CPU-independent work counts after the multirepeat timer was stopped.
Nested suffixes imply the union of token support is exactly the support at the shortest used order.
"""
from pathlib import Path
import hashlib,json,runpy
import numpy as np
root=Path(__file__).resolve().parent;prev=Path('/workspace/hydra-histread46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(prev/'bench.py')=='167320bdea93f3e854ee30bc1921977566f3241d1d6fa95e2299a073cb170966'
ns={'__file__':__file__};exec((prev/'bench.py').read_text().split('\nP=runpy.')[0],ns);rows,eos=ns['rows'],ns['eos'];ev=runpy.run_path(str(root/'events.py'));ref=json.loads((prev/'bench.json').read_bytes());result=[]
for row,control in zip(rows,ref['rows'],strict=True):
    per=[]
    for k,end,p,cls,den,start,size in ev['classes'](row,eos):
        take=end[den[end]+1<size[cls[end]]];key=(cls[take]<<16)|row[take+1]; _,idx=np.unique(key,return_index=True); first=take[idx]; per.append(int(np.sum(size[cls[first]]-den[first]-1)))
    assert per[0]==control[1] and all(a>=b for a,b in zip(per,per[1:]));result.append(per)
(root/'work.json').write_text(json.dumps(dict(rows=result,positions=sum(map(len,rows)),source_sha=sha(Path(__file__)),events_sha=sha(root/'events.py')),indent=2)+'\n');tot=np.asarray(result).sum(0);print('Distinct support per order 1/2/4/8',tot.tolist(),'all-order contributions',tot.sum(),'no1 contributions',tot[1:].sum(),'distinct reduction',1-tot[1]/tot[0])
