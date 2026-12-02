"""Compare actual child scanner decoding to an independent JSON schema oracle."""
import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

src,data=(Path(x).resolve() for x in sys.argv[1:]); here=Path(__file__).resolve().parent
raw=(src/'train.py').read_bytes(); assert hashlib.sha256(raw).hexdigest()=='3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'
sys.path[:0]=[str(src),'/task']; import train

def oracle(rec):
    v=rec.get('resolved'); assert v is None or v in (-1,0,1); value=-1 if v is None else int(v)
    norm=lambda s:str(s or '').replace('\t',' ').replace('\n',' ')
    return value,norm(rec.get('repo_key') or rec.get('repo')),norm(rec.get('instance_id'))

def run(path,lines,expected):
    with gzip.open(path/'sessions.jsonl.gz','wb') as f:f.writelines(lines)
    outcomes=[]; results=[]
    for worker in workers:
        # Path observation only: do not force or alter the branch predicate.
        marker='rows = []\ndef emit_hdr(hdr):'; assert worker.count(marker)==1
        train._META_WORKER_CODE=worker.replace(marker,'with open(out_path+".mode","w") as m: m.write(str(fast_ok))\n'+marker)
        scanner=train.AsyncMetadataScanner(str(path),len(expected));mode=Path(scanner._tmp_path+'.mode')
        ret,_,err=scanner.join(); assert err is None,err
        mode_val=mode.read_text();mode.unlink();ys=list(zip(*ret)); assert len(ys)==len(expected)
        bad=[(int(a[0]),int(b[0])) for a,b in zip(expected,ys) if a[0]!=b[0]]; assert all(a[1:]==b[1:] for a,b in zip(expected,ys))
        outcomes.append(dict(mode='header' if mode_val=='True' else 'json',label_errors=len(bad),unknown_as_success=bad.count((-1,1))));results.append(ret)
    assert outcomes[0]['mode']==outcomes[1]['mode'] and outcomes[1]['label_errors']==0 and outcomes[0]['label_errors']==outcomes[0]['unknown_as_success'];return outcomes,results

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);p=root/'train.py';p.write_bytes(raw);subprocess.run(['git','apply',str(here/'train.patch')],cwd=root,check=True)
    import ast
    def code(s):return next(ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n,ast.Assign) and any(getattr(t,'id','')=='_META_WORKER_CODE' for t in n.targets))
    workers=[code(raw),code(p.read_bytes())];rows=[]
    for name in ('.','extra/a','extra/b2','extra/d1','constructed'):
        if name=='constructed':
            labels=[-1,1,0,0,1,0,1,-1]; recs=[dict(repo_key='r',instance_id='dup' if i<2 else str(i),resolved=v,text='ordinary content '*100) for i,v in enumerate(labels)]; lines=[json.dumps(r).encode()+b'\n' for r in recs]
        else:
            with gzip.open(data/'train'/name/'sessions.jsonl.gz','rb') as f: lines=list(itertools.islice(f,32))
            recs=list(map(json.loads,lines));assert len(recs)==32
        expected=list(map(oracle,recs)); cnt=collections.Counter(str(r.get('resolved')) for r in recs); cases={}
        # Preserve all values when changing field order; use full text, not a mock parser.
        reordered=[json.dumps({'text':r['text'],**{k:v for k,v in r.items() if k!='text'}},ensure_ascii=True).encode()+b'\n' for r in recs]
        for key,stream in [('native',lines),('text_first',reordered),('text_first_no_final_lf',reordered[:-1]+[reordered[-1].rstrip(b'\n')])]:
            outcomes,res=run(root,stream,expected);cases[key]=outcomes
            if key!='native':assert outcomes[0]['mode']=='json'
            if name=='constructed' and key=='text_first_no_final_lf':
                n=len(recs);ends=np.arange(n+1)*512;offs=np.column_stack((ends[:-1],ends[1:]));plans=[train.compute_selection_plan(offs,m,np.arange(n),set(),512,True,.75,.5,.16,.22) for m in res];a,b=plans;assert a[2]['use_res'] and b[2]['use_res'] and b[0][1]>b[0][0] and a[0][0]>a[0][1];delta=dict(changed=int(np.count_nonzero(a[0]!=b[0])),first_pair=[x[0][:2].tolist() for x in plans])
        rows.append(dict(subset=name,records=len(expected),labels=cnt,cases=cases));print('checked',name,file=sys.stderr,flush=True)
    print(json.dumps(dict(rows=rows,constructed_plan=delta),indent=2))
