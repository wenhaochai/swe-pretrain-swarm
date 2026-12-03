"""Audit public collector metadata, not dev text. Pin the snapshot in the output."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def git(*args,data=None):return subprocess.check_output(['git',*args],input=data)

def main(rev):
    recipe=HERE.parent/'data-ref-v1-15m/recipe';py={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in recipe.glob('*.py')};assert len(py)==14
    tip=git('rev-parse','--verify',rev+'^{commit}').decode().strip();blobs=git('ls-tree','-r',tip,'--','auto').decode().splitlines();oids=[l.split()[2] for l in blobs if l.split('\t')[1].endswith('.json')];buf=git('cat-file','--batch',data=('\n'.join(oids)+'\n').encode());pos=0;counts=Counter();rows=[]
    for oid in oids:
        end=buf.index(b'\n',pos);obj,typ,n=buf[pos:end].decode().split();assert obj==oid and typ=='blob';start=end+1;pos=start+int(n)+1;v=json.loads(buf[start:pos-1]);counts['records']+=1
        f=v.get('files_sha256') or {};src={k:h for k,h in f.items() if k.endswith('.py')}
        if not src:counts['missing_python_hashes']+=1;continue
        if src!=py:counts['different_python']+=1;continue
        counts['exact_python']+=1;x=v['numbers'];valid=bool(x.get('ok') and not x.get('over_budget') and not x.get('error') and all(x.get(k) for k in ('roundtrip_check','offsets_check','causal_check','stateless_check')) and x.get('dev_bpb_tool_args') is not None);b900=x.get('budget_declared') and x.get('budget_seconds')==900
        counts['exact_valid']+=int(valid);counts['exact_declared_900']+=int(bool(b900));counts['exact_valid_declared_900']+=int(valid and bool(b900));sc=x.get('score_seconds');rows.append(dict(id=v['id'],agent=v['agent'],valid=valid,declared_900=bool(b900),seconds=x.get('total_seconds'),score_seconds=sc,headroom_vs_65s=65-sc if valid and sc is not None else None,ranked_bpb=x.get('dev_bpb_tool_args'),other_files=sorted(set(f)-set(py))))
    assert pos==len(buf) and counts['records']==counts['missing_python_hashes']+counts['different_python']+counts['exact_python'] and any(r['id']=='nanotb/381' for r in rows)
    print(json.dumps(dict(snapshot=tip,counts=counts,matches=rows,scope='Public collector hashes only. Exact Python set does not guarantee identical auxiliary files, run settings or effective train time. Score-only headroom is not total budget slack.'),indent=2))

if __name__=='__main__':main(sys.argv[1])
