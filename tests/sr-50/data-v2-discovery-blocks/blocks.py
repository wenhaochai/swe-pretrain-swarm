"""Replace only which adjacent train/extra lines discovery samples, not its decisions."""
import hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
runtime,out=map(Path,sys.argv[1:]);assert hashlib.sha256((runtime/'extra_stream.py').read_bytes()).hexdigest()=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
sys.path.insert(0,str(runtime));import extra_stream as es
train=Path('/data/train');native=es.auto_discover_subsets(str(train));sample=es._sample_gz_lines

def summary(x):
    return dict(weights=dict(x['weights']),strip_stub=sorted(x['strip_stub']),lang_sorted=sorted(x['lang_sorted']),require={k:x[k] for k in ('require_tool_call','require_res1','require_think')})
res=[];fixed=None;paths=None
for offset in (0,24,48,72):
    sizes={};primary=[]
    def block(path,max_lines):
        p=Path(path)
        if p.parent==train:
            assert max_lines==48;lines=sample(path,max_lines);primary.append(hashlib.sha256(b''.join(lines)).hexdigest());return lines
        assert p.parent.parent==train/'extra' and max_lines==24 and p.parent.name not in sizes
        lines=sample(path,offset+max_lines)[offset:];sizes[p.parent.name]=len(lines);return lines
    with patch.object(es,'_sample_gz_lines',block):x=es.auto_discover_subsets(str(train))
    if offset==0:
        assert x==native;fixed=primary;paths=set(sizes)
    assert len(primary)==1 and primary==fixed and set(sizes)==paths
    a=dict(native['weights']);b=dict(x['weights']);assert sum(a.values()) and sum(b.values());tv=.5*sum(abs(a.get(k,0)/sum(a.values())-b.get(k,0)/sum(b.values())) for k in a.keys()|b.keys())
    res.append(dict(offset=offset,available_lines=sizes,discovery=summary(x),added=sorted(b.keys()-a.keys()),removed=sorted(a.keys()-b.keys()),nominal_weight_tv=tv));print(offset,summary(x),tv,flush=True)
with out.open('x') as f:json.dump(dict(native_block_reproduced=True,primary_fixed=True,blocks=res),f,indent=2);f.write('\n')
