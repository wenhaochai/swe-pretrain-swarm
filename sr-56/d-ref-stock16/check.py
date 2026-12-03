"""Synthetic evidence tests; neither an H100 timing nor an official score."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import arm,compare,SHAPES,MARK,DIGEST


def archives(paths):
    sources=[]
    for t,p in zip((16,4),paths,strict=True):
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==DIGEST[t]
        with tarfile.open(p,'r:gz') as tf:
            ms=tf.getmembers(); assert len(ms)==len(set(m.name for m in ms))==16 and all(m.isfile() for m in ms)
            sources.append({m.name:tf.extractfile(m).read() for m in ms})
    a,b=sources; key='inkling_attnres.py'; assert a.keys()==b.keys() and [k for k in a if a[k]!=b[k]]==[key]
    assert a[key].count(b'\nBWD_TILES = 16\n')==1 and a[key].replace(b'\nBWD_TILES = 16\n',b'\nBWD_TILES = 4\n')==b[key]


def fixture(t):
    end=0; rows=[]
    for i,(b,l) in enumerate(SHAPES,1):
        steps=473+i; sec=.56789321+.002*i+.001*t; end+=steps*sec
        rows.append(dict(B=b,T=l,stage=i,steps=steps,step_s=round(sec,5),end_s=round(end,2),tokens_per_s=round(b*l/sec)))
    f=dict(world=8,tiles=t,device='H100 synthetic',operator=dict(output_abs=0,state_grad_abs=0,query_rel_l2=1e-7),stages=[rows]); n={k:True for k in ('ok','roundtrip_check','causal_check','offsets_check','stateless_check')}
    return f,dict(source=dict(digest='sha256:'+DIGEST[t]),numbers=dict(n,total_seconds=end+45,dev_bpb_tool_args=2.,steps=sum(r['steps'] for r in rows)))


def rejected(fn):
    try: fn()
    except ValueError: return
    raise AssertionError('invalid evidence accepted')


def test():
    fs=[]
    for t in (16,4):
        f,r=fixture(t); line=MARK+json.dumps(f); fs.append(arm(line,r,t))
        for txt in ('',line+'\n'+line,line[:-1]): rejected(lambda:arm(txt,r,t))
        for path,value in [(('world',),4),(('tiles',),1),(('operator','output_abs'),float('nan')),(('operator','query_rel_l2'),.001),
                           (('stages',0,0,'T'),32768),(('stages',0,2,'tokens_per_s'),1),(('stages',0,1,'end_s'),2),
                           (('stages',0,0,'steps'),False),(('stages',0,1,'stage'),3),(('stages',0),[])]:
            bad=copy.deepcopy(f); x=bad
            for k in path[:-1]: x=x[k]
            x[path[-1]]=value; rejected(lambda:arm(MARK+json.dumps(bad),r,t))
        for key,value in [('steps',1),('causal_check',False),('dev_bpb_tool_args',float('inf'))]:
            bad=copy.deepcopy(r); bad['numbers'][key]=value; rejected(lambda:arm(line,bad,t))
        bad=copy.deepcopy(r); bad['source']['digest']='incorrect'; rejected(lambda:arm(line,bad,t))
    assert len(compare(*fs))==3 and all(row['global_tokens']==262144 for row in compare(*fs))
    fs[0]['device']+=' different'; rejected(lambda:compare(*fs))


if __name__=='__main__':
    archives(sys.argv[1:]); test(); print('archive isolation and synthetic stage comparison passed')
