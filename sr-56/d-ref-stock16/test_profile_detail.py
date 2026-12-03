"""Exercise rounded profiler observations separately from full-stage means."""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check import fixture,rejected
from compare import MARK
from profile_detail import keys,report,snapshots


def lines(f,t):
    result=[]
    for s in f['stages'][0]:
        if s['steps']<25:continue
        vals=[20.,6.,float(t)+17.,7.];vals.append(sum(vals)+.01)
        result.append('[rank0] [prof_cuda_events m0 stage=S{} T={} B={}] '.format(s['stage'],s['T'],s['B'])+' '.join(f'{k}={v:.2f}ms' for k,v in zip(keys,vals,strict=True)))
    return result


def run():
    f16,r16=fixture(16);f4,r4=fixture(4);l=lines(f16,16)
    serialize=lambda ls,f:'\n'.join([*ls,MARK+json.dumps(f)])
    out=report(serialize(l,f16),r16,serialize(lines(f4,4),f4),r4)
    assert len(out)==3 and all(abs(row['step25_stock_minus_short_ms']['bwd']-12.)<1e-8 and row['stock_over_short']>1 for row in out)
    malformed=[l[:2],l+[l[-1]],l[::-1]]
    for old,new in [('B=16','B=8'),('m0','m1'),('66.01ms','77.01ms'),('33.00ms','nanms')]:
        assert old in l[0];malformed.append([l[0].replace(old,new),*l[1:]])
    for bad in malformed:rejected(lambda:snapshots('\n'.join(bad),f16))
    short=copy.deepcopy(f4);short['stages'][0][1]['steps']=24;assert set(snapshots('\n'.join(lines(short,4)),short))=={1,3}
    bad=copy.deepcopy(r16);bad['source']['digest']='wrong';rejected(lambda:report(serialize(l,f16),bad,serialize(lines(f4,4),f4),r4))
    print('synthetic component delta, short-stage omission and eight rejection checks passed')


if __name__=='__main__':run()
