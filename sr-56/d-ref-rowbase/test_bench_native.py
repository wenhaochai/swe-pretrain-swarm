"""Synthetic evidence-format checks only; never records a synthetic result as native evidence."""
import copy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench_native as b


def run():
    rows,sha=b.signatures();n,d=32768,1024;rs=[]
    for depth,nq,pdt,calls in rows:
        blocks=[dict(tag=t,ms=[m]*b.samples) for t,m in zip(b.order,(2.,1.,3.,4.5),strict=True)]
        rs.append(dict(signature=[depth,nq,pdt,calls],exact_elements=(nq+1+depth)*n*d+nq*d,blocks=blocks))
    report=dict(kind='native-h100-ar-backward-v1',inventory=sha,device='H100 synthetic fixture',capability=[9,0],n=n,d=d,tiles=16,warm=b.warm,samples=b.samples,rows=rs)
    assert b.audit(report)==[[2.,1.5]]*15
    for path,v in [(('kind',),'interpreter-replay-no-timing'),(('device',),'cpu'),(('n',),16384),(('tiles',),4),
                   (('rows',0,'exact_elements'),0),(('rows',0,'signature',2),'bad'),(('rows',0,'blocks',1,'tag'),'stock'),
                   (('rows',0,'blocks',2,'ms',3),float('nan')),(('rows',0,'blocks',0,'ms'),[1.]),(('rows',),rs[:-1])]:
        bad=copy.deepcopy(report);x=bad
        for k in path[:-1]:x=x[k]
        x[path[-1]]=v
        try:b.audit(bad)
        except (AssertionError,ValueError):pass
        else:raise AssertionError(f'unexpectedly accepted {path}')
    print('passed: paired order ratios, all signatures, and 10 rejection cases (synthetic only)')


if __name__=='__main__':run()
