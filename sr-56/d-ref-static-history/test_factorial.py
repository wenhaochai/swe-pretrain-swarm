"""Exercise the result reader without pretending to measure a device."""
import copy
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench_factorial as b


def run():
    with tempfile.TemporaryDirectory() as t:h=b.hashes(b.getmods(Path(t)))
    costs=dict(stock=12.,row=6.,history=4.,both=2.)
    rows=[dict(partial=dt,exact_elements=8*32768*1024+1024,sequences=[[dict(arm=a,ms=[costs[a]]*b.samples) for a in o] for o in b.orders]) for dt in ('bfloat16','float32')]
    r=dict(kind='h100-factorial-v1',device='H100 synthetic',capability=[9,0],n=32768,d=1024,tiles=16,warm=b.warm,samples=b.samples,sources=h,rows=rows)
    got=b.audit(r,h);assert all(len(v)==4 and all(x==dict(row_over_both=3.,stock_over_history=3.,stock_over_both=6.) for x in v) for v in got.values())
    for path,v in [(('kind',),'replay-no-timing'),(('sources','row'),'wrong'),(('rows',0,'partial'),'float32'),(('rows',0,'exact_elements'),1),(('rows',1,'sequences'),[]),(('rows',1,'sequences',2,1,'arm'),'wrong'),(('rows',0,'sequences',3,2,'ms',0),float('nan')),(('tiles',),4)]:
        bad=copy.deepcopy(r);z=bad
        for k in path[:-1]:z=z[k]
        z[path[-1]]=v
        try:b.audit(bad,h)
        except (ValueError,AssertionError):pass
        else:raise AssertionError('bad evidence accepted: '+str(path))
    print('synthetic ratio check and eight negative cases passed')


if __name__=='__main__':run()
