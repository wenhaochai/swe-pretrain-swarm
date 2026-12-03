"""Check order-specific ratios and rejection gates with synthetic evidence."""
import copy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench_forward import audit,arms,settings,warm,samples


def run():
    hashes=dict(stock='a'*64,guarded='b'*64)
    rows=[dict(partial=p,mode=m,exact_elements=32768*1024,blocks=[dict(tag=tag,ms=[ms]*samples) for tag,ms in zip(arms,(6.,2.,3.,15.),strict=True)]) for p,m in settings]
    r=dict(kind='h100-ar-forward-v1',sources=hashes.copy(),device='H100 synthetic',capability=[9,0],n=32768,d=1024,depth=6,queries=1,samples=samples,warm=warm,rows=rows)
    assert [x['stock_over_guarded'] for x in audit(r,hashes)]==[[3.,5.]]*4
    for path,v in [(('kind',),'replay-no-timing'),(('sources','guarded'),'bad'),(('rows',0,'mode'),'inference'),(('rows',1,'blocks',0,'tag'),'guarded'),(('rows',1,'blocks',0,'ms',1),True),(('rows',0,'blocks',3,'ms',3),float('nan')),(('rows',2,'partial'),'bfloat16'),(('rows',3,'exact_elements'),3),(('capability',),[8,0])]:
        bad=copy.deepcopy(r);node=bad
        for k in path[:-1]:node=node[k]
        node[path[-1]]=v
        try:audit(bad,hashes)
        except (AssertionError,ValueError):pass
        else:raise AssertionError(path)
    print('synthetic separate ratios and nine rejection checks passed')


if __name__=='__main__':run()
