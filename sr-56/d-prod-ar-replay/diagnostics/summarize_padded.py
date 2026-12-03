"""Cross-check and summarize the independent D1024 VJP and consumer runs."""
import json
from pathlib import Path
import sys


def summarize(vjp,consumer):
    def read(path): return [json.loads(line) for line in Path(path).read_text().splitlines()]
    vs,cs=read(vjp),read(consumer)
    cases=[(k,s) for k in (0,1,2,4) for s in (0.,.001,1.)]
    for rows in (vs,cs):
        assert [(r['depth'],r['scale']) for r in rows]==cases and all((r['n'],r['d'])==(129,1024) for r in rows)
    for v,c in zip(vs,cs):
        for a in ('original','padded'):
            assert v[a]['out']==c[a]['out'] and v[a]['prob']['count']==129*(v['depth']+1)
            assert set(v[a])=={'prob','rstd','out','query','partial',*(f'history{i}' for i in range(v['depth']))}
        assert v['original']['rstd']==v['padded']['rstd']
    for a in ('original','padded'):
        for name in ('rstd','prob','out','norm','bf16','query','partial','history'):
            stats=[v for r in (cs if name in ('bf16','norm') else vs) for k,v in r[a].items() if k==name or (name=='history' and k.startswith('history'))]
            print(a,name,'nonexact / tensors',sum(s['changed']>0 for s in stats),len(stats),'changed / elements',sum(s['changed'] for s in stats),sum(s['count'] for s in stats),'max rel_L2',max(s['rel_l2'] for s in stats))


if __name__=='__main__': summarize(*sys.argv[1:])
