"""Compare complete budget × placement profiles. Count MACs from observed post replay shapes."""
import json
import sys
from pathlib import Path


def compare(rows):
    by={(tuple(r['budgets']),r['policy']):r for r in rows}
    budgets=((1.,1.),(.75,.875))
    assert len(rows)==len(by)==4 and set(by)=={(b,p) for b in budgets for p in ('pre+post','boundary')}
    assert len({r['output_gradient_digest'] for r in rows})==1
    out=[]; post='phase:replay:post'
    for b in budgets:
        a,c=(by[b,p] for p in ('pre+post','boundary'))
        for key in ('matrix_calls','replay_shapes','entries'):
            other=lambda r:{k:v for k,v in r[key].items() if not k.startswith(post)}
            assert other(a)==other(c),key
        for r in (a,c):
            n=macs=0
            for key,count in r['replay_shapes'].items():
                tag,op,shape=key.split(' ',2)
                if tag!=post: continue
                assert op=='aten::mm' and count>0
                (m,k),(kk,v)=json.loads(shape); assert k==kk
                n+=count; macs+=count*m*k*v
            assert (n,macs)==(r['matrix_calls'][post],r['post_replay_macs'])
            assert r['total']==sum(r['matrix_calls'].values())
        assert a['total']-c['total']==a['matrix_calls'][post]-c['matrix_calls'][post]
        out.append(dict(budgets=b,total=[a['total'],c['total']],post_calls=[r['matrix_calls'][post] for r in (a,c)],post_macs=[r['post_replay_macs'] for r in (a,c)]))
    return out


if __name__=='__main__':
    print(json.dumps(compare(list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))),indent=2))
