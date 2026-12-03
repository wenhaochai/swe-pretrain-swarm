"""Validate joint anchors, all active lanes and every shared-state gradient."""
import json
import math
from pathlib import Path
import sys


def check(paths):
    rows=[json.loads(Path(p).read_text()) for p in paths]; assert [r['depth'] for r in rows]==[2,4]
    old=json.loads(Path(__file__).with_name('three_ordered_results.json').read_text())['cases']
    for r in rows:
        n,d,k=r['n'],r['d'],r['depth']; assert (n,d,r['scale'])==(129,1024,1.)
        anchor,=[a['ordered'] for a in old if (a['depth'],a['scale'])==(k,1.)]
        expected=dict(query=d,partial=n*d,**{f'history{i}':n*d for i in range(k)})
        assert r['joint']=={name:anchor[name] for name in expected}; assert [x['lane'] for x in r['lanes']]==[0,1,2]
        for lane in r['lanes']:
            for method in ('ordered','repaired_one'):
                obs=lane[method]; assert expected.keys()==obs.keys()
                for name,v in obs.items():
                    assert v['count']==expected[name] and 0<=v['changed']<=v['count']
                    assert all(math.isfinite(v[k]) and v[k]>=0 for k in ('max_abs','rel_l2'))
                    assert (v['changed']==0)==(v['max_abs']==0)
        assert sum(lane['ordered']['query']['changed'] for lane in r['lanes'])==r['joint']['query']['changed']
    return rows


if __name__=='__main__': print(json.dumps(check(sys.argv[1:]),indent=1))
