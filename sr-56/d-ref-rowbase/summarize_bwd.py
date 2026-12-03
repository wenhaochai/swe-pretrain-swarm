"""Describe the paired static SM90 instruction mix, without treating it as elapsed time."""
from collections import Counter
import json
from pathlib import Path
import sys


def compare(rows):
    assert len(rows)==len({(r['depth'],r['nq'],r['partial']) for r in rows})==15 and sum(r['calls'] for r in rows)==36
    here=Path(__file__).resolve().parent
    previous={(r['depth'],r['nq'],r['partial']):r for r in json.loads((here/'resources.json').read_text()) if r['stage']=='bwd'}
    assert len(previous)==5
    counts=Counter(); delta=Counter(); changes=[]
    for r in rows:
        a,b=r['stock'],r['bounded']; c=r['calls']; sa,sb=a['opcodes'],b['opcodes']
        assert sum(sa.values())==a['instructions'] and sum(sb.values())==b['instructions']
        for k in sa.keys()|sb.keys(): delta[k]+=c*(sb.get(k,0)-sa.get(k,0))
        old=previous.pop((r['depth'],r['nq'],r['partial']),None)
        if old:
            assert all(r[k]['sass_sha256']==old[k]['sass_sha256'] for k in ('stock','bounded'))
        nonpad=b['instructions']-sb.get('NOP',0)-a['instructions']+sa.get('NOP',0)
        regs=b['registers']-a['registers']
        counts.update({'nonpad_'+('less' if nonpad<0 else 'more' if nonpad>0 else 'equal'):1,
                       'regs_'+('less' if regs<0 else 'more' if regs>0 else 'equal'):1,
                       'changed_shared':int(a['shared']!=b['shared']),'with_candidate_stack_or_spill':int(any(b['stack_spill']))})
        changes.append(dict(depth=r['depth'],nq=r['nq'],partial=r['partial'],calls=c,delta_non_nop=nonpad,delta_regs=regs))
    assert not previous
    return dict(count_signatures=dict(counts),rows=changes,call_weighted_static_opcode_deltas={k:v for k,v in sorted(delta.items()) if v})


if __name__=='__main__':print(json.dumps(compare([json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]),indent=2))
