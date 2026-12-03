"""Find official records matching the frozen v2 source without opening any submission archive."""
import hashlib
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent


def search(index,root):
    expected=dict(line.split()[::-1] for line in (here/'base.sha256').read_text().splitlines())
    live={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (*root.glob('*.py'),root/'budget.json')}
    if live!=expected:raise ValueError('mounted reference changed')
    ignored={'README.md','attempt.json'};rows=[];nearest=None;valid=0;seen=0
    for line in index.open():
        v=json.loads(line);seen+=1;n=v.get('numbers') or {};fs=v.get('files_sha256') or {}
        delta=sorted(k for k in (expected.keys()|fs.keys())-ignored if expected.get(k)!=fs.get(k))
        ok=n.get('ok') is True and n.get('dev_bpb_tool_args') is not None
        if ok:
            valid+=1;nearest=min(len(delta),nearest) if nearest is not None else len(delta)
        rows.append((delta,ok,v,n))
    def compact(delta,v,n):return dict(id=v['id'],branch=v.get('branch'),different=delta,steps=n.get('steps'),argument_bpb=n.get('dev_bpb_tool_args'),total_seconds=n.get('total_seconds'))
    return dict(entries=seen,successful_scored=valid,nearest_successful_distance=nearest,all_required_files_match=[v['id'] for ds,ok,v,n in rows if not (expected.keys() & ds)],nearest_successful=[compact(ds,v,n) for ds,ok,v,n in rows if ok and len(ds)==nearest],unscored_exact=[v['id'] for ds,ok,v,n in rows if not ok and not ds])


if __name__=='__main__':print(json.dumps(search(Path(sys.argv[1]),Path('/opt/start/data_ref')),indent=2))
