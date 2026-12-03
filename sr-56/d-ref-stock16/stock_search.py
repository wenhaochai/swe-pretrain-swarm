"""Screen official manifests for stock follow-up evidence without running any submitted code."""
import hashlib
import json
from pathlib import Path
import sys


def search(index,root):
    rows=[json.loads(l) for l in index.read_text().splitlines() if l.strip()]
    ref,=[r for r in rows if r.get('id')=='nanotb/381'];source=ref['files_sha256']
    assert len(source)==16 and all(hashlib.sha256((root/k).read_bytes()).hexdigest()==h for k,h in source.items())
    # Ignore README/attempt bookkeeping only. Other added files could change runtime.
    ignored={'README.md','attempt.json'};expected=set(source)-ignored;assert len(expected)==15
    valid=0;near=[];nearest=None
    for r in rows:
        if not (r.get('numbers') or {}).get('ok'):continue
        valid+=1;fs=r.get('files_sha256') or {};actual=set(fs)-ignored
        delta=sorted(k for k in expected|actual if source.get(k)!=fs.get(k));distance=len(delta)
        if r['id']!=ref['id']:nearest=distance if nearest is None else min(nearest,distance)
        if distance<=2 or (fs.get('inkling_attnres.py')==source['inkling_attnres.py'] and distance<=4):
            n=r['numbers'];near.append(dict(id=r['id'],branch=r.get('branch'),different=delta,stock_attnres=fs.get('inkling_attnres.py')==source['inkling_attnres.py'],steps=n.get('steps'),argument_bpb=n.get('dev_bpb_tool_args'),total_seconds=n.get('total_seconds')))
    return dict(entries=len(rows),successful=valid,nearest_other_distance=nearest,candidates=near)


if __name__=='__main__':print(json.dumps(search(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
