"""CPU allocator event high-water mark, scoped to one production-shaped expression."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import check


def allocation_trace(profile,path):
    profile.export_chrome_trace(str(path))
    events=json.loads(path.read_text())['traceEvents']
    events=[e for e in events if e.get('name')=='[memory]' and e['args']['Device Type']==0]
    assert events
    events.sort(key=lambda e:e['ts'])
    live=peak=0
    for e in events:
        live+=e['args']['Bytes']
        peak=max(peak,live)
        assert live>=0
    return dict(peak_bytes=peak,retained_bytes=live,events=len(events))


def main(path):
    with torch.device('meta'):
        model=check.M.Inkling2Mini(check.PRODUCTION)
    shapes=[p.shape for block in model.layers for p in block.parameters() if p.ndim==2]
    torch.manual_seed(54)
    g=[torch.randn(s) for s in shapes]
    buf=[torch.randn_like(p) for p in g]
    size=sum(p.numel()*p.element_size() for p in g)
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for i,arm in enumerate('ABBA'):
            run=check.stock if arm=='A' else check.scratch
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
                result=run(g,buf,.95)
            row=allocation_trace(prof,Path(td)/f'trace{i}.json')
            sha=[hashlib.sha256(p.numpy()).hexdigest() for p in result]
            if i==0: reference=sha
            assert sha==reference and row['retained_bytes']==size
            del result,prof
            rows.append(dict(arm=arm,**row))
            print(rows[-1],flush=True)
    assert rows[0]['peak_bytes']==rows[3]['peak_bytes'] and rows[1]['peak_bytes']==rows[2]['peak_bytes']
    with path.open('x') as f:
        json.dump(dict(torch=str(torch.__version__),matrices=len(shapes),list_bytes=size,
                       combined_hash=hashlib.sha256(''.join(reference).encode()).hexdigest(),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main(Path(sys.argv[1]))
