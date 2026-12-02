"""Model-only CPU capture and restore. Time separately from allocation tracing."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'job'));import model as M


def main(init_dir,out):
    sys.path.insert(0,str(init_dir));from check_init import candidate,fingerprint,phase
    assert hashlib.sha256((HERE/'job/model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(54)
    m=M.Inkling2Mini(M.CONFIG);m.init_weights(54);initial=fingerprint(m);reuse=candidate(True)
    assert initial==json.loads((init_dir/'production_reuse.json').read_text())['rows'][0]['state']
    def capture():return {k:v.clone() for k,v in m.state_dict().items()}
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for profile in (False,True):
            for arm in ('snapshot','seed','embed','embed','seed','snapshot'):
                start=time.perf_counter();snap=capture() if arm=='snapshot' else None;capture_s=time.perf_counter()-start
                retained=sum(v.nbytes for v in snap.values()) if snap else 0
                for v in m.state_dict().values():v.fill_(float('nan'))
                def restore():
                    if arm=='snapshot':m.load_state_dict(snap)
                    elif arm=='seed':m.init_weights(54)
                    else:reuse(m,54)
                row=dict(arm=arm,profile=profile,retained_snapshot=retained)
                if profile:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:restore()
                    row['restore_scratch']=phase(prof,Path(td)/'trace.json') if arm!='snapshot' else snapshot_scratch(prof,Path(td)/'trace.json')
                else:
                    start=time.perf_counter();restore();row.update(capture_s=capture_s if snap else 0.,restore_s=time.perf_counter()-start)
                assert fingerprint(m)==initial;del snap;rows.append(row);print(row,flush=True)
    summary={}
    for arm in ('snapshot','seed','embed'):
        p=[r for r in rows if r['arm']==arm and r['profile']];u=[r for r in rows if r['arm']==arm and not r['profile']];assert p[0]==p[1]
        summary[arm]=dict(median_phase_sum_s=statistics.median(r['capture_s']+r['restore_s'] for r in u),snapshot_plus_scratch=p[0]['retained_snapshot']+p[0]['restore_scratch'])
    with out.open('x') as f:json.dump(dict(scope='CPU model only; no optimizer, training or scoring',initial=initial,rows=rows,summary=summary),f,indent=1)
    print(summary)


def snapshot_scratch(prof,path):
    prof.export_chrome_trace(str(path));events=[e for e in json.loads(path.read_text())['traceEvents'] if e.get('name')=='[memory]' and e['args']['Device Type']==0];live=peak=0
    for e in sorted(events,key=lambda e:e['ts']):live+=e['args']['Bytes'];peak=max(peak,live);assert live>=0
    assert live==0;return peak


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
