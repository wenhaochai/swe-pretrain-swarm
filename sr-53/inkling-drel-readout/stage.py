"""Stage the pinned archive builder, then change reporting only."""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo,dest = map(Path,sys.argv[1:])
subprocess.run([sys.executable,'-IB',str(here.parent/'inkling-drel-package/stage.py'),str(repo),str(dest)],check=True)
(dest/'summary.py').write_bytes((here/'summary.py').read_bytes())

def replace(path, old, new):
    p=dest/path;text=p.read_text();assert text.count(old)==1,old;p.write_text(text.replace(old,new))

replace('train.py','import gate as G','from summary import summary\nimport gate as G')
replace('train.py','if not a.cpu_smoke:G.gate(paths)','gates=None if a.cpu_smoke else G.gate(paths)')
replace('train.py',"    root_status(device,'save',save)","        print(json.dumps(summary(rows,gates,a.reverse,a.all_parent),allow_nan=False),flush=True)\n    root_status(device,'save',save)")
replace('gate.py',"    arms,cpu=agreed(device,'setup',init)","    records=[]\n    arms,cpu=agreed(device,'setup',init)")
replace('gate.py',"        root_status(device,'gate report',lambda:print(json.dumps(dict(window=w,max_rank_ms=times.tolist(),ratios=report(times.cpu()))),flush=True))", """        def record():
            item=dict(window=w,max_rank_ms=times.tolist(),ratios=report(times.cpu()))
            records.append(item);print(json.dumps(item),flush=True)
        root_status(device,'gate report',record)
    return records""")
