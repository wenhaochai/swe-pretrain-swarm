"""Repeated merge-only benchmark, no tokenizer or worker creation in the timer."""
import hashlib
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'recipe'), '/task']
import train as alt


def main(parent):
    spec = importlib.util.spec_from_file_location('parent_train', parent/'train.py')
    base = importlib.util.module_from_spec(spec); sys.modules[spec.name] = base; spec.loader.exec_module(base)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    lengths = [(4<<20) + 31*i for i in range(4)]
    times = [[], []]
    with tempfile.TemporaryDirectory(dir='/dev/shm') as d, mp.get_context('fork').Pool(4) as pool:
        root = Path(d); tasks = [(i,sum(lengths[:i]),n,d) for i,n in enumerate(lengths)]
        pieces = bytes(range(251))*((2*max(lengths)+4)//251+1)
        for k in range(8):
            for arm in (k%2,1-k%2):
                expected = []
                for pre,suf,dst,width in [('tok','u16','merged.u16',2),('cat','u8','merged_cats.u8',1)]:
                    h = hashlib.sha256()
                    for i,n in enumerate(lengths):
                        view = memoryview(pieces)[i:i+n*width]; assert len(view)==n*width
                        (root/f'{pre}_{i}.{suf}').write_bytes(view); h.update(view)
                    with (root/dst).open('wb') as f: f.truncate(width*sum(lengths))
                    expected.append((root/dst,h.digest()))
                t=time.perf_counter(); pool.map((base,alt)[arm]._fused_worker_merge,tasks)
                times[arm].append(time.perf_counter()-t)
                for path,digest in expected:
                    with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').digest()==digest
        print('bytes',3*sum(lengths),'merge seconds',times,'medians',list(map(statistics.median,times)),
              'wins',sum(x>y for x,y in zip(*times)),'median paired ratio',statistics.median(x/y for x,y in zip(*times)),flush=True)


if __name__=='__main__': main(Path(sys.argv[1]))
