"""Measure eight concurrent source-decoder constructors on a common clock."""
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent/'full-role-setup/recipe'
sys.path[:0] = [str(RECIPE), '/task']
import train as candidate


def worker(i, cls, gate, q):
    try:
        gate.wait(180)
        start = time.monotonic_ns(); cpu = time.process_time_ns()
        obj = cls('/data/tokenizer/tokenizer.json')
        end = time.monotonic_ns(); cpu = time.process_time_ns()-cpu
        gate.wait(300)  # do not verify while another rank is timed
        h = hashlib.sha256()
        for piece in obj.pb:
            h.update(len(piece).to_bytes(8,'little')); h.update(piece)
        h.update(json.dumps([obj.bos_id,obj.eos_id,obj.eot_id,obj.added_contents]).encode())
        assert obj.decode_pieces is None
        q.put((i,start,end,cpu,len(obj.pb),h.hexdigest()))
    except BaseException:
        gate.abort(); q.put(None); raise


def group(cls):
    ctx = mp.get_context('fork'); gate = ctx.Barrier(8); q = ctx.Queue()
    ps = [ctx.Process(target=worker,args=(i,cls,gate,q)) for i in range(8)]
    try:
        for p in ps: p.start()
        rows = []
        for _ in ps:
            row = q.get(timeout=400)
            if row is None: raise RuntimeError('rank failed')
            rows.append(row)
        for p in ps: p.join(30); assert p.exitcode == 0
    finally:
        for p in ps:
            if p.is_alive(): p.terminate(); p.join()
        q.close()
    assert len(set(r[0] for r in rows))==8 and len(set(r[4:] for r in rows))==1
    return dict(slowest_s=max(r[2]-r[1] for r in rows)/1e9,
                group_span_s=(max(r[2] for r in rows)-min(r[1] for r in rows))/1e9,
                cpu_sum_s=sum(r[3] for r in rows)/1e9, pieces=rows[0][4],digest=rows[0][5])


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'train.py'; path.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show','721aa19:sr-54/full-role-setup/recipe/train.py']))
        spec=importlib.util.spec_from_file_location('base_train',path); base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
        expected=None
        for k in range(4):
            for arm in (k%2,1-k%2):
                r=group((base,candidate)[arm].SourceDecoder); key=(r['pieces'],r['digest'])
                if expected is None: expected=key
                assert key==expected
                print(json.dumps(dict(pair=k,arm=arm,**r)),flush=True)


if __name__=='__main__': main()
