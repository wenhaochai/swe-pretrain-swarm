"""Exercise the guarded handoff inside the pinned two-rank Gloo trainer replay."""
import hashlib
import os
from pathlib import Path
import subprocess

here=Path(__file__).resolve().parent
parent=(here.parent/'fasttag-meta-gloo/check.py').read_bytes()
assert hashlib.sha256(parent).hexdigest()=='b89df1bc5d867f034b15665d3f1a1988f984d26482cfaf651377f0ca373ef8a7'

def instrument_guard(src):
    p=src/'train.py'; sha=lambda: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha()=='3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'
    subprocess.run(['git','apply',str(here/'train.patch')],cwd=src,check=True)
    assert sha()=='9fe53cde70f64179941aa0272e24adc85168f685b4933d07daeea3266d04b6cb'
    s=p.read_text();poll='        if self._proc is None:\n            return self.result, self.elapsed_s, self.error';project='                                    act_m2 = _slice_raw_meta(raw_m2)';bcast='                            dist.broadcast_object_list(hs_list, src=0)'
    for a,b in [(poll,"        self._poll_n = getattr(self, '_poll_n', 0) + 1\n        if self._poll_n <= 2:\n            return None, time.perf_counter() - self._t0, 'running'\n"+poll),(project,project+"\n                                    if os.environ['PROBE_FAIL'] == '1':\n                                        raise RuntimeError('probe: post-projection exception')"),(bcast,"                            if rank==0: print('[probe_before_broadcast]', hs_pkg[0], flush=True)\n"+bcast)]:
        assert s.count(a)==1;s=s.replace(a,b)
    p.write_text(s)

s=parent.decode()
for a,b in [("h['instrument'](src)",'instrument_guard(src)'),("'valid' if good else 'short'","'valid' if good else 'injected'"),('for m in meta if good else meta[:-1]:','for m in meta:'),('dict(env,RANK=str(i)','dict(env,PROBE_FAIL=str(int(not good)),RANK=str(i)'),("if not good: assert 'count_mismatch:111!=112' in logs[0].read_text()", """log=logs[0].read_text()
        if not good:
            assert log.index('Traceback (most recent call last):') < log.index('RuntimeError: probe: post-projection exception') < log.index('[probe_before_broadcast] failed') < log.index('[meta_hotswap] kept_intrinsic')
        else: assert 'Traceback' not in log and '[probe_before_broadcast] swapped' in log""")]:
    assert s.count(a)==1;s=s.replace(a,b)
exec(compile(s,'guarded_gloo_replay','exec'))
