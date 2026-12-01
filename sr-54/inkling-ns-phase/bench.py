"""One fresh process per arm; sample memory at the matrix phase boundary."""
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def run(owner, arm, seed):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    sys.path[:0] = [str(HERE.parent/'inkling-ns-scratch'), owner, '/task']
    import torch
    import model as M
    import train as T
    from ns_scratch import newton_schulz

    assert hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest() == 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
    torch.set_num_threads(1); torch.manual_seed(seed)
    model = M.Inkling2Mini(dict(M.CONFIG, vocab=256)); model.init_weights(seed)
    opt = T.MuonH(model)
    assert len(opt.muon) == 208 and len(opt.groups) == 8
    for p, buf in zip(opt.muon, opt.buf):
        p.grad = torch.randn_like(p); buf.normal_()
    if arm: T.newton_schulz = newton_schulz

    class PhaseComplete(Exception): pass

    def wait(group):
        if group == 'head': raise PhaseComplete
        assert group == 'muon'

    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    before = peak(); start = time.perf_counter(); cpu = time.process_time()
    try:
        opt.step(.02, .001, wait)
    except PhaseComplete:
        after = peak(); cpu = time.process_time()-cpu; wall = time.perf_counter()-start
    else:
        raise AssertionError('missing matrix phase boundary')
    h = hashlib.sha256()
    for p, buf in zip(opt.muon, opt.buf):
        for t in (p, p.grad, buf): h.update(memoryview(t.detach().numpy()).cast('B'))
    return dict(wall=wall, cpu=cpu, before=before, after=after, delta=after-before, digest=h.hexdigest())


def pairs(owner):
    results = [[], []]
    for pair in range(4):
        for arm in (pair%2, 1-pair%2):
            cmd = [sys.executable,'-I',__file__,owner,str(arm),str(5480+pair)]
            output = subprocess.check_output(cmd, text=True, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            row = json.loads(output.strip().splitlines()[-1]); results[arm].append(row)
            print('pair', pair, 'arm', arm, row, flush=True)
        assert results[0][-1]['digest'] == results[1][-1]['digest']
    for key in ('delta','after','wall','cpu'):
        a,b = [[r[key] for r in arm] for arm in results]
        print(key,'medians',statistics.median(a),statistics.median(b),'wins',sum(x>y for x,y in zip(a,b)),flush=True)


if __name__ == '__main__':
    if len(sys.argv)==2: pairs(sys.argv[1])
    else: print(json.dumps(run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))))
