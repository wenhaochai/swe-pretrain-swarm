"""Complete eager CPU MuonH/AdamH/Adam with only the head implementation varied."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def arm(owner, candidate, seed):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    sys.path[:0] = [str(HERE.parent/'inkling-group-directions'), owner, '/task']
    import torch
    import model as M
    import train as T
    from fixture import optimizer
    sys.path.insert(0, str(HERE))
    from head_update import adamh

    assert hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest() == 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
    torch.set_num_threads(1); torch.manual_seed(seed)
    model = M.Inkling2Mini(dict(M.CONFIG, vocab=32768)); model.init_weights(seed)
    if candidate: T._adamh_c = adamh
    opt = optimizer(T, True)(model)
    assert len(opt.muon) == 208
    for p in model.parameters(): p.grad = torch.empty_like(p)
    for buf in opt.buf: buf.normal_()

    def digest(value):
        h = hashlib.sha256()
        def visit(v):
            h.update(type(v).__name__.encode() + b':')
            if isinstance(v, torch.Tensor):
                a = v.detach().numpy(); h.update(repr((a.dtype.str, a.shape)).encode()); h.update(a.data.cast('B'))
            elif isinstance(v, dict):
                for k, child in v.items(): visit(k); visit(child)
            elif isinstance(v, (list,tuple)):
                for child in v: visit(child)
            else: h.update(repr(v).encode())
            h.update(b';')
        visit(value); return h.hexdigest()

    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rows = []
    for step in range(2):
        for p in model.parameters(): p.grad.normal_()
        before = peak(); start = time.perf_counter(); cpu = time.process_time()
        stats = opt.step(.02,.001)
        wall = time.perf_counter()-start; cpu = time.process_time()-cpu; after = peak()
        rows.append(dict(step=step, before=before, after=after, delta=after-before, wall=wall, cpu=cpu,
                         digest=digest((model.state_dict(), opt.state_dict(), stats, [p.grad for p in model.parameters()]))))
    return rows


def pairs(owner):
    for pair in range(4):
        results = {}
        for j in (pair%2, 1-pair%2):
            cmd = [sys.executable,'-IB',__file__,owner,str(j),str(5550+pair)]
            out = subprocess.check_output(cmd, text=True, env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            results[j] = json.loads(out.strip().splitlines()[-1]); print('pair',pair,'arm',j,json.dumps(results[j]),flush=True)
        assert [r['digest'] for r in results[0]] == [r['digest'] for r in results[1]]
    print('both full steps matched for all four seeds',flush=True)


if __name__ == '__main__':
    if len(sys.argv)==2: pairs(sys.argv[1])
    else: print(json.dumps(arm(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))))
