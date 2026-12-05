# [EPOCH] check (a), input level: EP_PASSES=1 (both modes) gives v1's window ids and every schedule input bit-for-bit
import importlib.util, sys, types, math
import numpy as np
def load(path, name):
    sys.path.insert(0, path)
    spec = importlib.util.spec_from_file_location(name, path + "/train.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.pop(0)
    return m
V1 = load("/workspace/exp_v2g1", "train_v1")
EP = load("/workspace/exp_epoch", "train_ep")
class FakeStream:
    def __init__(self, n): self.n = n
def mk(mod, n, seed, **kw):
    L = mod.InklingLoader.__new__(mod.InklingLoader)
    # run __init__ without the thread: patch threading.Thread.start
    import threading
    orig = threading.Thread.start
    threading.Thread.start = lambda self: None
    try:
        mod.InklingLoader.__init__(L, FakeStream(n), 16, 0, 8, seed, 0, False, **kw)
    finally:
        threading.Thread.start = orig
    return L
rng = np.random.default_rng(7)
ns = list(range(192536, 192576)) + [int(x) for x in rng.integers(16, 800000, 60)] + [16, 17, 31, 1024, 3001]
bad = 0
for n in ns:
    for seed in (42, 43):
        a = mk(V1, n, seed); b = mk(EP, n, seed, passes=1)
        P = max(1, n // 16)
        hi = P * 16 + 64   # the whole pass plus the prefetch overrun
        idx = list(range(0, min(hi, 4000))) + list(range(max(0, hi - 4000), hi))
        for i in idx:
            if a.wid(i) != b.wid(i): bad += 1; break
        if n in (192544, 192550):
            if any(a.wid(i) != b.wid(i) for i in range(hi)): bad += 1
print("wid: n values", len(ns), "mismatches", bad)
# Schedule inputs: v1 sees (step_1idx, total) ; EP_PASSES=1 any mode sees (step_1idx - 0, total)
P = 12034
for mode in ("scratch", "continue"):
    ep_cont = (mode == "continue" and 1 > 1)
    sched_total = P if ep_cont else 1 * P
    mism = 0
    for s1 in range(1, P + 1):
        e_off = (min((s1 - 1) // P, 0) * P) if ep_cont else 0
        r1 = V1.step_wsd_schedule(s1, P, 0.02, min(200, max(1, P // 100)), anneal_min=0.15)
        r2 = EP.step_wsd_schedule(s1 - e_off, sched_total, 0.02, min(200, max(1, sched_total // 100)), anneal_min=0.15)
        if r1 != r2: mism += 1
        if V1.compute_aux_schedules(r1[0], True, True, 0.15) != EP.compute_aux_schedules(r2[0], True, True, 0.15): mism += 1
    print("schedule", mode, "steps", P, "mismatches", mism)
