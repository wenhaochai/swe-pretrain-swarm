# CPU smoke of ladder_bench.run (TRITON_INTERPRET=1, tiny shapes, torch.cuda stubs).
import os, sys, argparse, types, torch
os.environ["TRITON_INTERPRET"] = "1"
os.environ["SR71_LADDER"] = "t1:4:64:128:4:2:16:256:0,t2:4:64:128:4:2:16:256:1"
os.environ["SR71_BENCH_S"] = "5"
sys.path.insert(0, sys.argv[1])
import model as M
import ladder_bench as LB
import inkling_static_sconv as SS
_sb, _sr = SS.select_bwd_impl, SS.select_res_bwd_impl
SS.select_bwd_impl = lambda d, Cs, N=0, iters=0, variants=None: _sb(d, Cs, N=N, iters=1, variants=["sr54", "scan_r64_c256w2"])
SS.select_res_bwd_impl = lambda d, Cs, N=0, iters=0, variants=None: _sr(d, Cs, N=N, iters=1, variants=["r64_c256w2", "r32_c128w1"])
_sr3 = SS.select_res3_bwd_impl
SS.select_res3_bwd_impl = lambda d, Cs, N=0, iters=0, variants=None: _sr3(d, Cs, N=N, iters=1, variants=["r64_c256w2", "r32_c128w1"])
M._fused_ar = lambda x: True
M.compile_blocks(backend="aot_eager")

c = torch.cuda
class Ev:
    def __init__(self, **k): pass
    def record(self): import time; self.t = time.perf_counter()
    def synchronize(self): pass
    def elapsed_time(self, o): return (o.t - self.t) * 1e3
c.synchronize = lambda *a: None; c.empty_cache = lambda: None; c.reset_peak_memory_stats = lambda *a: None
c.max_memory_allocated = lambda *a: 0; c.get_rng_state = lambda *a: torch.get_rng_state()
c.set_rng_state = lambda s, *a: torch.set_rng_state(s); c.Event = Ev
def bmc(ns, ctok):
    return dict(M.CONFIG, hidden=ns.hidden, inter=ns.inter, heads=ns.heads, kv_heads=ns.kv_heads, head_dim=ns.head_dim, layers=ns.layers,
                vocab=512, bos_id=500, eos_id=501, sliding_window_size=16, rel_extent=16, seq_len=64,
                checkpoint_loop=bool(ns.act_ckpt), loop_start=0, loop_end=ns.layers, loop_num_passes=1)
def mode(g2, g8):
    M.G2_EPILOGUE = g2 >= 1; M.G2_KERNEL = g2 >= 2; M.G2_BWD2 = min(3, max(0, g2 - 2)); M.G2_BOUNDARY = g2 >= 6; M.G8_ACCUM = bool(g8)
ids = torch.randint(0, 500, (2, 64)); ids[0, 20] = 501
args = argparse.Namespace(seq_len=64)
for rank in (0, 3):   # rank 3 -> ckpt=1 with 2 shapes
    LB.run(M, args, None, bmc, None, ids, 501, torch.device("cpu"), rank, 1, mode, print)
