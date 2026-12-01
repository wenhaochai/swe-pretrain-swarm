"""Check actual module invocations (forward and checkpoint replay) once per arm."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench
from bench import ref, torch


def main():
    torch.set_num_threads(1)
    c = dict(ref.CONFIG, vocab=128, hidden=32, inter=64, heads=2, kv_heads=1, head_dim=16,
             d_rel=8, rel_extent=16, layers=7, loop_start=2, loop_end=6, loop_num_passes=3,
             n_layers_per_attn_res_block=2, loop_gate_rank=4, sliding_window_size=16, keep_final_layer=4)
    results = []
    for lib in (ref,bench.load_alt()):
        m = lib.Inkling2Mini(c); m.init_weights(5454)
        calls = Counter()
        def count(block,args): calls[block.layer_idx] += 1
        handles = [blk.register_forward_pre_hook(count) for blk in m.layers]
        cu = torch.tensor([0,7,32],dtype=torch.int32)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            h=m.hidden(torch.arange(32),cu); loss=m.lm_head(h).float().square().mean()
        forward = calls.copy(); loss.backward()
        results.append((forward, calls-forward))
        for hook in handles: hook.remove()
    assert results[0][0]==results[1][0]
    expected = results[0][1].copy(); expected[4]-=1
    assert results[1][1]==expected
    print('forward visits:',dict(results[0][0]),'backward replay by layer (before/after):',*[dict(x[1]) for x in results])


if __name__=='__main__':main()
