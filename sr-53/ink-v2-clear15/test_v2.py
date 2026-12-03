"""Two-rank data_ref v2 reduced-width training and inference parity, no dataset required."""
import copy
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import torch
import torch.distributed as dist
import torch.nn.functional as F


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(equal(x, b[k]) for k, x in a.items())
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        return sum(equal(x, y) for x, y in zip(a, b))
    assert torch.equal(a, b) and torch.isfinite(a).all()
    return 1


def run_case(rank, M, ref, patch, layers):
    cfg = dict(
        M.CONFIG,
        hidden=64,
        inter=192,
        heads=4,
        kv_heads=1,
        head_dim=16,
        layers=layers,
        loop_start=3,
        loop_end=layers,
        vocab=128,
        bos_id=126,
        eos_id=127,
        d_rel=8,
        rel_extent=17,
        sliding_window_size=16,
        seq_len=32,
    )
    a = M.Inkling2Mini(cfg)
    a.init_weights(53 + layers)
    models = [a, copy.deepcopy(a)]
    opts = [mod.ShardedInklingMuonH(m, rank, 2) for mod, m in zip([ref, patch], models)]
    pad_modes = set(opts[0].has_padding.values())
    ids = (torch.arange(32) + rank) % 128
    ids[11] = 127
    cu = torch.tensor([0, 12, 32], dtype=torch.int32)
    count = 0
    for step in range(4):
        observed = []
        for m, o in zip(models, opts):
            m.train()
            o.zero_grads()
            m.lm_head.weight.grad = None
            m.c['checkpoint_loop'] = bool(step % 2)
            torch.manual_seed(281 + 10 * layers + 2 * step + rank)
            h = m.hidden(ids, cu, 20)
            loss = F.cross_entropy(F.linear(h.float(), m.lm_head.weight), ids.roll(-1))
            loss.backward()
            for j, p in enumerate(o.muon_params):
                if step and (j + rank + step) % 4 == 0:
                    p.grad = None
            for buf in o.g_tot_buf.values():
                buf.fill_(float('nan'))
            head = m.lm_head.weight.grad.clone()
            dist.all_reduce(head)
            head /= 2
            stats = o.step(0.01, 0.001, head, [], fball_radius_scale=0.9)
            o.update_swa(include_late=True)
            o.update_ema()
            observed.append((h.detach(), loss.detach(), stats))
        count += equal(*observed) + equal(*(m.state_dict() for m in models))
        for attr in (
            'g_tot_buf', 'g_sh_buf', 'P_sh', 'buf_sh', 'v_bufs', 'w_act_tot',
            'head_sh', 'h_mu_sh', 'h_nu_sh', 'swa_P_sh', 'swa_adam',
            'ema_fast_P_sh', 'ema_slow_head_sh', 'adam_flat_buf',
        ):
            count += equal(*(getattr(o, attr) for o in opts))
        count += equal(*(o.adam.state_dict()['state'] for o in opts))
    for o in opts:
        o.sync_fp32_to_model()
    scorers = [M._M(m.eval(), None, 'cpu', 32) for m in models]
    with torch.inference_mode():
        count += equal(*(s.logits(ids[None]) for s in scorers))
    return pad_modes, count


def worker(rank, source, store):
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(source)]
    from build import render
    import model as M
    import optim_zero1 as ref
    patch = ModuleType('selective_v2')
    exec(compile(render((source / 'optim_zero1.py').read_bytes()), '<selective_v2>', 'exec'), patch.__dict__)
    torch.set_num_threads(1)
    os.environ['NANOTB_CPU_BF16_TEST'] = '1'
    dist.init_process_group('gloo', init_method='file://' + store, rank=rank, world_size=2)
    try:
        modes_9, c9 = run_case(rank, M, ref, patch, 9)
        assert modes_9 == {True, False}, modes_9
        modes_12, c12 = run_case(rank, M, ref, patch, 12)
        assert modes_12 == {False}, modes_12
        if rank == 0:
            print(f'PASS two Gloo ranks, 9L(padded+unpadded)={c9} and 12L(v2-depth)={c12} finite exact tensor pairs/rank')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    if len(sys.argv) == 4:
        worker(int(sys.argv[2]), Path(sys.argv[1]).resolve(), sys.argv[3])
    else:
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(worker, args=(Path(sys.argv[1]).resolve(), str(Path(d) / 'store')), nprocs=2)
