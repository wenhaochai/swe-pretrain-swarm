"""Run with python -B experiment.py (synthetic inputs only). Writes JSON to stdout."""
import json
import math
import statistics
import time
import weakref
from collections import Counter

import torch
import torch.nn.functional as F
from block_h4 import CheckpointH4, KeyReplayH4, RecomputedH4, stage


def setup():
    # Four blocks ensure non-initial completed sources have multiple downstream consumers.
    cfg = dict(vocab=256, bos_id=252, eos_id=253, hidden=48, inter=144, layers=12,
               heads=4, kv_heads=2, head_dim=12, sliding_window_size=32, d_rel=8, rel_extent=32,
               qk_l2_clip_threshold=round(2 * math.sqrt(12), 6),
               rel_l2_clip_threshold=round(2 * math.sqrt(8), 6), n_layers_per_attn_res_block=3,
               full_attn_every_n=6, loop_start=3, loop_end=9, loop_num_passes=1, loop_gate_rank=16,
               checkpoint_loop=False, split_checkpoint_loop=False)
    eager = stage.HydraStage5Inkling(cfg, 'H4_msar_4stream').float()
    eager.init_weights(123)
    g = torch.Generator().manual_seed(991)
    with torch.no_grad():
        for name, p in eager.named_parameters():
            if '.taps.' in name:
                p.uniform_(-0.08, 0.08, generator=g)
            elif name.startswith('msar_reads.') and name.endswith('.query'):
                p.normal_(0, 0.2, generator=g)
    models = dict(eager=eager, recompute=RecomputedH4(cfg).float(), checkpoint=CheckpointH4(cfg).float(), key_replay=KeyReplayH4(cfg).float())
    for m in models.values():
        m.load_state_dict(eager.state_dict(), strict=True)
        m.train()
    tokens = torch.randint(250, (1, 65), generator=g)
    tokens[0, [19, 44]] = cfg['eos_id']
    x, y = tokens[0, :-1].clone(), tokens[0, 1:].clone()
    cu, _ = stage.MB.doc_boundaries(x[None], cfg['eos_id'])
    w = torch.rand(len(x), generator=g) + 0.1
    return models, (x, y, cu, w)


def forward(m, x, y, cu, w):
    logits = F.linear(m.hidden(x, cu), m.lm_head.weight)
    loss = (F.cross_entropy(logits, y, reduction='none') * w).sum() / w.sum().clamp(min=1.)
    return logits, loss


def verify(models, batch):
    results = {}
    for mode, m in models.items():
        saved = {}
        def capture(name):
            def keep(mod, args, out):
                saved[name] = out
                out.retain_grad()
            return keep
        handles = [mod.register_forward_hook(capture(name)) for name, mod in
                   [('initial', m.msar_initial)] + [(str(i), m.msar_writes[i]) for i in (5, 11, 17)]]
        logits, loss = forward(m, *batch)
        for h in handles:
            h.remove()  # Only inspect original graph outputs, never checkpoint replay.
        loss.backward()
        params = {n: p.grad for n, p in m.named_parameters() if p.requires_grad}
        bounds = {n: s.grad for n, s in saved.items()}
        assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
        for n, grad in {**params, **bounds}.items():
            assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0, n
        if mode == 'eager':
            ref_logits, ref_params, ref_bounds = logits.detach(), params, bounds
        torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
        def check(got, ref):
            assert got.keys() == ref.keys()
            for n, t in got.items():
                torch.testing.assert_close(t, ref[n], rtol=1e-4, atol=1e-6, msg=lambda s: f'{n}: {s}')
            return max((t-ref[n]).abs().max().item() for n, t in got.items())
        results[mode] = dict(live_params=len(params), logits_max_abs=(ref_logits-logits).abs().max().item(),
                             params_max_abs=check(params, ref_params), boundary_max_abs=check(bounds, ref_bounds))
        m.zero_grad(set_to_none=True)
    return results


def storage_id(t):
    return t.device, t.untyped_storage().data_ptr()


def measure(m, batch):
    params = {storage_id(p) for p in m.parameters()}
    inputs = {storage_id(t) for t in batch}
    # Some eager save payloads can die before the end of forward. Census only
    # the payloads still held by the loss graph, without prolonging their lifetime.
    payloads = []
    calls = 0
    def pack(t):
        nonlocal calls
        calls += 1
        payload = t.detach()
        payloads.append(weakref.ref(payload))
        return payload
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        logits, loss = forward(m, *batch)
    seen = {}
    for ref in payloads:
        t = ref()
        if t is None or not t.untyped_storage().nbytes():
            continue
        k = storage_id(t)
        kind = ('parameter' if k in params else 'input' if k in inputs else
                'stream_shaped' if tuple(t.shape) == (len(batch[0]), 4, m.c['hidden']) else 'other')
        seen.setdefault(k, (kind, t.untyped_storage().nbytes()))
    amounts = Counter()
    for kind, size in seen.values():
        amounts[kind] += size
    return dict(pack_calls=calls, nonempty_storages=len(seen), bytes=dict(amounts), total=sum(amounts.values()))


def timing(models, batch):
    times = {name: [] for name in models}
    names = list(models)
    for i in range(12):  # Three warm-up rounds, then nine, rotating order within each round.
        for name in names[i%len(names):] + names[:i%len(names)]:
            m = models[name]
            m.zero_grad(set_to_none=True)
            t = time.perf_counter_ns()
            logits, loss = forward(m, *batch)
            mid = time.perf_counter_ns()
            loss.backward()
            end = time.perf_counter_ns()
            del logits, loss
            if i >= 3:
                times[name].append(((mid-t)/1e6, (end-mid)/1e6, (end-t)/1e6))
    return {name: dict(zip(('forward','backward','total'), map(statistics.median, zip(*rows))))
            for name, rows in times.items()}


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models, batch = setup()
    print(json.dumps(dict(torch=torch.__version__, cu=batch[2].tolist(), checks=verify(models, batch),
                          saved={n: measure(m, batch) for n, m in models.items()},
                          median_ms=timing(models, batch)), indent=2))
