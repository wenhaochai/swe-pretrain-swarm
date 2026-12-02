"""Synthetic CPU verification/benchmark. Run: python -I -B /workspace/msar-pruned46/experiment.py"""
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
from pruned_h4 import PrunedH4, PrunedKeyReplayH4, KeyReplayH4, stage, torch
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location('replay_bench', HERE.parent/'msar-block-keyreplay46'/'experiment.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
CFG = dict(vocab=256, bos_id=252, eos_id=253, hidden=80, inter=240, layers=12,
           heads=4, kv_heads=2, head_dim=20, sliding_window_size=64, d_rel=8, rel_extent=64,
           qk_l2_clip_threshold=round(2*math.sqrt(20), 6), rel_l2_clip_threshold=round(2*math.sqrt(8), 6),
           n_layers_per_attn_res_block=3, full_attn_every_n=6, loop_start=3, loop_end=9,
           loop_num_passes=1, loop_gate_rank=32, ngram_rows=4096, checkpoint_loop=False,
           split_checkpoint_loop=False)


def batch():
    g = torch.Generator().manual_seed(942)
    ids = torch.randint(250, (2, 33), generator=g)
    ids[0, [0, 3, 4, 19]] = ids[1, [11, 25, 31, 32]] = CFG['eos_id']
    x = ids[:, :-1].contiguous()
    cu, _ = stage.MB.doc_boundaries(x, CFG['eos_id'])
    w = torch.rand(x.numel(), generator=g); w[::5] = 0
    return x.flatten(), ids[:, 1:].flatten(), cu, w


def models(arm):
    full = stage.HydraStage5Inkling(CFG, 'H4_msar_4stream')
    full.init_weights(42)
    keep_k4 = arm == 'k4_only'
    for name, p in full.named_parameters():
        if '.taps.' in name and not (keep_k4 and p.size(0) == 4):
            assert not p.count_nonzero()
            p.requires_grad_(False)
    compact = PrunedH4(CFG, arm)
    compact.init_weights(42)
    for n, p in compact.named_parameters():
        torch.testing.assert_close(p, full.get_parameter(n)[compact.full_index(n)], atol=0, rtol=0)
    g = torch.Generator().manual_seed(914)
    with torch.no_grad():
        for n, p in full.named_parameters():
            if '.taps.' in n and p.requires_grad:
                p.uniform_(-.12, .12, generator=g)
            if n.startswith('msar_reads.') and n.endswith('.query'):
                p.normal_(0, .25, generator=g)
                # Include a live zero query row, and nonzero irrelevant rows.
                p[0 if '.7.' in n else 3].zero_()
            if n.startswith('msar_reads.') and n.endswith('.proj_pre'):
                p[0].zero_()  # value 0 does not imply structurally dead
    control = KeyReplayH4(CFG)
    control.load_state_dict(full.state_dict())
    for n, p in control.named_parameters():
        p.requires_grad_(full.get_parameter(n).requires_grad)
    return dict(full=full, pruned=compact.load_full(full), full_replay=control,
                pruned_replay=PrunedKeyReplayH4(CFG, arm).load_full(full))


def compare(a, b, atol=4e-6, rtol=1e-4, label=''):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=lambda m: f'{label}: {m}')
    return (a-b).abs().max().item()


def independent(m, full):
    """Three independent completed sources and an independent partial, two read consumers.
    Compare leaf VJPs only along admissible live coordinates, NOT dead-source directions.
    """
    s, d = m.stream_count, CFG['hidden']
    g = torch.Generator().manual_seed(810)
    leaves = [torch.randn(7, s, d, generator=g) for _ in range(4)]
    for x in leaves:
        x[0].zero_()  # explicit all-zero HPre row and exact zero source keys
    compact = [x.clone().requires_grad_() for x in leaves]
    padded = [F.pad(x, (0, 0, 0, 4-s)).requires_grad_() for x in leaves]
    v = torch.randn(2, 7, d, generator=g)
    def run(model, xs):
        reads = [model.msar_reads[i] for i in (7, 14)]
        q = torch.stack([rd.query for rd in reads])
        out, lse = stage._msar_completed_read(q, xs[:-1], [stage._msar_source_key(x) for x in xs[:-1]])
        out = torch.stack([rd(stage._msar_merge_partial(out[i], lse[i], xs[-1],
                           stage._msar_source_key(xs[-1]), rd.query)) for i, rd in enumerate(reads)])
        return out, torch.autograd.grad((out*v).sum(), xs)
    a, ga = run(m, compact); b, gb = run(full, padded)
    assert all(x.abs().sum() > 0 for x in ga)
    return dict(output_max_abs=compare(a, b), leaf_grad_max_abs=[compare(x, y[:, :s]) for x, y in zip(ga, gb)])


def verify(ms, data):
    full, mapping = ms['full'], ms['pruned']
    opts = {k: stage.HydraStage5Opt(m) for k, m in ms.items() if k != 'full_replay'}
    outputs = {}
    for k, opt in opts.items():
        m = ms[k]
        opt.zero_grads()
        lg, loss = bench.forward(m, *data)
        loss.backward()
        outputs[k] = lg.detach(), loss.detach()
    # Standalone gradients, without reusing cotangents from the reference run.
    result = {'independent_sources': independent(mapping, full)}
    idx = mapping.full_index
    for n, p in full.named_parameters():
        if not p.requires_grad:
            assert p.grad is None
        elif n.startswith('msar_reads.'):
            dead = p.grad.clone(); dead[idx(n)] = 0
            assert not dead.count_nonzero(), n
    assert full.msar_reads[7].query.grad[0].abs().sum() > 0
    assert full.msar_reads[7].proj_pre.grad[0].abs().sum() > 0
    if mapping.stream_count == 2:
        assert all(t.grad.abs().sum() > 0 for wr in [full.msar_initial, *full.msar_writes] for t in wr.taps[:1])
    for k in ('pruned', 'pruned_replay'):
        a, b = outputs[k], outputs['full']
        row = result[k] = dict(logits_max_abs=compare(a[0], b[0], atol=1e-5), loss_abs=compare(a[1], b[1]))
        grads = {}
        diff_sq = ref_sq = 0.
        for n,p in ms[k].named_parameters():
            if not p.requires_grad:
                continue
            ref = full.get_parameter(n).grad[idx(n)]
            # CPU trunk dynamic_sconv casts to BF16, including its backward.
            # Use tensor-scaled absolute tolerance only for the trunk, and also
            # check/report relative L2 over the entire mapped gradient vector.
            tol = 3e-6 if n.startswith('msar_') else 4e-6 + 1e-3 * ref.abs().max().item()
            grads[n] = compare(p.grad, ref, atol=tol, label=n)
            diff_sq += (p.grad.double()-ref.double()).square().sum().item()
            ref_sq += ref.double().square().sum().item()
        row['grad_relative_l2'] = math.sqrt(diff_sq/ref_sq)
        assert row['grad_relative_l2'] < 5e-5
        row.update(grad_tensors=len(grads), grad_max_abs=max(grads.values()), worst_grad=max(grads, key=grads.get))
    before = {n:p.detach().clone() for n,p in full.named_parameters()}
    for k,opt in opts.items():
        g = opt.head.grad.detach().clone(); opt.head.grad = None
        opt.step(lr=.020/6, adam_lr=.008/6, gW_full_or_pad=g, head_works_list=[], mom_cd_frac=0.)
        opt.sync_fp32_to_model()
    with torch.no_grad():
        ref_logits = bench.forward(full,*data)[0]
        for k in ('pruned', 'pruned_replay'):
            diffs = {}
            for n,p in ms[k].named_parameters():
                start = before[n][idx(n)]
                diffs[n] = compare(p-start, (full.get_parameter(n)-before[n])[idx(n)], atol=5e-5, label='update '+n)
            row = result[k]
            row.update(update_max_abs=max(diffs.values()), worst_update=max(diffs, key=diffs.get),
                       post_step_logits_max_abs=compare(bench.forward(ms[k],*data)[0], ref_logits, atol=7e-4))
    return result


def cold_start(ms, data):
    """Screen initialization: zero queries and zero but TRAINABLE K4 writes."""
    models = [ms['full'], ms['pruned']]
    logits, losses = [], []
    for m in models:
        m.init_weights(42)
        lg, loss = bench.forward(m, *data)
        loss.backward()
        logits.append(lg.detach()); losses.append(loss.detach())
    full, compact = models
    row = dict(logits_max_abs=compare(*logits, atol=1e-5), loss_abs=compare(*losses))
    writes = [full.msar_initial, *full.msar_writes]
    if compact.stream_count == 2:
        grads = [(wr.taps[0].grad, compact.get_parameter(n+'.taps.0').grad) for wr,n in zip(writes,
                 ['msar_initial', *(f'msar_writes.{i}' for i in range(len(writes)-1))])]
        assert all(g.abs().sum() > 0 and h.abs().sum() > 0 for g,h in grads)
        row.update(k4_nonzero_grad_banks=len(grads), k4_grad_max_abs=max(compare(g,h) for g,h in grads))
    return row


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    data = batch()
    results = dict(torch=torch.__version__, threads=torch.get_num_threads(), affinity=list(os.sched_getaffinity(0)),
                   config=CFG, N=data[0].numel(), cu=data[2].tolist(),
                   methodology='CPU fp32 model (original dynamic_sconv contains bf16 casts), synthetic weighted CE, forward includes logits and loss. Median of 9 rotated rounds after 3 warmups, no optimizer in timing. Distinct live saved storage at end of forward including parameter/input aliases; not peak memory. stream_shaped is the legacy FULL-four-stream shape classification only.',
                   stage_sha256=hashlib.sha256(Path(stage.__file__).read_bytes()).hexdigest(), arms={})
    for arm in ('raw_only', 'k4_only'):
        checks = verify(models(arm), data)
        checks['cold_start'] = cold_start(models(arm), data)
        ms = models(arm)  # all benchmark variants start at identical mapped parameters
        results['arms'][arm] = dict(checks=checks, parameters={k:sum(p.numel() for p in m.parameters()) for k,m in ms.items()},
            saved={k:bench.measure(m, data) for k,m in ms.items()}, median_ms=bench.timing(ms,data))
        print(arm, checks, flush=True)
    assert not stage._DEV_EVENTS
    (HERE/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
