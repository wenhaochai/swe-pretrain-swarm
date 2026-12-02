"""Run: python -I -B /workspace/msar-light-screen46/screen.py [--test-only]."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
STAGE = OUT.parent / 'ablate_stage5_hydra46.py'
BASE = OUT.parent / 'inkling2-quiet-msggate-eq3349'
os.environ['INKLING_STAGE5_BASE'] = str(BASE)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[key] = '2'
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
sys.dont_write_bytecode = True
assert hashlib.sha256(STAGE.read_bytes()).hexdigest() == '30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
spec = importlib.util.spec_from_file_location('stage', STAGE)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
torch, np, F, MB = stage.torch, stage.np, stage.F, stage.MB
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
T, B, STEPS = 160, 2, 60
H0, H4 = 'H0_unloop_b3_ctrl', 'H4_msar_4stream'
LIVE = {'raw_only': (), 'k4_only': (4,), 'full': (4, 8, 12)}

def config(vocab_sz, bos_id, eos_id):
    return dict(
        vocab=vocab_sz, bos_id=bos_id, eos_id=eos_id,
        hidden=80, inter=240, layers=12, heads=4, kv_heads=2, head_dim=20,
        sliding_window_size=64, d_rel=8, rel_extent=64,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(20), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        n_layers_per_attn_res_block=3, full_attn_every_n=6,
        loop_start=3, loop_end=9, loop_num_passes=1, loop_gate_rank=32,
        ngram_rows=4096,
        checkpoint_loop=False, split_checkpoint_loop=False,
    )

def taps(model):
    for mod in (model.msar_initial, *model.msar_writes):
        for tap in mod.taps:
            yield tap

def setup(cfg, arm, seed):
    model = stage.HydraStage5Inkling(cfg, H0 if arm == 'h0' else H4)
    model.init_weights(seed)
    if model.use_msar:
        for p in taps(model):
            assert p.count_nonzero() == 0
            if p.shape[0] not in LIVE[arm]:
                p.requires_grad_(False)
    opt = stage.HydraStage5Opt(model)
    actual = [id(p) for p in [opt.head, *opt.muon_params, *(p for g in opt.adam.param_groups for p in g['params'])]]
    assert len(actual) == len(set(actual)) and set(actual) == {id(p) for p in model.parameters() if p.requires_grad}
    assert set(map(id, opt.adam_params)) == {id(p) for g in opt.adam.param_groups for p in g['params']}
    return model, opt

def preflight():
    cfg = config(2048, 2044, 2045)
    x = torch.arange(64) + 12
    x[24] = cfg['eos_id']
    cu, _ = MB.doc_boundaries(x[None], cfg['eos_id'])
    counts = {}
    for seed in (42, 43):
        ref, _ = setup(cfg, 'full', seed)
        ref_params = dict(ref.named_parameters())
        with torch.no_grad():
            expected = ref.hidden(x, cu)
        for arm in LIVE:
            m, opt = setup(cfg, arm, seed)
            frozen = {id(p) for p in taps(m) if p.shape[0] not in LIVE[arm]}
            assert len(list(taps(m))) == 72 and len(frozen) == 24 * (3-len(LIVE[arm]))
            assert dict(m.named_parameters()).keys() == ref_params.keys()
            for name, p in m.named_parameters():
                assert torch.equal(p, ref_params[name])
                assert p.requires_grad == (ref_params[name].requires_grad and id(p) not in frozen)
            h = m.hidden(x, cu)
            assert torch.equal(h, expected)
            opt.zero_grads()
            F.cross_entropy(F.linear(h, m.lm_head.weight), x.roll(-1)).backward()
            grad = m.lm_head.weight.grad.detach().clone()
            m.lm_head.weight.grad = None
            opt.step(lr=.02/6, adam_lr=.008/6, gW_full_or_pad=grad, head_works_list=[], mom_cd_frac=0.)
            opt.sync_fp32_to_model()
            for p in taps(m):
                if id(p) in frozen:
                    assert p.grad is None and p.count_nonzero() == 0
                else:
                    assert p.count_nonzero() > 0
            counts[arm] = dict(total=sum(p.numel() for p in m.parameters()), live=sum(p.numel() for p in m.parameters() if p.requires_grad), frozen_tap_tensors=len(frozen))
    print('PASS synthetic shared init, optimizer membership, logits-equivalent hidden states, and frozen/live step checks', counts, flush=True)
    return counts

def one(panel_name, panel, arm, seed, sched):
    vocab_sz, bos_id, eos_id, tr_ids, tr_w, val_packs = panel
    start = time.perf_counter()
    model, opt = setup(config(vocab_sz, bos_id, eos_id), arm, seed)
    train_start = time.perf_counter()
    model.train()
    for step_i, win_idxs in enumerate(sched, 1):
        frac = step_i / float(STEPS)
        if step_i <= 6:
            mult = step_i / 6.0
        elif frac < 0.78:
            mult = 1.0
        else:
            mult = max(0.0, 1.0 - ((frac - 0.78) / 0.22))
        lr = 0.020 * mult
        adam_lr = 0.008 * mult
        mom_cd = max(0.0, (frac - 0.78) / 0.22)

        xs = [tr_ids[int(wi) * T : int(wi) * T + T] for wi in win_idxs]
        ys = [tr_ids[int(wi) * T + 1 : int(wi) * T + T + 1] for wi in win_idxs]
        ws = [tr_w[int(wi) * T + 1 : int(wi) * T + T + 1] for wi in win_idxs]
        x_2d = torch.from_numpy(np.stack(xs, axis=0))
        cu_tr, _ = MB.doc_boundaries(x_2d, eos_id=eos_id)
        x_t = x_2d.reshape(-1)
        y_t = torch.from_numpy(np.concatenate(ys))
        w_t = torch.from_numpy(np.concatenate(ws))

        opt.zero_grads()
        h = model.hidden(x_t, cu_tr)
        logits = F.linear(h.float(), model.lm_head.weight.float())
        loss = (F.cross_entropy(logits, y_t, reduction="none") * w_t).sum() / w_t.sum().clamp(min=1.0)
        loss.backward()
        gW = model.lm_head.weight.grad.detach().clone()
        model.lm_head.weight.grad = None
        opt.step(lr=lr, adam_lr=adam_lr, gW_full_or_pad=gW, head_works_list=[], mom_cd_frac=mom_cd)

    opt.sync_fp32_to_model()
    eval_start = time.perf_counter()
    if model.use_msar:
        for p in taps(model):
            assert bool(p.count_nonzero()) == (p.shape[0] in LIVE[arm])
    model.eval()
    details = {}
    repo_bpb = {}
    tot_nats, tot_bytes = 0.0, 0.0
    with torch.no_grad():
        for repo, (v_ids, arg_mask, nb) in val_packs.items():
            x_v = torch.from_numpy(v_ids[:-1])
            y_v = torch.from_numpy(v_ids[1:])
            is_arg = arg_mask[1:]
            if not is_arg.any() or nb <= 0:
                raise ValueError(f"[{panel_name}] no scorable tool arguments for {repo}")
            cu_v, _ = MB.doc_boundaries(x_v.unsqueeze(0), eos_id=eos_id)
            h_v = model.hidden(x_v, cu_v)
            lg_v = F.linear(h_v.float(), model.lm_head.weight.float())
            nll = F.cross_entropy(lg_v, y_v, reduction="none").numpy()
            nats = float(nll[is_arg].sum(dtype=np.float64))
            repo_bpb[repo] = (nats / math.log(2.0)) / nb
            details[repo] = dict(nats=nats, scored_bytes=int(nb), arg_tokens=int(is_arg.sum()), bpb=repo_bpb[repo])
            tot_nats += nats
            tot_bytes += nb
    vb = (tot_nats / math.log(2.0)) / tot_bytes
    end = time.perf_counter()
    return dict(bpb=vb, nats=tot_nats, scored_bytes=int(tot_bytes), repos=details, wall_seconds=dict(total=end-start, train=eval_start-train_start, eval=end-eval_start))

def save(name, obj):
    temp = OUT / (name+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(OUT / name)

def main():
    checks = preflight()
    save('synthetic.json', checks)
    if '--test-only' in sys.argv:
        return
    recorded = json.loads(STAGE.with_suffix('.json').read_text())
    doc = dict(caveat='Unpruned four-branch graphs: wall timings do not measure actual speed savings from pruning.', panels={}, runs={})
    if (OUT/'runs.json').exists():
        doc = json.loads((OUT/'runs.json').read_text())
    for panel_name, skip, split, den in [('s2',220,202604,3924), ('s3',480,202612,3491)]:
        if all(len(doc['runs'].get(f'{panel_name}_{seed}', {}).get('arms', {})) == 4 for seed in (42,43)):
            continue
        start = time.perf_counter()
        panel = stage.load_train_panel_eos(panel_name, skip, 240, 14, split)
        n_win = (len(panel[3])-1)//T
        assert sum(nb for _,_,nb in panel[5].values()) == den
        doc['panels'][panel_name] = dict(seconds=time.perf_counter()-start, train_windows=n_win, scored_bytes=den, config=config(*panel[:3]))
        for seed in (42,43):
            cell = f'{panel_name}_{seed}'
            rng = np.random.default_rng(seed+5555)
            sched = [rng.choice(n_win, size=B, replace=False) for _ in range(STEPS)]
            row = doc['runs'].setdefault(cell, dict(schedule=np.asarray(sched).tolist(), arms={}))
            assert row['schedule'] == np.asarray(sched).tolist()
            # Repeat H0 as well: archived file has cell BPB, but no per-repo values.
            for arm in ('full','raw_only','k4_only','h0'):
                if arm in row['arms']:
                    continue
                result = one(panel_name, panel, arm, seed, sched)
                row['arms'][arm] = result
                if arm in ('full','h0'):
                    archived = recorded[H4 if arm=='full' else H0][cell]
                    result['minus_recorded_bpb'] = result['bpb'] - archived
                assert not stage._DEV_EVENTS
                save('runs.json', doc)
                print(cell, arm, result['bpb'], result.get('minus_recorded_bpb'), result['wall_seconds'], flush=True)

if __name__ == '__main__':
    main()
