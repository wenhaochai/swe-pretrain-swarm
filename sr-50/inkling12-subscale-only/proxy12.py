"""Probe the exact parent/trial model sources at reduced width. Never packaged."""
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import multiprocessing as mp
from pathlib import Path
import sys


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def one(arm, folder, harness, seed, spec, lens, train, panel):
    # Each arm gets a fresh interpreter: do not share kernel modules across roots.
    import torch
    sys.path.insert(0, str(folder))
    model = load('study_model', folder/'model.py')
    optim = load('study_optimizer', folder/'optim_zero1.py')
    sys.path.insert(0, str(harness))
    # run.py imports a proxy recipe at module initialization. Its training loop
    # is reused; explicitly bind the actual model and optimizer below.
    import run as R
    R.M, R.O = model, optim
    torch.set_num_threads(1)
    cfg = dict(layers=12, loop_num_passes=1, loop_start=3, loop_end=9, n_layers_per_attn_res_block=3)
    return R.run_arm_seed(arm, cfg, seed, spec, lens, train, panel, 100)


def main(harness, parent, child, out):
    import json
    import hashlib
    assert (parent/'optim_zero1.py').read_bytes() == (child/'optim_zero1.py').read_bytes()
    out.mkdir()
    sys.path.insert(0, str(harness))
    import gain_factors as G
    spec, lens, train, panels, scales, audit = G.prepare(skip_panels=9)
    G.R.save(out/'panel.json', audit)
    pairs = []
    arms = [('parent', parent), ('gain', child)]
    for seed in range(52, 56):
        i = (seed-52)//2
        # One task per child prevents sys.modules or proxy patches crossing arms.
        with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1, mp_context=mp.get_context('spawn')) as pool:
            jobs = [pool.submit(one, a, d, harness, seed, spec, lens, train, panels[i]) for a,d in arms]
            rows = [j.result() for j in jobs]
        assert rows[1]['n_params'] - rows[0]['n_params'] == 2*12*64
        for r in rows:
            r['span_bpb'] = r['swa_arg'] * scales[i]
            G.R.save(out/f"{r['arm']}-{seed}.json", r)
        a,b = [r['span_bpb'] for r in rows]
        pairs.append(dict(seed=seed, panel='AB'[i], parent=a, gain=b, delta=b-a))
        print(pairs[-1], flush=True)
    G.R.save(out/'results.json', dict(pairs=pairs, panel_audit=audit, strict_wins=sum(p['delta']<0 for p in pairs),
        mean_delta=sum(p['delta'] for p in pairs)/4, model_sha256={a:hashlib.sha256((d/'model.py').read_bytes()).hexdigest() for a,d in arms}))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main(*(Path(p).resolve() for p in sys.argv[1:]))
