"""CPU integration check. Run with python -I -B check_stack.py (TRAIN data only)."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
PARENT = REPO / 'sr-45/temp-range'
CHILD = REPO / 'sr-45/owned-logits'
ATOL = 1e-4  # Causality only. Cross-implementation comparison has zero tolerance.


def probe(code, ckpt, output):
    import torch
    sys.path.append('/task')
    from nanotb.score import load_model
    torch.set_num_threads(2)
    model = load_model(str(code), str(ckpt), torch.device('cpu'))
    import rendercopy as rc
    for name in ('pointer', 'rendercopy', 'online_temp'):
        assert Path(sys.modules[name].__file__).resolve().parent == code
    assert model.pointer is not None and model.bonus is not None
    assert model.dyn_cfg['temperature'] == {'beta': 1., 'adaptive': True}

    def document(word):
        line = '"' + word + '"\n'
        sp = model.tok.special_tokens
        # Repeated matches in the JSON-escaped view of a *completed* span.
        return ([sp['<tool_response>']] + model.tokenize(line * 5) +
                [sp['</tool_response>'], model._enter_id] +
                model.tokenize(json.dumps(line * 3)[1:-1]))

    a, b = document('lamp'), document('fork')
    rows = [a + [model.eos_id] + b, b + [model.eos_id] + a]
    x = torch.tensor(rows)
    assert x.shape[1] <= model.context
    candidates = []
    cuts = []
    for row in rows:
        pos, ids, f = rc.candidates(row, model.tok, eos_id=model.eos_id)
        # Column 4 is log1p(number of matching rendered occurrences). Check
        # each document has actual repeated matches, not duplicate padding IDs.
        repeated = pos[(f[:, :, 4] > np.log(2) + 1e-5).any(axis=1)]
        eos = row.index(model.eos_id)
        before, after = repeated[repeated < eos], repeated[repeated > eos]
        assert before.size and after.size
        candidates.append(int(repeated.size))
        cuts.append((int(before[len(before)//2])+1, int(after[len(after)//2])+1))

    snapshots = {'input': x.numpy()}
    worst = 0.
    def close(got, want):
        nonlocal worst
        torch.testing.assert_close(got, want, rtol=0., atol=ATOL)
        worst = max(worst, (got-want).abs().max().item())

    for B in (1, 2):
        batch = x[:B]
        z = model.logits(batch)
        assert z.shape == (*batch.shape, model.model.c['vocab']) and torch.isfinite(z).all()
        snapshots[f'B{B}'] = z.numpy().copy()
        for side in (0, 1):
            alt = batch.clone()
            for r in range(B):
                alt[r, cuts[r][side]:] = model.eos_id
            edited = model.logits(alt)
            for r in range(B):
                n = cuts[r][side]
                close(edited[r,:n], z[r,:n])
            snapshots[f'B{B}_suffix{side}'] = edited.numpy().copy()
        alt = batch.clone()
        for r in range(B):
            alt[r,:rows[r].index(model.eos_id)] = model._leave_id
        edited = model.logits(alt)
        for r in range(B):
            n = rows[r].index(model.eos_id) + 1
            close(edited[r,n:], z[r,n:])
        snapshots[f'B{B}_history'] = edited.numpy().copy()

    # Negative controls: all three features must change the public output.
    full = model.logits(x[:1])
    for attr in ('pointer', 'bonus'):
        saved = getattr(model, attr)
        setattr(model, attr, None)
        assert (full - model.logits(x[:1])).abs().max().item() > 1e-4, attr
        setattr(model, attr, saved)
    model.dyn_cfg['temperature'] = {'beta': 1., 'adaptive': False}
    assert (full - model.logits(x[:1])).abs().max().item() > 1e-4, 'adaptive scale'
    np.savez(output, **snapshots)
    print(f'{code.name}: repeated render query counts={candidates}, max prefix/reset delta={worst:.3g}', flush=True)


def main():
    preflight = runpy.run_path(str(REPO/'checks/sr-45-temp-range/preflight.py'))
    with tempfile.TemporaryDirectory(prefix='sr45-owned-stack-', dir='/tmp') as d:
        root = Path(d)
        data, ckpt = root/'data', root/'ckpt'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
                   NANOTB_ROOT='/task', NANOTB_TRAIN_SECONDS='900', OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', HF_HUB_OFFLINE='1', TMPDIR=d,
                   TORCHINDUCTOR_CACHE_DIR=str(root/'inductor'), TRITON_CACHE_DIR=str(root/'triton'),
                   TORCH_EXTENSIONS_DIR=str(root/'extensions'))
        for k in ('RANK','WORLD_SIZE','LOCAL_RANK','TORCHELASTIC_RUN_ID'):
            env.pop(k, None)
        def run(*args):
            subprocess.run([sys.executable, '-I', '-B', *map(str, args)], check=True, cwd=root, env=env, timeout=420)
        preflight['train_slice'](Path('/data'), data)
        run(PARENT/'train.py', '--data', data, '--out', ckpt, *preflight['FLAGS'], '--max_steps', 2,
            '--temp_fit_docs', 0, '--temp_confirm_docs', 0)
        cfgpath = ckpt/'config.json'
        cfg = json.loads(cfgpath.read_text())
        assert cfg['train_summary']['steps'] == 2 and (ckpt/'pointer.pt').is_file()
        # Install a deterministic bonus in this ephemeral fixture only. Preserve
        # the native fitted pointer and LM, and load exactly the same files twice.
        import torch
        bonus = runpy.run_path(str(PARENT/'rendercopy.py'))['Bonus']()
        with torch.no_grad():
            for p in bonus.parameters():
                p.zero_()
        cfg['rendercopy_bonus'] = {k:v.tolist() for k,v in bonus.state_dict().items()}
        cfg['dyn_eval']['temperature'] = {'beta': 1., 'adaptive': True}
        cfgpath.write_text(json.dumps(cfg))
        for code in (PARENT, CHILD):
            run(SCRIPT, '--probe', code, ckpt, root/(code.name+'.npz'))
        with np.load(root/(PARENT.name+'.npz')) as parent, np.load(root/(CHILD.name+'.npz')) as child:
            assert set(parent.files) == set(child.files)
            for k in parent.files:
                a, b = parent[k], child[k]
                assert a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(), k
                np.testing.assert_array_equal(a, b, err_msg=k)
        print('PASS: exactly equal parent/child logits for B=1 and B=2, including all perturbations.')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--probe']:
        probe(*map(Path, sys.argv[2:]))
    else:
        main()
