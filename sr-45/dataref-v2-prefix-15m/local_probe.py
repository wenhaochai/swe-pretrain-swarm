"""Run local-only matched v2 diagnostics; never package their instrumentation or outputs."""
from pathlib import Path
import json
import os
import subprocess
import sys

here = Path(__file__).resolve().parent
old = here.parent / 'dataref-prefix-15m'
out, fit, scorer = map(Path, sys.argv[1:4]); seed = int(sys.argv[4]); out.mkdir(exist_ok=False)

def run(script, *args, **kw):
    subprocess.run([sys.executable, '-IBu', str(script), *map(str,args)], check=True, **kw)

os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', NANOTB_TRAIN_SECONDS='8400')
anchor = '                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple\n'
trace = '''                if step_idx > 0:
                    assert ids.device.type == 'cpu' and world == 1
                    np.savez(os.path.join(args.out, f'batch-{step_idx:03d}.npz'),
                             digest=hashlib.sha256(ids.numpy().tobytes() + tgt.numpy().tobytes()).hexdigest(),
                             cat=cat_tgt.numpy(), valid=valid.numpy(), sched=[lr_cur, af_cur, mom_cd_cur, t_frac_cur])
'''
(out/'src').mkdir()
for arm in ('control','partial'):
    src = out/'src'/arm
    run(here/'build.py', '/opt/start/data_ref', src, arm)
    trainer = src/'train.py'; text = trainer.read_text(); assert text.count(anchor)==1
    trainer.write_text(text.replace(anchor,anchor+trace))
    with (out/(arm+'.log')).open('x') as f:
        run(trainer, '--data', fit, '--out', out/arm, '--seed', seed, *'--max_steps 32 --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4'.split(), stdout=f, stderr=subprocess.STDOUT)
with (out/'exposure.json').open('x') as f: run(old/'verify_local_fit.py',out,stdout=f)
x=json.loads((out/'exposure.json').read_text()); assert x['added_argument_targets']>0; print(x)
original = '0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420'
for name, digest, count in [('original',original,16736),('transfer','05b01c6cc51d8a0c0411c0f1f394be65680d7ccb3fc02583e4a2ebb503872790',13584)]:
    panel = out/(name+'.json'); skip = ['--skip-middle-sha256',original] if name=='transfer' else []
    run(scorer,'--code',out/'src/control','--fit',fit,'--out',panel,'--fresh-middle',*skip,out/'control',out/'partial')
    p=json.loads(panel.read_text()); assert (p['repos'],p['arg_bytes'],p['panel_sha256'])==(32,count,digest)
    if skip: assert p['skipped_repos']==32 and p['skipped_panel_sha256']==original
print('Both locked panels and consumed labels verified, seed',seed)
