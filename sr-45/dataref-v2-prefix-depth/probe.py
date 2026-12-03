"""Train one broadened mask; never initialize from the two evaluation controls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

here = Path(__file__).resolve().parent
old, out, fit, scorer = map(Path, sys.argv[1:5]); seed = int(sys.argv[5]); out.mkdir(exist_ok=False)
def run(script, *args, **kw):
    subprocess.run([sys.executable, '-IBu', str(script), *map(str,args)], check=True, **kw)
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', NANOTB_TRAIN_SECONDS='8400')
src=out/'src'; run(here.parent/'dataref-v2-prefix-15m/build.py', '/opt/start/data_ref',src,'partial')
# Reuse only the consumed-batch tracing from the previous trainer, after verifying its entire remainder.
f=src/'train.py'; traced=(old/'src/partial/train.py').read_text(); plain=f.read_text(); a=traced.index('                if step_idx > 0:\n                    assert ids.device.type'); b=traced.index('t_frac_cur])\n',a)+len('t_frac_cur])\n'); assert traced[:a]+traced[b:]==plain
start='                start = (sf + 1) // 2\n'; assert traced.count(start)==1
f.write_text(traced.replace(start,'                start = 1\n'))
new=out/'early'; late=old/'partial'; native=old/'control'
with (out/'train.log').open('x') as log:
    run(f,'--data',fit,'--out',new,'--seed',seed,*'--max_steps 32 --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4'.split(),stdout=log,stderr=subprocess.STDOUT)
configs=[json.loads((d/'config.json').read_text()) for d in (late,new)]; assert configs[0]['model']==configs[1]['model']; assert (late/'custom_tok.json').read_bytes()==(new/'custom_tok.json').read_bytes()
for key in ('selection','probe_counts','conj_stats'): assert configs[0]['train_summary'][key]==configs[1]['train_summary'][key]
for c in configs:
    m,=c['train_summary']['members']; assert (m['steps'],m['total_tokens'])==(32,16384) and [(s['T'],s['B'],s['steps']) for s in m['stages']]==[(256,2,32)]
counts=np.zeros(2,dtype=int); affected=0
for i in range(1,33):
    name=f'batch-{i:03d}.npz'
    with np.load(late/name) as x,np.load(new/name) as y:
        assert x['digest'].item()==y['digest'].item() and np.array_equal(x['sched'],y['sched']); xv,yv=(z['valid'].astype(bool) for z in (x,y)); add=yv & ~xv
        assert not (xv & ~yv).any() and np.array_equal(x['cat'][xv],y['cat'][xv]); cats=y['cat'][add]; assert np.isin(cats,[6,7]).all(); counts+=[(cats==6).sum(),(cats==7).sum()]; affected+=int(add.any())
assert counts.sum()>0; print('Additional category 6/7 counts:',counts,'in',affected,'updates')
for panel in ('original','transfer'):
    ref=json.loads((old/(panel+'.json')).read_text()); skip=['--skip-middle-sha256',ref['skipped_panel_sha256']] if panel=='transfer' else []; dest=out/(panel+'.json')
    run(scorer,'--fit',fit,'--code',src,'--out',dest,'--fresh-middle',*skip,new,native,late); result=json.loads(dest.read_text()); assert result['arms']==list(map(str,(new,native,late))) and result['bpb'][1:]==ref['bpb']
    for k in ('arg_bytes','repos','panel_sha256')+(('skipped_panel_sha256','skipped_repos') if skip else ()): assert result[k]==ref[k]
print('Both frozen v2 controls reproduced on both panels, seed',seed)
