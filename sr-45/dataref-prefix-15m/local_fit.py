"""Build local-only trainers that record the actual training minibatches, not loader prefetch."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import build

root = Path(sys.argv[1]); root.mkdir(exist_ok=False)
anchor = '                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple\n'
trace = '''                if step_idx > 0:
                    assert ids.device.type == 'cpu' and world == 1
                    np.savez(os.path.join(args.out, f'batch-{step_idx:03d}.npz'),
                             digest=hashlib.sha256(ids.numpy().tobytes() + tgt.numpy().tobytes()).hexdigest(),
                             cat=cat_tgt.numpy(), valid=valid.numpy(), sched=[lr_cur, af_cur, mom_cd_cur, t_frac_cur])
'''
for arm in ('control', 'partial'):
    d = root / arm
    build(d, arm == 'partial')
    p = d / 'train.py'; src = p.read_text(); assert src.count(anchor) == 1
    p.write_text(src.replace(anchor, anchor + trace))
