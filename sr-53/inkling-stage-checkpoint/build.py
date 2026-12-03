"""Stage the policy on the pinned 12L, one-pass reference; do not modify the parent."""
import argparse
from pathlib import Path
from shutil import copyfile


def stage(src, out):
    train = (src / 'train.py').read_text()
    def insert(before, text):
        nonlocal train
        assert train.count(before) == 1, before
        train = train.replace(before, text+before)
    insert('import cuda_kernels as CK', 'from stage_ckpt import certified_shapes, enable_stage\n')
    insert('        train_dir = os.path.join(args.data, "train")', '''        certified = certified_shapes(args, stages, world, device, rank, run_peak_gpu_preflight)

''')
    # Keep parent warmup order/duplication when there is no certified shape; also warm
    # any distinct checkpoint route at an already-seen flattened token count.
    anchor = '            if nloc_s in seen_nloc:'
    insert(anchor, '''            enable_stage(model, args.checkpoint_loop, certified, T_s, B_s, world)
            nloc_s = (nloc_s, model.c['checkpoint_loop'])
''')
    insert('        base_bt = float(max(1, cur_T * cur_B))', '        enable_stage(model, args.checkpoint_loop, certified, cur_T, cur_B, world)\n')
    insert('                    cur_batch_mult = float(cur_T * cur_B) / base_bt', '                    enable_stage(model, args.checkpoint_loop, certified, cur_T, cur_B, world)\n')
    insert('                    "stages": stage_log,', '                    "certified_uncheckpointed_shapes": sorted(certified),\n')
    compile(train, 'train.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    for p in src.glob('*.py'):
        if p.name != 'train.py':
            copyfile(p, out / p.name)
    (out / 'train.py').write_text(train)
    copyfile(Path(__file__).with_name('stage_ckpt.py'), out / 'stage_ckpt.py')
    (out/'budget.json').write_text('{"seconds":3600,"test_time_adaptation":false}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    stage(a.src, a.out)
