"""Materialize a submission from the pinned, tracked reference (fresh destination only)."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1] / 'sr-16/exp08-a60m-inkling2-boundfull-unloop'
ELIG = '''        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True'''
PARTIAL = '''        if sf < L and s_idx >= 0:
            if sf > 1:
                start = (sf + 1) // 2
                region = slice(pos + start, pos + sf)
                tags = cats_mmap[a_lo + start:a_lo + sf]
                args_mask = (tags == 6) | (tags == 7)
                elig_tgt[region] = args_mask
                np.copyto(cats[region], tags, where=args_mask)
            elig_tgt[pos + sf:pos + L] = True'''


def build(dest, partial):
    dest.mkdir(parents=True, exist_ok=False)
    for f in [*sorted(REF.glob('*.py')), REF / 'budget.json']:
        if f.name != 'train.py':
            shutil.copyfile(f, dest / f.name)
            continue
        src = f.read_text()
        wall = '"--target_train_wall", type=float, default=3490.0'
        assert src.count(wall) == src.count(ELIG) == 1
        src = src.replace(wall, wall.replace('3490.0', '790.0'))
        if partial:
            src = src.replace(ELIG, PARTIAL)
        (dest / f.name).write_text(src)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=('control', 'partial'))
    p.add_argument('dest', type=Path)
    a = p.parse_args()
    build(a.dest, a.arm == 'partial')
