"""CPU diagnostic: expose the three native end-of-training candidates before selection."""
import argparse
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ink12-block6-probe'))
import train as native
import torch


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--out', required=True, type=Path)
    args, _ = p.parse_known_args()
    assert int(os.environ.get('WORLD_SIZE', '1')) == 1 and not torch.cuda.is_available()
    build = native._build_norm_swa_state_dict
    dirs = []

    def capture(plain, raw):
        norm = build(plain, raw)
        for name, state in [('raw', raw), ('plain', plain), ('norm', norm)]:
            arm = args.out.parent / name
            arm.mkdir()
            torch.save(state, arm / 'model.pt')
            dirs.append(arm)
        return norm

    native._build_norm_swa_state_dict = capture
    native.main()
    assert len(dirs) == 3
    for arm in dirs:
        for name in ['config.json', 'custom_tok.json']:
            shutil.copyfile(args.out / name, arm / name)


if __name__ == '__main__':
    main()
