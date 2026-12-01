"""Offline held-TRAIN diagnostic: common 128-token scoring window, no fitting."""
import argparse
import json
from pathlib import Path
import sys

import torch
sys.path.append('/task')
from nanotb import score


def run(short, long, held, out):
    torch.set_num_threads(1)
    for seed in (19, 31):
        for scaled in (False, True):
            name = f'{seed}-{int(scaled)}'
            common = []
            for length, root in [(128, short), (256, long)]:
                ck = root/name
                dst = out/f'{length}-{name}'
                dst.mkdir()
                config = json.loads((ck/'config.json').read_text())
                assert config['context'] == length
                (dst/'config.json').write_text(json.dumps(dict(config, context=128)))
                for file in ('model.pt', 'tokenizer.json'):
                    (dst/file).symlink_to((ck/file).resolve())
                old = json.loads((ck/'score.json').read_text())
                new = score.worker(str(root/'code'), str(dst), str(held), 0, 1, str(dst/'score.json'), device=torch.device('cpu'))
                assert new['bytes_args'] == old['bytes_args'] == 26233 and new['sessions'] == old['sessions'] == 4
                assert new['causal']['ok'] and not new['roundtrip_failures'] and not new['offset_failures']
                if length == 128:
                    assert new['bits_args'] == old['bits_args']
                common.append(new['bits_args']/new['bytes_args'])
            native = old['bits_args']/old['bytes_args']
            print(json.dumps(dict(seed=seed, scaled=scaled, train128_eval128=common[0], train256_eval128=common[1], train256_eval256=native, training_delta=common[1]-common[0], window_delta=native-common[1])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('short', 'long', 'held', 'out'):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
