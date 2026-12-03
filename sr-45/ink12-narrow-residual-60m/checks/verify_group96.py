"""Gate a local fixed-width grouping comparison before scoring either export."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def signature(arm, group, width):
    cfg = json.loads((arm / 'config.json').read_text())
    m, s = cfg['model'].copy(), cfg['train_summary']
    assert m.pop('n_layers_per_attn_res_block') == group, arm
    assert (m['hidden'], m['inter'], m['seq_len'], m['loop_num_passes']) == (width, 3 * width, 256, 1), arm
    assert (s['steps'], s['total_tokens']) == (96, 49152), (arm, s['steps'], s['total_tokens'])
    assert [(v['T'], v['B'], v['steps']) for v in s['stages']] == [(256, 2, 96)], arm
    assert not s['swa']['enabled'] and s['swa']['winner'] == 'raw_final', arm
    log = arm.with_name(arm.name + '.log').read_text()
    schedule = re.findall(r'^step=\s*(\d+) .*? lr=(\S+) af=(\S+) mcd=(\S+)', log, re.M)
    assert [int(r[0]) for r in schedule] == [1, *range(8, 97, 8)], arm
    digest = hashlib.sha256((arm / 'custom_tok.json').read_bytes()).hexdigest()
    return m, s['selection'], s['probe_counts'], s['conj_stats'], schedule, digest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms', nargs=2, type=Path)
    p.add_argument('--groups', nargs=2, type=int, default=(3, 6))
    p.add_argument('--width', type=int, choices=(112, 128), default=112)
    args = p.parse_args()
    a, b = [signature(arm, group, args.width) for arm, group in zip(args.arms, args.groups)]
    assert a == b, 'Mismatched model settings, data summaries, schedule or tokenizer'
    print(f'96 updates / 49152 tokens matched; 13 schedule samples; tokenizer sha256={a[-1]}')
