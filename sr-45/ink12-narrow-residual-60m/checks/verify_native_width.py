"""Check a fixed-step native width comparison; LR scales as 1/sqrt(width)."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def signature(arm, width, steps):
    cfg = json.loads((arm / 'config.json').read_text())
    m, s = cfg['model'].copy(), cfg['train_summary']
    assert (m.pop('hidden'), m.pop('inter'), m['n_layers_per_attn_res_block']) == (width, 3 * width, 3)
    assert (s['steps'], s['total_tokens']) == (steps, 512 * steps), arm
    assert [(v['T'], v['B'], v['steps']) for v in s['stages']] == [(256, 2, steps)]
    assert not s['swa']['enabled'] and s['swa']['winner'] == 'raw_final'
    tok = hashlib.sha256((arm / 'custom_tok.json').read_bytes()).hexdigest()
    log = arm.with_name(arm.name + '.log').read_text()
    schedule = re.findall(r'^step=\s*(\d+).*? lr=(\S+) af=(\S+) mcd=(\S+)', log, re.M)
    assert [int(row[0]) for row in schedule] == [1, *range(8, steps + 1, 8)]
    return (m, s['selection'], s['probe_counts'], s['conj_stats'], tok), schedule


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('wide', type=Path)
    p.add_argument('narrow', type=Path)
    p.add_argument('--steps', type=int, choices=(48, 96), default=96)
    a = p.parse_args()
    wide, ws = signature(a.wide, 128, a.steps)
    narrow, ns = signature(a.narrow, 112, a.steps)
    assert wide == narrow, 'Model settings, data summaries or tokenizer differ'
    for (i, lr, af, mcd), (j, nlr, naf, nmcd) in zip(ws, ns):
        assert (i, af, mcd) == (j, naf, nmcd)
        # Logs round LR to five decimals independently in each arm.
        assert abs(float(nlr) - float(lr) * math.sqrt(128 / 112)) < 1.1e-5, i
    print(f'Matched {a.steps} updates, {len(ws)} schedule samples, tokenizer sha256={wide[-1]}')
