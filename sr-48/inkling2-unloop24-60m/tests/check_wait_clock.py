"""Run a real CPU trainer with a fixed delay outside clock.start/stop. No dev access."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as T

root = Path(tempfile.mkdtemp(prefix='sr48-wall-'))
fixture = root / 'fixture'
fixture.mkdir()
(fixture / 'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
tokens, offsets = T.load_source_tokens('/data/train')
ends = []
with (fixture / 'tokens.bin').open('xb') as f:
    for a, b in offsets[:64]:
        piece = tokens[a:min(b, a + 2048)]
        start = f.tell() // 4
        piece.tofile(f)
        ends.append([start, start + len(piece)])
np.save(fixture / 'offsets.npy', np.asarray(ends, dtype=np.int64))
mode = sys.argv[1]
assert mode in ('wall', 'steps')
fetch = T.StageLoader.next

def delayed(self, device):
    if T.clock._S is not None and T.clock.steps() > 0:
        time.sleep(.7)
    return fetch(self, device)

T.StageLoader.next = delayed
out = root / mode
sys.argv = [sys.argv[0], '--data', str(fixture), '--out', str(out), '--target_train_wall', '30',
            '--max_steps', '0' if mode == 'wall' else '3', '--hidden', '32', '--mlp_dim', '96',
            '--heads', '2', '--kv_heads', '1', '--head_dim', '16', '--d_rel', '4', '--rel_extent', '16',
            '--sliding_window', '16', '--seq_len', '64', '--batch', '2', '--target_vocab', '512',
            '--tok_fit_docs', '16', '--use_extra_dsir', '0', '--compile', '0', '--val_docs', '0',
            '--seen_eval_docs', '0', '--swa_every', '4', '--meta_timeout_s', '1', '--log_every', '4']
T.main()
s = json.loads((out / 'config.json').read_text())['train_summary']
assert s['schedule_basis'] == ('loop_wall' if mode == 'wall' else 'train_clock')
if mode == 'steps':
    assert s['steps'] == 3 and abs(s['schedule_elapsed_s'] - s['clock_s']) < .01
else:
    assert s['steps'] > 1 and s['schedule_elapsed_s'] >= s['clock_s'] + .69 * (s['steps'] - 1)
print('CHECK', mode, {k:s[k] for k in ('steps','clock_s','schedule_elapsed_s','wall_s')})
