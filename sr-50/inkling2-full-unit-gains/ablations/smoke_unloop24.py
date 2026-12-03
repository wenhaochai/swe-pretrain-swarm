"""Exercise all optional trunk paths in a tiny 24-layer model. No artifacts go in recipe/."""
import gzip
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.append('/task')
from nanotb import judge, score

recipe = Path(__file__).resolve().parents[1] / 'recipe'
root = Path(tempfile.mkdtemp(prefix='sr50-unloop-smoke-'))
train = root / 'data/train'
train.mkdir(parents=True)
source = Path('/data/train')
offsets = np.load(source / 'offsets.npy', mmap_mode='r')
rows = offsets[:24] if offsets.ndim == 2 else offsets[:25]
np.save(train / 'offsets.npy', rows)
np.memmap(source / 'tokens.bin', dtype=np.uint32, mode='r')[:int(rows.reshape(-1)[-1])].tofile(train / 'tokens.bin')
with gzip.open(source / 'sessions.jsonl.gz', 'rb') as src, gzip.open(train / 'sessions.jsonl.gz', 'wb') as dst:
    dst.writelines(itertools.islice(src, 24))
    # Score on different train sessions, not the fixture used by train.py.
    sessions = [json.loads(s) for s in itertools.islice(src, 2)]
(root / 'data/tokenizer').symlink_to('/task/tokenizer')
judge.check_submission(str(recipe))
assert json.loads((recipe / 'budget.json').read_text()) == {'test_time_adaptation': False}
flags = '''--hidden 32 --heads 2 --head_dim 16 --kv_heads 1 --mlp_dim 96
--d_rel 4 --rel_extent 16 --sliding_window 16 --seq_len 512 --batch 2 --stage3_double_batch 1
--target_vocab 1024 --tok_fit_docs 24 --tok_fit_slice_toks 512 --max_steps 10
--swa_every 2 --swa_start 0.50 --pema_every 2 --val_docs 4 --compile 0 --log_every 2
--sublayer_scale 1 --k_rms_norm 1 --dense_ve 1 --use_smear 1'''.split()
import socket
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1', f'--master-port={port}', '--nproc_per_node=2', str(recipe / 'train.py'), '--data', str(root / 'data'), '--out', str(root / 'out'), *flags]
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NANOTB_MODE='speedrun')
print(f'Smoke artifacts: {root}', flush=True)
subprocess.run(cmd, check=True, timeout=600)
cfg = json.loads((root / 'out/config.json').read_text())
assert [cfg['model'][k] for k in ('layers','n_layers_per_attn_res_block','loop_num_passes')] == [24,6,1]
assert all(cfg['model'][k] for k in ('checkpoint_loop','sublayer_scale','k_rms_norm','dense_ve','use_smear','use_split_band_fa'))
assert len(cfg['train_summary']['stages']) == 3
fixture = root / 'score_sessions.jsonl'
with fixture.open('x') as f:
    for s in sessions:
        # Bound CPU scorer runtime, retaining one complete assistant tool call.
        end = s['text'].index('<|eot_id|>', s['text'].index('</tool_call>')) + len('<|eot_id|>')
        start = s['text'].rindex('<|start_header_id|>assistant', 0, end)
        print(json.dumps({'id': s['id'], 'text': s['text'][max(0, start - 256):end]}), file=f)
res = score.run(str(recipe), str(root / 'out'), str(fixture), str(root / 'score.json'), gpus=0, max_window=128, causal=True, stateless=True, tta=False)
assert res['bytes_tool_args'] > 0 and not res['stateless']['skipped']
for k in ('offsets_check','roundtrip_check','causal_check','stateless_check'):
    assert res[k], (k,res[k])
print({k:res[k] for k in ('causal','stateless','scored_tokens','offsets_check','roundtrip_check')}, flush=True)
