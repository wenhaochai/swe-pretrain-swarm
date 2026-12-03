"""Run two CPU ranks and score the resulting Fourier control on disjoint train sessions."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main(recipe, data, fixture, out):
    out.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', GLOO_SOCKET_IFNAME='lo',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', NANOTB_MODE='speedrun', PYTHONDONTWRITEBYTECODE='1')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    flags = ('--max_steps 3 --batch 2 --seq_len 128 --hidden 64 --mlp_dim 128 '
             '--heads 4 --kv_heads 2 --head_dim 16 --sliding_window 32 --d_rel 8 '
             '--rel_extent 64 --fourier_rel_near 8 --fourier_rel_freqs 4 --hydra_rows 128 '
             '--hydra_head_dim 8 --target_vocab 1024 --tok_fit_docs 24 --tok_fit_slice_toks 512 '
             '--val_docs 2 --seen_eval_docs 1 --compile 0 --log_every 1').split()
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
           f'--master-port={port}', '--nproc_per_node=2', str(recipe/'train.py'),
           '--data', str(data), '--out', str(out/'checkpoint'), *flags]
    with (out/'train.log').open('x') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    cfg = json.loads((out/'checkpoint/config.json').read_text()); m = cfg['model']; s = cfg['train_summary']
    assert (m['layers'],m['loop_num_passes'],bool(m['sublayer_scale'])) == (18,1,False)
    assert s['steps'] == 3 and s['total_tokens'] > 0 and s['logical_visits'] == 18
    import torch
    torch.set_num_threads(1)
    state = torch.load(out/'checkpoint/model.pt', map_location='cpu', weights_only=True)
    assert not any(k.endswith(('post_attn_scale','post_mlp_scale')) for k in state)
    assert all(t.isfinite().all() for t in state.values())
    sys.path.append('/task')
    from nanotb import score
    r = score.run(str(recipe), str(out/'checkpoint'), str(fixture), str(out/'score.json'),
                  gpus=0, max_window=128, causal=True, stateless=True, tta=False)
    checks = {k:r[k] for k in ('offsets_check','roundtrip_check','causal_check','stateless_check')}
    assert all(checks.values()) and not r['stateless']['skipped'] and r['bytes_tool_args'] > 0
    report = dict(steps=s['steps'], total_tokens=s['total_tokens'], tensor_count=len(state),
                  logical_visits=s['logical_visits'], cpu_train_wall_s=s['wall_s'],
                  bytes_tool_args=r['bytes_tool_args'], checks=checks, flags=flags)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(report, flush=True)


if __name__ == '__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
