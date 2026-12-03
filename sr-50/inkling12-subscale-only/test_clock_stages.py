"""Exercise the actual max_steps=0 path on two CPU ranks and rescore the checkpoint.

Arguments: train-only fixture data directory, disjoint train-only score JSONL,
new output directory. No switches replace the wall-clock controller or stage loader.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main(data, fixture, out):
    recipe = Path(__file__).resolve().parent/'recipe'
    out.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', GLOO_SOCKET_IFNAME='lo', NANOTB_MODE='speedrun')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    flags = ('--max_steps 0 --target_train_wall 65 --post_reserve_s 4 --compile 0 '
             '--seq_len 512 --batch 2 --hidden 32 --heads 2 --kv_heads 1 --head_dim 16 '
             '--mlp_dim 96 --d_rel 4 --rel_extent 16 --sliding_window 16 --tok_fit_docs 24 '
             '--target_vocab 1024 --tok_fit_slice_toks 512 --holdout_docs 4 --log_every 3').split()
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
           f'--master-port={port}', '--nproc_per_node=2', str(recipe/'train.py'),
           '--data', str(data), '--out', str(out/'checkpoint'), *flags]
    with (out/'train.log').open('x') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    cfg = json.loads((out/'checkpoint/config.json').read_text()); summary = cfg['train_summary']
    stages = [(s['T'], s['B'], s['steps']) for s in summary['stages']]
    assert [(t,b) for t,b,_ in stages] == [(256,4),(512,2),(512,4)] and all(s>0 for _,_,s in stages), stages
    assert cfg['model']['layers'] == 12 and cfg['model']['loop_num_passes'] == 1
    sys.path.append('/task')
    from nanotb import score
    scored = score.run(str(recipe), str(out/'checkpoint'), str(fixture), str(out/'score.json'),
                       gpus=0, max_window=128, causal=True, stateless=True, tta=False)
    checks = {k:scored[k] for k in ('offsets_check','roundtrip_check','causal_check','stateless_check')}
    assert all(checks.values()) and not scored['stateless']['skipped'] and scored['bytes_tool_args'] > 0
    report = dict(stage_T_B_steps=stages, steps=summary['steps'], wall_s=summary['wall_s'],
                  clock_s=summary['clock_s'], swa=summary['swa'], bytes_tool_args=scored['bytes_tool_args'], checks=checks)
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n'); print(report, flush=True)


if __name__ == '__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
