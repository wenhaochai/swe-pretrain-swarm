"""Two-rank CPU integration of the actual control and patched recipes on TRAIN excerpts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture', type=Path)
    p.add_argument('work', type=Path, help='new scratch directory (not the submission directory)')
    a = p.parse_args()
    src = Path(__file__).resolve().parent
    data, work = a.fixture.resolve(), a.work.resolve()
    work.mkdir(exist_ok=False)
    flags = ['--data', str(data), '--seed', '0', '--steps', '8', '--setup_workers', '2',
             '--batch', '2', '--seq_len', '512', '--stage3_double_batch', '0', '--layers', '2',
             '--hidden', '64', '--mlp_dim', '96', '--heads', '4', '--kv_heads', '4',
             '--head_dim', '16', '--rope_dim', '8', '--window_schedule', '64,-1',
             '--target_vocab', '1024', '--tok_fit_docs', '16', '--tok_fit_slice_toks', '768',
             '--val_holdout_docs', '2', '--holdout_docs', '8', '--swa_start', '0.5',
             '--swa_count_target', '3', '--warmup_steps', '2', '--mtp_cap', '64',
             '--ce_chunk', '128', '--smem_ce', '0', '--compile', '0', '--log_every', '1']
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'GLOO_SOCKET_IFNAME': 'lo',
           'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'NANOTB_TRAIN_SECONDS': '900'}
    rows = {}
    for arm in ('control', 'treatment'):
        arm_src = work / arm
        if arm == 'control':
            shutil.copytree(src/'control', arm_src, ignore=shutil.ignore_patterns('__pycache__'))
        else:
            subprocess.run([sys.executable, '-I', str(src/'make_treatment.py'), str(arm_src)], check=True)
            assert (arm_src/'train.py').read_bytes() == (work/'control/train.py').read_bytes()
        out, log = work/(arm+'-out'), work/(arm+'.log')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        cmd = [sys.executable, '-I', '-m', 'torch.distributed.run', '--master-addr=127.0.0.1',
               f'--master-port={port}', '--nproc-per-node=2', str(arm_src/'train.py'), '--out', str(out), *flags]
        with log.open('x') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=True, timeout=360)
        text = log.read_text()
        config = json.loads((out/'config.json').read_text())
        summary = config['train_summary']
        assert summary['steps'] == 8 and summary['total_tokens'] == 8192, summary
        records = list(map(json.loads, (out/'clock.jsonl').read_text().splitlines()))
        assert records[0]['world_size'] == 2 and len([r for r in records if 'step' in r]) == 8
        ids = re.findall(r'update=(\d+) rank0_ids_sha256=(\w+)', text)
        stages = re.findall(r'^update=(\d+) stage=(\d+) lr=(\S+) loss=(\S+)', text, re.M)
        assert len(ids) >= 3 and len(stages) == 8 and {s[1] for s in stages} == {'1','2'}, (ids, stages)
        assert all(float(s[3]) > 0 and float(s[3]) < 100 for s in stages)
        assert summary['swa'].get('swa_count', 0) >= 2, summary
        # A fresh interpreter loads only the submitted scorer and exported artifacts.
        reload_code = '''import sys, torch; sys.path.insert(0,sys.argv[1]); import model
w=model.load(sys.argv[2],torch.device('cpu')); text='測定: λ🙂\\n<tool_call>{"x":1}</tool_call>'
t=w.tokenize(text); assert w.detokenize(t)==text and len(w.token_offsets(text))==len(t)
x=torch.tensor([t]); y=w.logits(x); assert torch.isfinite(y).all() and y.shape[:2]==x.shape
p=w.logits(x[:,:-3]); torch.testing.assert_close(y[:,:-3],p,atol=0.01,rtol=0.01)
w.logits(x.flip(1)); assert torch.equal(w.logits(x),y)
'''
        subprocess.run([sys.executable,'-I','-c',reload_code,str(arm_src),str(out)],check=True,env=env,timeout=90)
        source_id = re.search(r'doc_ids_sha256=([0-9a-f]{64})', text).group(1)
        assert summary['swa']['n_windows'] > 0 and summary['swa']['status'].startswith('selected_')
        rows[arm] = dict(source_ids_sha256=source_id, tokenizer_sha256=hashlib.sha256((out/'custom_tok.json').read_bytes()).hexdigest(),
                         id_fingerprints=ids, stages_lr_loss=stages, train_summary=summary)
    c, t = rows.values()
    assert c['source_ids_sha256'] == t['source_ids_sha256']
    assert c['tokenizer_sha256'] == t['tokenizer_sha256'] and c['id_fingerprints'] == t['id_fingerprints']
    assert [s[:3] for s in c['stages_lr_loss']] == [s[:3] for s in t['stages_lr_loss']]
    assert c['stages_lr_loss'][0][3] == t['stages_lr_loss'][0][3]
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
