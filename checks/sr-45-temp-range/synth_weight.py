"""Paired CPU-only TRAIN loss-weight ablation, registered in issue aa7e4c2."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from preflight import FLAGS, train_slice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('/data'))
    parser.add_argument('--reverse', action='store_true', help='registered 1.00 treatment on fresh seeds 71 and 97')
    args = parser.parse_args()
    seeds, weights = ((71, 97), (1.24, 1.00)) if args.reverse else ((31, 59), (1.24, 1.60))
    code = HERE.parents[1] / 'sr-45/temp-range'
    with tempfile.TemporaryDirectory(prefix='sr45-synth-pair-', dir='/tmp') as temp:
        root = Path(temp)
        data = root/'data'
        train_slice(args.data, data)
        def run(pair):
            seed, weight = pair
            work = root/f'{seed}-{weight}'
            work.mkdir(); out = work/'out'
            flags = list(FLAGS)
            flags[flags.index('--seed')+1] = str(seed)
            cmd = [sys.executable, '-I','-B',str(code/'train.py'),'--data',str(data),'--out',str(out),
                   *flags,'--w_args_synth',str(weight),'--max_steps','512']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
                       OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', NANOTB_ROOT='/task',
                       NANOTB_TRAIN_SECONDS='900', HF_HUB_OFFLINE='1', TMPDIR=str(work))
            p = subprocess.run(cmd, cwd=work, env=env, text=True, capture_output=True, timeout=600)
            if p.returncode: raise RuntimeError(p.stdout[-2000:]+p.stderr[-2000:])
            summary = json.loads((out/'config.json').read_text())['train_summary']
            assert summary['steps']==512 and summary['total_tokens']==512*256
            info = summary['temperature_calibration']; fit=info['fit']; conf=info['confirmation']
            assert len(fit['source_ids'])==len(conf['source_ids'])==16 and conf['scored_docs']>0
            assert not set(fit['source_ids']) & set(conf['source_ids'])
            winner=info['selected']; assert fit['bpb'][winner]==min(fit['bpb'].values())
            row=dict(seed=seed, weight=weight, steps=summary['steps'], tokens=summary['total_tokens'],
                     identity_bpb=conf['bpb']['identity'], calibrated_bpb=conf['bpb'][winner], winner=winner,
                     docs=conf['scored_docs'], bytes=conf['args_bytes'])
            # BPE merges can have different ID tie-breaks across independent tokenizer fits.
            signature=[(x['source_id'], x['args_bytes'], x['args_tokens']) for x in conf['per_doc']]
            tok_hash=hashlib.sha256((out/'custom_tok.json').read_bytes()).hexdigest()
            return row,signature,tok_hash
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs=list(pool.map(run, [(s,w) for s in seeds for w in weights]))
        report=[]
        for (a,sa,ha),(b,sb,hb) in zip(runs[::2], runs[1::2]):
            assert a['seed']==b['seed'] and [s[0] for s in sa]==[s[0] for s in sb]
            report.append(dict(control=a, treatment=b, exact_tokenizer_file_match=ha==hb,
                same_confirmation_counts=sa==sb, identity_delta=b['identity_bpb']-a['identity_bpb'],
                calibrated_delta=b['calibrated_bpb']-a['calibrated_bpb']))
        with args.report.open('x') as f: json.dump(report, f, indent=2, allow_nan=False)
        print(json.dumps(report, indent=2),flush=True)


if __name__=='__main__': main()
