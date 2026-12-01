"""Frozen fit-selected fixed vs adaptive on midpoint and exhaustive TRAIN windows (#0632df6)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / 'sr-45/temp-range'
sys.path[:0] = [str(HERE), str(CODE), '/task']
from preflight import FLAGS, train_slice, variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('/data'))
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', NANOTB_ROOT='/task',
                      NANOTB_TRAIN_SECONDS='900', HF_HUB_OFFLINE='1')
    import torch
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    from temp_fit import ARMS
    from train import SourceDecoder
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir='/tmp', prefix='sr45-window-transfer-') as tmp:
        work = Path(tmp); data = work/'data'; out = work/'out'
        train_slice(args.data, data)
        flags = list(FLAGS); flags[flags.index('--seed')+1] = '19'
        subprocess.run([sys.executable, '-I', '-B', str(CODE/'train.py'), '--data', str(data), '--out', str(out),
                        *flags, '--max_steps', '512'], cwd=work, env=dict(os.environ, TMPDIR=tmp), check=True, timeout=600)
        cfg = json.loads((out/'config.json').read_text()); summary = cfg['train_summary']
        assert summary['steps'] == 512 and summary['total_tokens'] == 131072
        info = summary['temperature_calibration']; conf = info['confirmation']; fixed = info['fit_best_fixed']
        names = [fixed, 'adaptive_1.00']; models = []
        cap = info['window_tokens_limit']; assert cap == 256
        for name in names:
            _, beta, adaptive = next(a for a in ARMS if a[0] == name)
            dst = variant(out, work, name, cfg, dict(beta=beta, adaptive=adaptive), False)
            models.append(score.load_model(str(CODE), str(dst), torch.device('cpu')))
        decoder = SourceDecoder(str(data/'tokenizer.json'))
        offsets = np.load(data/'train/offsets.npy', allow_pickle=False)
        src = np.memmap(data/'train/tokens.bin', dtype=np.uint32, mode='r'); rows = []
        for i in conf['source_ids']:
            lo, hi = map(int, offsets[i]); assert hi-lo <= 65536
            text = decoder.decode_body(src, lo, hi)[0]; ids = list(models[0].tokenize(text))
            off = decode_offsets(models[0], ids, text); assert off is not None
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = score.model_output_mask(text, off, spans)
            bits = [bpb.token_bits(m, ids, 'cpu', max_window=cap)[mask] for m in models]
            assert all(np.isfinite(x).all() for x in bits)
            rows.append(dict(source_id=i, args_bytes=score.span_bytes(text, spans), targets=int(mask.sum()),
                             fixed_bits=float(bits[0].sum()), adaptive_bits=float(bits[1].sum())))
        n = sum(r['args_bytes'] for r in rows)
        report = dict(seed=19, steps=512, context_cap=cap, fit_best_fixed=fixed, midpoint_bytes=conf['args_bytes'],
                      midpoint_delta=conf['bpb'][names[1]]-conf['bpb'][fixed], exhaustive_bytes=n,
                      exhaustive_delta=sum(r['adaptive_bits']-r['fixed_bits'] for r in rows)/n, per_doc=rows)
        with args.report.open('x') as f: json.dump(report, f, indent=2, allow_nan=False); f.write('\n')
        print(json.dumps({k:v for k,v in report.items() if k!='per_doc'}), flush=True)


if __name__ == '__main__': main()
