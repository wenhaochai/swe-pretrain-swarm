"""Outcome-blind, position-matched calibration control; TRAIN only (#0632df6)."""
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


def measure(model, docs, table, fixed):
    import torch
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    from online_temp import scales
    from torch.nn.functional import cross_entropy
    sums = np.zeros(9); counts = np.zeros(9, dtype=int); rows = []
    for i, text in docs:
        ids = list(model.tokenize(text)); off = decode_offsets(model, ids, text); assert off is not None
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        mask = score.model_output_mask(text, off, spans); assert not mask[0]
        t = torch.tensor(ids); covered = 0; bits = np.zeros(3)
        for lo, hi, start, bos in bpb.plan(len(t), bpb.window_len(model, max_window=256), model.bos_id, ids[0]):
            target = np.flatnonzero(mask[start:hi]) + start
            if not len(target): continue
            x = t[lo:hi]; x = torch.cat((torch.tensor([model.bos_id]), x)) if bos else x
            q = torch.from_numpy(target-lo+int(bos)-1); assert q.min() >= 0
            logits = model.logits(x[None])[0]; y = t[target]; covered += len(q)
            idx, adaptive = scales(x, logits, model._enter_id, model._leave_id, model.eot_id, model.eos_id, 1., True)
            # Count prior active query rows within this window/document, including earlier calls.
            active = torch.zeros_like(x, dtype=torch.bool); active[idx] = True
            prior = active.long().cumsum(0)-active.long()
            eos = x == model.eos_id
            origin = torch.where(eos, torch.arange(len(x)), 0).cummax(0).values
            bins = ((prior-prior[origin]+1).double().log2().floor().long())[q]; hit = active[q]
            scale = torch.ones(len(x)); scale[idx] = adaptive; beta = scale[q]
            k = bins[hit].numpy(); counts += np.bincount(k, minlength=9)
            sums += np.bincount(k, weights=beta[hit].numpy(), minlength=9)
            if table is not None:
                place = torch.where(hit, torch.from_numpy(table)[bins].float(), 1.)
                const = torch.where(hit, fixed, 1.)
                for j,b in enumerate((const,place,beta)):
                    loss = cross_entropy(logits[q] * b[:,None], y, reduction='none')
                    bits[j] += float(loss.double().sum())/np.log(2.)
        assert covered == mask.sum()
        rows.append(dict(source_id=i, args_bytes=score.span_bytes(text, spans), bits=bits.tolist()))
    return sums, counts, rows


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--report', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True); a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', RAYON_NUM_THREADS='2', NANOTB_ROOT='/task',
                      NANOTB_TRAIN_SECONDS='900', HF_HUB_OFFLINE='1')
    import torch
    from train import SourceDecoder
    from nanotb import score
    from temp_fit import ARMS
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='sr45-position-control-', dir='/tmp') as d:
        work = Path(d); data = work/'data'; out = work/'out'; train_slice(Path('/data'), data)
        flags = list(FLAGS); flags[flags.index('--seed')+1] = str(a.seed)
        subprocess.run([sys.executable, '-I', '-B', str(CODE/'train.py'), '--data', str(data), '--out', str(out),
                        *flags, '--max_steps', '512'], cwd=d, env=dict(os.environ, TMPDIR=d), check=True, timeout=600)
        cfg=json.loads((out/'config.json').read_text()); s=cfg['train_summary']; assert s['steps']==512
        info=s['temperature_calibration']; name=info['fit_best_fixed']; fixed=next(b for n,b,_ in ARMS if n==name)
        model=score.load_model(str(CODE), str(variant(out,work,'raw',cfg,None,False)), torch.device('cpu'))
        src=np.memmap(data/'train/tokens.bin',mode='r',dtype=np.uint32); off=np.load(data/'train/offsets.npy',allow_pickle=False)
        dec=SourceDecoder(str(data/'tokenizer.json'))
        def docs(part):
            for i in info[part]['source_ids']:
                lo,hi=map(int,off[i]); assert hi-lo<=65536
                yield i,dec.decode_body(src,lo,hi)[0]
        assert set(info['fit']['source_ids']).isdisjoint(info['confirmation']['source_ids'])
        sums, n, _ = measure(model, docs('fit'), None, fixed)
        table=np.divide(sums,n,out=np.ones_like(sums),where=n>0)
        _, nc, rows=measure(model, docs('confirmation'), table, fixed)
        den=sum(r['args_bytes'] for r in rows); scores=np.sum([r['bits'] for r in rows],axis=0)/den
        report=dict(seed=a.seed, steps=s['steps'], fixed_beta=fixed, fit_counts=n.tolist(), mean_betas=table.tolist(),
                    confirmation_counts=nc.tolist(), bytes=den, fixed=float(scores[0]), position=float(scores[1]),
                    adaptive=float(scores[2]), adaptive_minus_position=float(scores[2]-scores[1]), rows=rows)
        with a.report.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__': main()
