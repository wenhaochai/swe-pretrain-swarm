"""Score every argument target, across four matched readout cells on unused TRAIN repositories."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    for key in ('no_bias', 'prior', 'panel', 'output'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    sys.path[:0] = [str(a.prior/'code1'), '/task']
    from data import SourceDecoder
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1)
    offsets = np.load('/data/train/offsets.npy')
    src = np.memmap('/data/train/tokens.bin', dtype='uint32', mode='r')
    dec = SourceDecoder('/data/tokenizer/tokenizer.json')
    rows = []
    for seed in (0, 1):
        nets = []
        toks = []; stats = []; configs = []
        for root, code_paths in ((a.no_bias, ('control','treatment')), (a.prior, ('code0','code1'))):
            for arm, name in enumerate(code_paths):
                ck = root / f'{seed}-{arm}'
                toks.append((ck/'tokenizer.json').read_bytes())
                configs.append(json.loads((ck/'config.json').read_text()))
                stats.append(json.loads((ck/'train_stats.json').read_text()))
                spec = importlib.util.spec_from_file_location(f'cell{len(nets)}', root/name/'model.py')
                mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
                nets.append(mod.load(ck, 'cpu'))
        assert all(t == toks[0] for t in toks) and all(c == configs[0] for c in configs)
        assert all(t['steps']==384 and t['input_tokens']==98304 and t['swa_steps']==stats[0]['swa_steps'] for t in stats)
        m = nets[0]; per = []
        for i in np.load(a.panel/'eval_ids.npy'):
            lo, hi = offsets[i]; hi -= int(src[hi-1] == dec.eos_id)
            text = b''.join(map(dec.pb.__getitem__, src[lo:hi].tolist())).decode()
            ids = m.tokenize(text); assert m.detokenize(ids) == text
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = np.asarray(score.model_output_mask(text, decode_offsets(m, ids, text), spans), dtype=bool)
            sums = np.zeros(4); count = 0
            for lo, hi, start, pre in bpb.plan(len(ids), m.context-1, m.bos_id, ids[0]):
                begin = max(start, lo+1-int(pre)); at = np.flatnonzero(mask[begin:hi]) + begin
                if len(at) == 0: continue
                x = torch.tensor(([m.bos_id] if pre else []) + ids[lo:hi])[None]
                j = torch.tensor(at-lo+int(pre)-1); count += len(j)
                for k, model in enumerate(nets):
                    sums[k] += bpb._bits_of(model.logits(x)[0,j], x[0,j+1]).sum()
            assert count == mask.sum()
            per.append([score.span_bytes(text, spans), count, *sums])
        v = np.array(per); total = v.sum(0); b = total[2:]/total[0]
        draws = np.random.default_rng(52).integers(len(v), size=(2000,len(v))); bt = v[draws].sum(1)
        def contrast(weights):
            per_repo = v[:,2:] @ weights
            return dict(delta=float(b @ weights), negative_repos=int((per_repo<0).sum()),
                        interval=np.quantile(bt[:,2:] @ weights / bt[:,0], [.025,.975]).tolist())
        rows.append(dict(seed=seed, bytes=int(total[0]), targets=int(total[1]), repos=len(v),
                         bpb_random_zero_without_then_with_prior=b.tolist(),
                         zero_without=contrast([-1,1,0,0]), zero_with=contrast([0,0,-1,1]),
                         interaction=contrast([1,-1,-1,1])))
        print(rows[-1], flush=True)
    a.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__': main()
