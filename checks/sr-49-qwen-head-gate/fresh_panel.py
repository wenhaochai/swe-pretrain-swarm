"""Exact argument BPB on a fresh successful TRAIN panel for two frozen model pairs."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


def panel(score):
    offsets = np.load('/data/train/offsets.npy', mmap_mode='r', allow_pickle=False)
    repos, tasks, texts = set(), set(), []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            doc = json.loads(line)
            repo = doc.get('repo_key') or doc.get('repo')
            task = doc.get('instance_id') or doc.get('id')
            if i < 512:
                repos.add(repo); tasks.add(task)
                continue
            if not repo or not task or repo in repos or task in tasks or doc.get('resolved') != 1:
                continue
            lo, hi = offsets[i]
            if not 1024 <= hi-lo <= 24000: continue
            text = doc['text']
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            nbytes = score.span_bytes(text, spans)
            if nbytes < 128: continue
            texts.append((text, spans, nbytes)); repos.add(repo); tasks.add(task)
            if len(texts) == 24: break
    assert len(texts) == 24
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('control', 'gated', 'checkpoints', 'output'):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    sys.path[:0] = [str(a.gated), '/task']
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1)
    texts = panel(score); records = []
    for seed in (0, 1):
        nets, codecs = [], []
        for i, recipe in enumerate((a.control, a.gated)):
            path = a.checkpoints/f'{seed}-{i}'
            spec = importlib.util.spec_from_file_location(f'arm{i}', recipe/'model.py')
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            nets.append(mod.load(path, 'cpu')); codecs.append((path/'tokenizer.json').read_bytes())
        assert codecs[0] == codecs[1]
        m = nets[0]; rows = []; count = 0
        for text, spans, nbytes in texts:
            ids = m.tokenize(text); assert m.detokenize(ids) == text
            pos = np.flatnonzero(score.model_output_mask(text, decode_offsets(m,ids,text), spans))
            sums = np.zeros(2); seen = 0
            for lo, hi, start, pre in bpb.plan(len(ids), m.context-1, m.bos_id, ids[0]):
                at = pos[(pos >= max(start,lo+1-int(pre))) & (pos < hi)]
                if not len(at): continue
                x = torch.tensor(([m.bos_id] if pre else []) + ids[lo:hi])[None]
                j = torch.tensor(at-lo+int(pre)-1)
                for k, net in enumerate(nets):
                    sums[k] += bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen += len(at)
            assert seen == len(pos) and seen > 0
            rows.append([nbytes,*sums]); count += seen
        p = np.array(rows); totals = p.sum(0); scores = totals[1:]/totals[0]
        boot = p[np.random.default_rng(49).integers(len(p),size=(5000,len(p)))].sum(1)
        rec = dict(seed=seed, repos=len(p), nbytes=int(totals[0]), targets=count,
                   control=float(scores[0]), gated=float(scores[1]), delta=float(scores[1]-scores[0]),
                   wins=int((p[:,2] < p[:,1]).sum()),
                   interval=np.quantile((boot[:,2]-boot[:,1])/boot[:,0], [.025,.975]).tolist())
        records.append(rec); print(rec, flush=True)
    with a.output.open('x') as f:
        json.dump(records,f,indent=2); f.write('\n')


if __name__ == '__main__': main()
