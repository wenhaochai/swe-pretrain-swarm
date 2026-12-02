"""Select the same successful held TRAIN panel used by the D128 comparison."""
import gzip
import json

import numpy as np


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
