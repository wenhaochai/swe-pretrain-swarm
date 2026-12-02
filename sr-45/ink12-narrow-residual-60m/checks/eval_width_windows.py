"""Evaluate paired checkpoints on the first short tool argument from 24 unseen TRAIN repos."""
import gzip
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/task')
from nanotb.score import load_model, assistant_spans, tool_call_spans, tool_args_spans, model_output_mask

root, code, fit_dir = map(Path, sys.argv[1:4])
with gzip.open(fit_dir / 'train/sessions.jsonl.gz', 'rt') as f:
    excluded = {json.loads(line)['repo_key'] for line in f}
seen = set(excluded)
models = [load_model(str(code), str(root / str(d)), 'cpu').eval() for d in (128, 112)]
assert (root/'128/custom_tok.json').read_bytes() == (root/'112/custom_tok.json').read_bytes()
tot = np.zeros(2); nbytes = wins = count = 0
with torch.inference_mode(), gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for line in f:
        row = json.loads(line); key = row['repo_key']; text = row['text']
        if not key or key in seen: continue
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        if not spans: continue
        l,r = spans[0]; size = len(text[l:r].encode());
        if not 8 <= size <= 200: continue
        ids = models[0].tokenize(text); off = np.asarray(models[0].token_offsets(text)); idx = np.flatnonzero(model_output_mask(text,off,[(l,r)]))
        if not len(idx) or idx[-1]-idx[0] >= 240 or idx[0]<1: continue
        end = int(idx[-1])+1; start = max(0,end-256); seq = torch.tensor([ids[start:end]]); i = torch.tensor(idx-start); bits=[]
        for model in models:
            logits=model.logits(seq)[0,i-1]; bits.append(F.cross_entropy(logits.float(),seq[0,i],reduction='sum').item()/math.log(2))
        tot += bits; wins += bits[1]<bits[0]; nbytes += size; count+=1; seen.add(key)
        if count==24: break
assert count==24 and nbytes>0
result=dict(repos=count, args_bytes=nbytes, control_bpb=tot[0]/nbytes,narrow_bpb=tot[1]/nbytes,narrow_wins=int(wins), delta_bpb=(tot[1]-tot[0])/nbytes)
print(json.dumps(result)); (root/'external_train_proxy.json').write_text(json.dumps(result)+'\n')
