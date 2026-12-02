"""Derive deterministic short natural contexts directly from training metadata, before fitting."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, '/task')
from nanotb import score

header = re.compile(r'<\|start_header_id\|>([^<]+)<\|end_header_id\|>')

def labels(row):
    keys = tuple((row[k] or '').casefold().strip().rstrip('/') for k in ('repo', 'repo_key'))
    return keys if all(k not in ('', 'null', 'none', 'unknown','n/a') for k in keys) else None

def build(data, path, train_rows=112):
    fit = [set(), set()]; held = [set(), set()]; docs = []; counts = []
    with gzip.open(data/'train/sessions.jsonl.gz', 'rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line); keys=labels(row)
            if i<train_rows:
                assert keys
                for bucket,key in zip(fit,keys): bucket.add(key)
                continue
            if not keys or any(k in a or k in b for k,a,b in zip(keys,fit,held)): continue
            text=row['text']; matches=list(header.finditer(text)); start_to_j={m.start():j for j,m in enumerate(matches)}
            for turn in score.ASST_RE.finditer(text):
                j=start_to_j.get(turn.start(),0)
                if j<1 or matches[j-1][1] not in ('user','tool'): continue
                prev=text[matches[j-1].start():turn.start()]; sample=prev+turn.group()
                if not prev.rstrip().endswith('<|eot_id|>') or not 120<=len(sample.encode())<=500: continue
                spans=score.assistant_spans(sample)
                if len(spans)!=1: continue
                ab=score.span_bytes(sample,score.tool_args_spans(sample,score.tool_call_spans(sample,spans)))
                if ab<8: continue
                docs.append({'id':str(len(docs)), 'text':sample}); counts.append(ab)
                for bucket,key in zip(held,keys): bucket.add(key)
                break
            if len(docs)==144: break
            if i>=8191: raise ValueError('too few eligible repositories')
    assert len(docs)==144 and all(len(h)==144 and not h.intersection(t) for h,t in zip(held,fit))
    manifests={}
    for panel, group in [('old',slice(0,48)),('fresh',slice(48,96)),('third',slice(96,144))]:
        file=path/(panel+'.jsonl')
        with file.open('x') as f:
            for doc in docs[group]: f.write(json.dumps(doc)+'\n')
        manifests[panel]=dict(digest=hashlib.sha256(file.read_bytes()).hexdigest(),arg_bytes=sum(counts[group]),held=48)
    return dict(panels=manifests,fit=[len(x) for x in fit],scanned=i+1)
