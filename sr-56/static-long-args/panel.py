"""Build an untouched longer-turn train panel, excluding all prior scanned labels."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

prior=Path(__file__).resolve().parents[1]/'static-span-fit-confirm'
sys.path.insert(0,str(prior)); from fixture import build, header, score


def make(data, path):
    manifest=build(data,path); expected=json.loads((prior/'results.json').read_text())['fixture']; assert manifest==expected
    used=set(); docs=[]; counts=[]
    def norm(v): return str(v or '').casefold().strip().rstrip('/')
    invalid={'','null','none','unknown','n/a'}
    with gzip.open(data/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line); keys={norm(row.get(k)) for k in ('repo','repo_key')}
            if i<manifest['scanned']:
                used.update(keys-invalid); continue
            if keys & (used|invalid): continue
            text=row['text']; matches=list(header.finditer(text)); bypos={m.start():j for j,m in enumerate(matches)}
            for turn in score.ASST_RE.finditer(text):
                j=bypos.get(turn.start(),0)
                if not j or matches[j-1][1] not in ('user','tool'): continue
                prev=text[matches[j-1].start():turn.start()]; sample=prev+turn.group()
                if not prev.rstrip().endswith('<|eot_id|>') or not 1000<=len(sample.encode())<=5000: continue
                spans=score.assistant_spans(sample)
                if len(spans)!=1: continue
                args=score.tool_args_spans(sample,score.tool_call_spans(sample,spans)); ab=score.span_bytes(sample,args)
                if len(args)!=1 or not 512<=ab<=2048: continue
                docs.append({'id':str(len(docs)),'text':sample}); counts.append(ab); used.update(keys); break
            if len(docs)==32: break
    assert len(docs)==32
    p=path/'long.jsonl'
    with p.open('x') as f:
        for row in docs: f.write(json.dumps(row)+'\n')
    return dict(digest=hashlib.sha256(p.read_bytes()).hexdigest(),sessions=len(docs),arg_bytes=sum(counts),min_arg_bytes=min(counts),max_arg_bytes=max(counts),scanned=i+1)
