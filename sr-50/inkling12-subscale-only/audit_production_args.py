"""Audit 12-layer training labels against the actual scorer on whole train sessions.

Uses the 1024-vocabulary clock preflight tokenizer, not a production checkpoint.
The first 24 sessions supplied its fit fixture. Only aggregate counts leave this audit.
"""
from collections import Counter
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np


def main(tokfile, out):
    sys.dont_write_bytecode = True
    recipe = Path(__file__).resolve().parent/'recipe'
    sys.path[:0] = [str(recipe), '/task']
    import train as T
    from nanotb import score
    from nanotb.appl import decode_offsets
    tok = T.M.CopyTikTok.load(str(tokfile)); tag = T.ToolArgsTokenTagger(tok)
    assert tag.enabled
    adapter = SimpleNamespace(detokenize=tok.decode)
    counts = Counter(); repos = set()
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as src:
        for row in islice(src,24,88):
            doc = json.loads(row); text = doc['text']; ids = tok.encode(text)
            assert tok.decode(ids) == text
            off = decode_offsets(adapter,ids,text); assert off is not None
            spans = score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            j = score.model_output_mask(text,off,spans)
            cats = tag.tag_session_slice(np.asarray(ids,dtype=np.int64),0,len(ids)); t = (cats==6)|(cats==7)
            fp = int((t & ~j).sum()); fn = int((j & ~t).sum()); tp = int((t & j).sum())
            counts.update(sessions=1, mismatch_sessions=int(bool(fp or fn)), tokens=len(ids), calls_with_args=len(spans),
                          argument_bytes=score.span_bytes(text,spans),judge_tokens=int(j.sum()),train_tokens=int(t.sum()),
                          both=tp,train_only=fp,judge_only=fn)
            repos.add(doc.get('repo_key') or doc.get('repo'))
    assert counts['sessions']==64 and counts['judge_tokens']==counts['both']+counts['judge_only']
    assert counts['train_tokens']==counts['both']+counts['train_only'] and counts['both']>0
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(counts=dict(counts),repos=len(repos-{None}),vocabulary=tok.vocab_size,tokenizer_sha256=h(tokfile),
                production_files={p:h(recipe/p) for p in ['atomic_tagger.py','train.py','model.py']})
    with out.open('x') as f: json.dump(result,f,indent=2);f.write('\n')
    print(result,flush=True)


if __name__=='__main__':main(*(Path(p).resolve() for p in sys.argv[1:]))
