"""Fixed-vocabulary paired pretokenizer screen, using only primary training sessions."""
import gzip
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('/opt/start/data_ref')
assert hashlib.sha256((ROOT/'model.py').read_bytes()).hexdigest() == '45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd'
sys.path.insert(0, str(ROOT))
import model as M

TURN = re.compile(rb'<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)(?:<\|eot_id\|>|\Z)', re.S)
ARGS = re.compile(rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)
PREFIX = r' ?"(?=/\p{L})|'


def argument_spans(raw):
    for turn in TURN.finditer(raw):
        body = turn[1]; start = int(body.startswith(b'\n'))
        if body.startswith(b'<think>', start):
            tail = body.find(b'</think>', start)
            if tail < 0: continue
            start = tail + 8
        for m in ARGS.finditer(body, start):
            yield tuple(turn.start(1) + x for x in m.span(1))


def evaluate(tok, docs):
    unigram, history, pairs = Counter(), Counter(), Counter()
    rows = []
    for fit, repo, text in sorted(docs, key=lambda d: not d[0]):
        raw = text.encode(); ids = tok.encode(text)
        assert tok.decode(ids) == text
        ends = np.cumsum(tok.pb_lens[ids]); assert ends[-1] == len(raw)
        if fit:
            unigram.update(ids); history.update(ids[:-1]); pairs.update(zip(ids, ids[1:])); continue
        mass = sum(unigram.values()) + tok.vocab_size * .5
        bits = 0.; count = size = 0
        for lo, hi in argument_spans(raw):
            pos, stop = ends.searchsorted([lo, hi], side='right'); assert pos >= 1
            size += hi-lo; count += stop-pos
            for a,b in zip(ids[pos-1:stop-1], ids[pos:stop]):
                prior = (unigram[b]+.5)/mass
                bits -= math.log2((pairs[a,b]+16*prior)/(history[a]+16))
        rows.append((repo,size,int(count),len(ids),bits))
    return rows


def main(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
    control = M.CopyTikTok.load(str(path)); assert control.pat_str == M.ISO_HOMO_COPY_BPE_PAT
    treatment = M.CopyTikTok(PREFIX+control.pat_str,control.mergeable_ranks,control.special_tokens,control.vocab_size,control.bos_id,control.eos_id,control.system_bodies)
    docs=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for line in itertools.islice(f,3,1024,8):
            d=json.loads(line); repo=d.get('repo_key') or d.get('repo'); assert repo
            fit = hashlib.sha256(repo.encode()).digest()[0] % 3 != 0
            docs.append((fit,repo,d['text']))
    a,b = evaluate(control,docs),evaluate(treatment,docs)
    assert [(r,n) for r,n,*_ in a] == [(r,n) for r,n,*_ in b]
    bytes_ = sum(x[1] for x in a); delta = Counter()
    for x,y in zip(a,b): delta[x[0]] += y[-1]-x[-1]
    res={'fit_docs':sum(x[0] for x in docs),'eval_docs':len(a),'fit_repos':len({r for fit,r,_ in docs if fit}),'eval_repos':len(delta),'eval_arg_bytes':bytes_}
    for name,rows in [('control',a),('quote_slash',b)]:
        res[name] = dict(arg_tokens=sum(x[2] for x in rows), all_tokens=sum(x[3] for x in rows), static_bigram_arg_bpb=sum(x[4] for x in rows)/bytes_)
    res['repos_with_lower_proxy_bits']=sum(v<0 for v in delta.values());print(json.dumps(res,indent=2))


if __name__=='__main__': main(Path(sys.argv[1]))
