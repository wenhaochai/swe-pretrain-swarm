"""Train-only BPE transfer test. Used by matched_work.py --bpe. Nothing is cached."""
import gzip
import hashlib
import itertools
import json
import random
import numpy as np


def held(repo):
    return int.from_bytes(hashlib.sha256(repo.encode()).digest()[:2], 'little') % 5 == 0


def rows():
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        yield from map(json.loads,itertools.islice(f,768))


def samples(P, fresh=False):
    import train as TR
    # Pass only non-holdout offset pairs to the real fitter; its fallback cannot reach holdout.
    tokens, offsets = TR.load_source_tokens('/data/train')
    fit_ix = [i for i,row in enumerate(rows()) if not held(row['repo_key'])]
    tok = TR.fit_copy_tokenizer(tokens, offsets[fit_ix], TR.SourceDecoder('/data/tokenizer/tokenizer.json'), 2048, 192, 55, slice_toks=1024, max_mb=4.)
    P.O, P.C, P.E = [tok.token_to_id(s) for s in ('<tool_call>', '</tool_call>', '<|eot_id|>')]
    assert all(v is not None for v in (P.O,P.C,P.E))
    rng=random.Random(3901); train=[]; hold=[]
    def crops(row, rng):
        repo=row['repo_key']; text=row['text'].encode(); calls=list(P.RX.finditer(text))
        for m in rng.sample(calls,min(12,len(calls))):
            a,b=m.span(1); start=m.start(); prefix=text[max(0,start-rng.randint(16,96)):start].split(P.CLOSE)[-1].split(P.OPEN)[-1]
            prefix=prefix.decode('utf-8','ignore').encode(); raw=prefix+m[0]; a+=len(prefix)-start; b+=len(prefix)-start
            # Bound long edits without moving the opening delimiter or fabricating closing context.
            raw=raw[:4096].decode('utf-8','ignore'); ids=tok.encode(raw); assert tok.decode(ids)==raw
            ids=ids[:P.T+1]; valid=len(ids)-1
            if valid<1: continue
            edges=np.r_[0,np.cumsum(tok.pb_lens[ids])]; starts,ends=edges[1:-1],edges[2:]
            # Exclude tokens straddling an argument boundary, numerator and denominator alike.
            keep=(starts>=a)&(ends<=b); byte_count=int((ends-starts)[keep].sum())
            if not byte_count: continue
            mask=np.zeros(P.T,dtype=bool); mask[:valid]=keep
            yield (repo,ids+[P.E]*(P.T-valid),mask,valid,byte_count)
    original_repos=set()
    for row in rows():
        repo=row['repo_key']; original_repos.add(repo)
        (hold if held(repo) else train).extend(crops(row,rng))
    if fresh:
        hold=[]; rng=random.Random(5525)
        with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
            for row in map(json.loads,itertools.islice(f,768,2304)):
                if row['repo_key'] not in original_repos:
                    hold.extend(crops(row,rng))
        assert original_repos.isdisjoint(r[0] for r in hold)
    assert {r[0] for r in train}.isdisjoint(r[0] for r in hold)
    hold=rng.sample(hold,min(384,len(hold)))
    digest=hashlib.sha256(b''.join(len(b).to_bytes(4,'little')+b for b in tok.pb)).hexdigest()
    print(json.dumps(dict(vocab=tok.vocab_size,tokenizer_sha256=digest,train_crops=len(train),holdout_crops=len(hold),holdout_repos=len({r[0] for r in hold}),holdout_arg_targets=sum(int(r[2].sum()) for r in hold))),flush=True)
    return train,hold,tok.vocab_size
