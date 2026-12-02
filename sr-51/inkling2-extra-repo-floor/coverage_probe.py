"""Real primary TRAIN-only split/coverage probe. Does not train or persist a tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'inkling2-unloop24-xsa-mhar-60m/recipe'))
import primary_split as P
import train as T


def run():
    root = Path('/data/train')
    toks, offs = T.load_source_tokens(str(root)); decoder = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    t0 = time.monotonic()
    split = P.freeze(root, toks, offs, decoder, seed=0, target_docs=48, min_repos=48)
    t1 = time.monotonic()
    print(f'freeze: {len(split.held_repos)} repos, {len(offs)-len(split.fit)} held docs', flush=True)
    tok = T.fit_copy_tokenizer(toks, offs[split.fit], decoder, target_vocab=32768, fit_docs=2800, seed=0,
                               slice_toks=4096, max_mb=48., tc_frac=.10)
    tagger = T.ToolArgsTokenTagger(tok); assert tagger.enabled
    t2 = time.monotonic(); chosen = {}; scanned = 0
    for i,repo in enumerate(split.repos):
        if repo not in split.held_repos or repo in chosen: continue
        lo,hi = map(int,offs[i]); text, hb, he = decoder.decode_body(toks,lo,hi)
        assert hb and he
        ids = np.array([tok.bos_id,*tok.encode(text),tok.eos_id],dtype=np.int64)
        cats = tagger.tag_session_slice(ids[:-1],0,len(ids)); scanned += 1
        n,b = P.coverage(ids,cats,tok.pb_lens,32768 + 16384)
        if n >= 8 and b > 0: chosen[repo] = (i,n,b)
    missing = split.held_repos.difference(chosen); records = list(chosen.values())
    return dict(ok=not missing, min_repos=48, target_docs=48, split_seed=0, tokenizer_seed=0,
                vocab_size=tok.vocab_size, source_docs=len(offs), fit_docs=len(split.fit),
                held_repos=len(split.held_repos), held_docs=len(offs)-len(split.fit), held_docs_scanned=scanned,
                represented_repos=len(records), missing_repos=len(missing),
                selected_rows_sha256=hashlib.sha256(np.asarray(records,dtype='<i8').tobytes()).hexdigest(),
                role_targets=sum(n for _,n,_ in records), role_bytes=sum(b for _,_,b in records),
                freeze_seconds=t1-t0, tokenizer_seconds=t2-t1, coverage_seconds=time.monotonic()-t2)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('result',type=Path); p=ap.parse_args().result
    if p.exists(): raise SystemExit('Refusing to overwrite result')
    r=run()
    with p.open('x') as f: json.dump(r,f,indent=2); f.write('\n')
    print(json.dumps(r)); sys.exit(0 if r['ok'] else 1)
