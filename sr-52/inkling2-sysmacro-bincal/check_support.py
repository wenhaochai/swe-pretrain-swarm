"""Count real train targets available to the candidate's 32K calibration gate.

Use source token lengths only for global holdout stratification (avoid full retok).
All selected sessions are encoded and tagged with a production-budget macro fit.
No weights, learned tokenizer, repository IDs or per-session records are saved.
"""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as T
import numpy as np


if __name__ == '__main__':
    src, off = T.load_source_tokens('/data/train')
    scan = T.AsyncMetadataScanner('/data/train', len(off), timeout_s=240.)
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    tok_candidates = set()
    tok = T.fit_copy_tokenizer(src, off, dec, 32768, 2800, 0, candidate_ids=tok_candidates)
    tagger = T.ToolArgsTokenTagger(tok)
    meta, elapsed, err = scan.join()
    assert err is None and meta is not None, (err, elapsed)
    assert tagger.enabled and tok.system_bodies
    full_counts = Counter(meta[1])
    cache = {}
    for frac in (1., .55):
        ix = np.linspace(0, len(off)-1, int(round(len(off)*frac)), dtype=np.int64)
        bounds = off[ix]
        repos = [meta[1][int(i)] for i in ix]
        counts = Counter(r for r in repos if r)
        lens = bounds[:,1]-bounds[:,0]
        lo = max(512, min(16384, int(np.quantile(lens,.15))))
        hi = max(32768, int(np.quantile(lens,.90)))
        singleton_pool = sum(bool(r) and counts[r]==1 and lo<=l<=hi for r,l in zip(repos,lens))
        assert singleton_pool >= 48, 'prompt fallback would require actual hashes'
        for seed in (0,):  # Same production BPE seed as above.
            held = T.pick_unseen_holdout_docs(bounds, (None,repos,None), None, 48, seed, 32768)
            assert all(counts[repos[i]]==1 for i in held)
            records = []
            for i in held:
                doc = int(ix[i])
                if doc not in cache:
                    text, bos, eos = dec.decode_body(src, *map(int,off[doc]))
                    seq = np.asarray(([tok.bos_id] if bos else []) + tok.encode(text) + ([tok.eos_id] if eos else []),dtype=np.uint16)
                    cats = tagger.tag_session_slice(seq[:len(seq)-int(eos)], 0, len(seq))
                    arg = (cats==6)|(cats==7)
                    cache[doc] = (int(arg[:49152].sum()), int(arg[:32768].sum()), int(arg[1:32768].sum()))
                records.append((doc,*cache[doc]))
            curve = [r[0] for r in records if r[1]>=8][:16] or [r[0] for r in records[:8]]
            cal = [r for i,r in zip(held,records) if i>=64 and r[0] not in curve and r[2]>=8
                   and full_counts[meta[1][r[0]]] == 1 and r[0] not in tok_candidates][:16]
            n = sum(r[3] for r in cal)
            print(f'frac={frac:.2f} seed={seed} singleton_pool={singleton_pool} swa_docs={len(curve)} cal_docs={len(cal)} targets={n} gate={int(len(cal)>=4 and n>=256)}',flush=True)
