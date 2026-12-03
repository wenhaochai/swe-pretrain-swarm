"""Serial service-time decomposition, not end-to-end producer/optimizer throughput."""
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import train as tr
import extra_stream as es


def panel(rank,info,tok,tag):
    T=32768
    stream=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,discovered_info=info,target_T=T)
    schedules=[[] for _ in range(stream._n_workers)]; assert len(schedules)==2
    for j,(sub,w) in enumerate(stream._subset_weights): schedules[j%2].extend([sub]*w)
    it=[{s:stream._iter_subset_docs(s) for s in sched} for sched in schedules]
    seq=[0,1000003]; pos=[rank,rank+1]; elapsed=np.zeros(3); enc=tagged=long=short_skip=0
    for j in range(32):
        k=j%2; sched=schedules[k]; sub=sched[pos[k]%len(sched)]; pos[k]+=1
        t=perf_counter(); text=next(it[k][sub]); t1=perf_counter(); ids=stream._encode_one(text); t2=perf_counter()
        n=len(ids); enc+=n; elapsed[:2]+=(t1-t,t2-t1)
        if n<64: short_skip+=1;continue
        seq[k]+=1; off=int(((seq[k]*es._GOLDEN+.13*rank)%1)*(n-T)) if n>T else 0
        start=perf_counter(); cats=stream._tag_doc_slice(ids,off,off+min(n,T)); elapsed[2]+=perf_counter()-start
        assert len(cats)==min(n,T); tagged+=len(cats); long+=int(n>=T)
    assert stream.docs_kept==32
    return dict(rank=rank,docs=stream.docs_kept,owned_rows_read=stream.docs_read,long=long,short_skip=short_skip,encoded=enc,tagged=tagged,seconds=elapsed.tolist(),fractions=(elapsed/elapsed.sum()).tolist())


if __name__=='__main__':
    toks,offs=tr.load_source_tokens('/data/train'); rng=np.random.default_rng(5241); fit=rng.choice(len(offs),64,replace=False)
    tok=tr.fit_copy_tokenizer(toks,offs[fit],tr.SourceDecoder('/data/tokenizer/tokenizer.json'),8192,64,52,max_mb=4.)
    info=es.auto_discover_subsets('/data/train');tag=tr.ToolArgsTokenTagger(tok);assert tag.enabled
    for rank in (0,3):print(json.dumps(panel(rank,info,tok,tag)),flush=True)
