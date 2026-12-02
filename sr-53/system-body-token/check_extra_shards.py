"""Compare serial and four-reader fork pass-one/merge on identical compressed inputs."""
import itertools,json,multiprocessing,sys,tempfile,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as m
from extra_pack import BOS,EOS,records
from extra_shards import write_shard

seed=5366;tokens,off=m.load_source_tokens('/data/train');order=np.random.default_rng(seed).permutation(len(off));dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(tokens,off[order[48:1072]],dec,32768,512,seed,slice_toks=4096,max_mb=12);tag=m.ToolArgsTokenTagger(tok)
paths=[Path('/data/train/extra')/s/'sessions.jsonl.gz' for s in ('a','b1','c1','d1')];limit=16
# Independent scalar reference includes shard boundaries, ordered metadata and whole outputs.
ref_t=bytearray();ref_c=bytearray();ref=[]
for path in paths:
    meta=[]
    for r in itertools.islice(records(path),limit):
        s=r['text'];s=('' if s.startswith(BOS) else BOS)+s+('' if s.endswith(EOS) else EOS)
        ids=np.array(tok.encode(s),dtype=np.uint16);c=tag.tag_session_slice(ids[:-1].astype(np.int64),0,len(ids));ph,sh=m._compute_doc_hashes_arr(ids,tag)
        ref_t.extend(memoryview(ids));ref_c.extend(memoryview(c));meta.append((len(ids),int(ph),int(sh),r['id'],r['repo_key']))
    assert len(meta)==limit;ref.append((len(ref),meta))

def worker(task):return write_shard(task,tok,tag,m._compute_doc_hashes_arr)

for concurrent in (False,True,True,False):
    with tempfile.TemporaryDirectory() as tmp:
        tasks=[(k,p,limit,tmp) for k,p in enumerate(paths)];dest=Path(tmp);start=time.perf_counter();pool=multiprocessing.get_context('fork').Pool(4) if concurrent else None
        try:
            run=pool.map if pool else lambda fn,it:list(map(fn,it));rows=run(worker,tasks);sizes=[sum(r[0] for r in meta) for _,meta in rows];n=sum(sizes)
            for name,scale in [('merged.u16',2),('merged_cats.u8',1)]:
                with (dest/name).open('wb') as f:f.truncate(n*scale)
            run(m._fused_worker_merge,[(k,sum(sizes[:k]),sz,tmp) for k,sz in enumerate(sizes)])
        finally:
            if pool:pool.close();pool.join()
        wall=time.perf_counter()-start;assert rows==ref and (dest/'merged.u16').read_bytes()==ref_t and (dest/'merged_cats.u8').read_bytes()==ref_c
        print(json.dumps(dict(concurrent=concurrent,n=n,sizes=sizes,seconds=wall)),flush=True)
