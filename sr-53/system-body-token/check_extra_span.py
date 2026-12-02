"""Matched extra-stream tag-only and four-reader end-to-end timings; train only."""
import hashlib,itertools,json,multiprocessing,sys,tempfile,time
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import train as m
from extra_span import ExtraSpanTagger
from extra_pack import BOS,EOS,records
from extra_shards import write_shard
assert hashlib.sha256((src/'atomic_tagger.py').read_bytes()).hexdigest()=='9565e0464d979738dced604cbf3027bfec0e822eb2ec790a8204652c4c2e971a'
assert sys.argv[1:] in ([],['--reverse']);schedule=(1,0,0,1) if sys.argv[1:] else (0,1,1,0)
seed=5366;tokens,off=m.load_source_tokens('/data/train');idx=np.random.default_rng(seed).permutation(len(off))[48:1072];dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(tokens,off[idx],dec,32768,512,seed,slice_toks=4096,max_mb=12);assert tok.system_bodies
arms=[m.ToolArgsTokenTagger(tok),ExtraSpanTagger(tok)];paths=[Path('/data/train/extra')/s/'sessions.jsonl.gz' for s in ('a','b1','c1','d1')];ref=[];rt=bytearray();rc=bytearray()
for wid,path in enumerate(paths):
    examples=[];rows=[];counts=np.zeros(9,dtype=np.int64)
    for r in itertools.islice(records(path),16):
        s=r['text'];text=('' if s.startswith(BOS) else BOS)+s+('' if s.endswith(EOS) else EOS);ids=np.array(tok.encode(text),dtype=np.uint16);a=ids[:-1].astype(np.int64);cats=arms[0].tag_session_slice(a,0,len(ids));examples.append((a,cats));counts+=np.bincount(cats,minlength=9);ph,sh=m._compute_doc_hashes_arr(ids,arms[0]);rows.append((len(ids),int(ph),int(sh),r['id'],r['repo_key']));rt.extend(memoryview(ids));rc.extend(memoryview(cats))
    assert len(rows)==16;ref.append((wid,rows));walls=[]
    for i in schedule:
        start=time.perf_counter();ys=[arms[i].tag_session_slice(a,0,len(a)+1) for a,_ in examples];walls.append(time.perf_counter()-start);assert all(np.array_equal(y,z) for y,(_,z) in zip(ys,examples))
    print(json.dumps(dict(subset=path.parent.name,categories=counts.tolist(),arms=schedule,tag_s=walls)),flush=True)

def worker(task):return write_shard(task,tok,arms[arm],m._compute_doc_hashes_arr)

walls=[]
for arm in schedule:
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp);start=time.perf_counter()
        with multiprocessing.get_context('fork').Pool(4) as pool:
            rows=pool.map(worker,[(k,p,16,tmp) for k,p in enumerate(paths)]);sizes=[sum(r[0] for r in meta) for _,meta in rows];n=sum(sizes)
            for path,width in [('merged.u16',2),('merged_cats.u8',1)]:
                with (dest/path).open('xb') as f:f.truncate(n*width)
            pool.map(m._fused_worker_merge,[(k,sum(sizes[:k]),sz,tmp) for k,sz in enumerate(sizes)]);pool.close();pool.join()
        walls.append(time.perf_counter()-start);assert rows==ref and (dest/'merged.u16').read_bytes()==rt and (dest/'merged_cats.u8').read_bytes()==rc
        print(json.dumps(dict(arm=arm,positions=n,pool_s=walls[-1])),flush=True)
print('pooled candidate/parent seconds',sum(v for i,v in zip(schedule,walls) if i)/sum(v for i,v in zip(schedule,walls) if not i))
