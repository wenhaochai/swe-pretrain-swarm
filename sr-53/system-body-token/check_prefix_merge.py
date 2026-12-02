"""Paired fresh fits. Only the credited discovery block differs inside the fit; save no tokenizer."""
import hashlib,importlib.util,json,sys,tempfile,time
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent;roots=[Path(sys.argv[1]).resolve(),src];sys.path.insert(0,str(src));mods=[]
for i,root in enumerate(roots):
    p=root/'train.py';assert hashlib.sha256(p.read_bytes()).hexdigest()==('09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf','f0770f8bb2d5d1a51731aaabbd719d1c95696d50b7f286975878de89f0521bc7')[i]
    spec=importlib.util.spec_from_file_location(f'prefix_fit_{i}',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);mods.append(m)
tokens,off=mods[0].load_source_tokens('/data/train');dec=mods[0].SourceDecoder('/data/tokenizer/tokenizer.json');seed=5364;rng=np.random.default_rng(seed);order=rng.permutation(len(off));panel=off[order[:1024]];hold=off[order[1024:1040]]
with tempfile.TemporaryDirectory() as tmp:
    results=[];times=[];shards=[]
    for i,m in enumerate(mods):
        start=time.monotonic();c=time.process_time();tok=m.fit_copy_tokenizer(tokens,panel,dec,32768,512,seed,slice_toks=4096,max_mb=12);times.append([time.monotonic()-start,time.process_time()-c]);p=Path(tmp)/f'{i}.json';tok.save(str(p));encoded=[]
        for lo,hi in hold:
            text,_,_=dec.decode_body(tokens,int(lo),min(int(hi),int(lo)+4096));ids=tok.encode(text);assert tok.decode(ids)==text;encoded.append(ids)
        results.append((p.read_bytes(),encoded));print('arm',i,'wall/process',times[-1],flush=True)
        if '--worker' in sys.argv[2:]:
            spans=[];hits=[]
            for lo,hi in hold:
                lo,hi=int(lo),int(hi);ends=np.flatnonzero(tokens[lo:hi]==dec.eot_id);assert len(ends) and lo+ends[0]+1<hi
                start=lo+int(ends[0])+1
                for a,b in ((lo,hi),(start,min(start+4096,hi))):
                    spans.append((a,b));text=dec.decode_body(tokens,a,b)[0];hits.append(bool(tok._split_system(text)[0]))
            assert hits==[True,False]*len(hold)
            dest=Path(tmp)/str(i);dest.mkdir();m._FUSED_SETUP_CTX=(tokens,np.array(spans),dec,tok,m.ToolArgsTokenTagger(tok),np.arange(len(spans)),str(dest))
            wid,lens,ph,sh,repos=m._fused_worker_pass1((0,0,len(spans)));m._FUSED_SETUP_CTX=None;n=int(lens.sum());u=(dest/'tok_0.u16').read_bytes();c=(dest/'cat_0.u8').read_bytes();assert len(u)==2*n and len(c)==n
            shards.append((wid,lens.tolist(),ph.tolist(),sh.tolist(),repos,u,c));print('worker macro hits/misses',sum(hits),len(hits)-sum(hits),'tokens',n,flush=True)
    if shards:assert shards[0]==shards[1]
    assert results[0]==results[1];raw,ids=results[0];print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),vocab=tok.vocab_size,body_count=len(tok.system_bodies),held_slices=len(ids),held_tokens=sum(map(len,ids)),wall_process=times)))
