"""Paired fresh fits. Only the credited discovery block differs; save no tokenizer."""
import hashlib,importlib.util,json,sys,tempfile,time
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent;roots=[Path(sys.argv[1]).resolve(),src];sys.path.insert(0,str(src));mods=[]
for i,root in enumerate(roots):
    p=root/'train.py';assert hashlib.sha256(p.read_bytes()).hexdigest()==('09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf','857602e9a0998cf53297e412268fa998bfbbf6bb1805576fec62bbf7ba4110a6')[i]
    spec=importlib.util.spec_from_file_location(f'prefix_fit_{i}',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);mods.append(m)
tokens,off=mods[0].load_source_tokens('/data/train');dec=mods[0].SourceDecoder('/data/tokenizer/tokenizer.json');seed=5364;rng=np.random.default_rng(seed);order=rng.permutation(len(off));panel=off[order[:1024]];hold=off[order[1024:1040]]
with tempfile.TemporaryDirectory() as tmp:
    results=[];times=[]
    for i,m in enumerate(mods):
        start=time.monotonic();c=time.process_time();tok=m.fit_copy_tokenizer(tokens,panel,dec,32768,512,seed,slice_toks=4096,max_mb=12);times.append([time.monotonic()-start,time.process_time()-c]);p=Path(tmp)/f'{i}.json';tok.save(str(p));encoded=[]
        for lo,hi in hold:
            text,_,_=dec.decode_body(tokens,int(lo),min(int(hi),int(lo)+4096));ids=tok.encode(text);assert tok.decode(ids)==text;encoded.append(ids)
        results.append((p.read_bytes(),encoded));print('arm',i,'wall/process',times[-1],flush=True)
    assert results[0]==results[1];raw,ids=results[0];print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(),vocab=tok.vocab_size,body_count=len(tok.system_bodies),held_slices=len(ids),held_tokens=sum(map(len,ids)),wall_process=times)))
