"""Fresh macro fit and concurrent pool: change only the source decoder."""
import hashlib,importlib.util,json,multiprocessing,sys,tempfile,time
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import train as native
from source_bytes import PackedBytes
p=Path(sys.argv[1]).resolve()/'train.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='f0770f8bb2d5d1a51731aaabbd719d1c95696d50b7f286975878de89f0521bc7'
spec=importlib.util.spec_from_file_location('old_train',p);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
seed=5366;tokens,off=native.load_source_tokens('/data/train');order=np.random.default_rng(seed).permutation(len(off));idx=np.sort(order[:48]);arms=[];base=None;times=[[],[]]
with tempfile.TemporaryDirectory() as tmp:
    for i,m in enumerate((old,native)):
        dec=m.SourceDecoder('/data/tokenizer/tokenizer.json');tok=m.fit_copy_tokenizer(tokens,off[order[48:1072]],dec,32768,512,seed,slice_toks=4096,max_mb=12);p=Path(tmp)/f'tok{i}.json';tok.save(str(p));assert tok.system_bodies
        if i:assert isinstance(dec.decode_pieces.__self__,PackedBytes) and p.read_bytes()==(Path(tmp)/'tok0.json').read_bytes()
        arms.append((m,dec,tok,m.ToolArgsTokenTagger(tok)))
    print('tokenizer digest',hashlib.sha256(p.read_bytes()).hexdigest(),'macro bodies',len(tok.system_bodies),flush=True)
    assert sys.argv[2:] in ([],['--reverse'])
    for i in ((1,0,0,1) if sys.argv[2:] else (0,1,1,0)):
        m,dec,tok,tag=arms[i]
        with tempfile.TemporaryDirectory(dir=tmp) as dest:
            paths=[Path(dest)/p for p in ('merged.u16','merged_cats.u8')];tasks=[(k,k*12,(k+1)*12) for k in range(4)];m._FUSED_SETUP_CTX=(tokens,off,dec,tok,tag,idx,dest)
            start=time.perf_counter();pool=multiprocessing.get_context('fork').Pool(4)
            try:
                rows=pool.map(m._fused_worker_pass1,tasks);sizes=[int(r[1].sum()) for r in rows];n=sum(sizes)
                for p,scale in zip(paths,(2,1)):
                    with p.open('wb') as f:f.truncate(n*scale)
                pool.map(m._fused_worker_merge,[(k,sum(sizes[:k]),sizes[k],dest) for k in range(4)])
            finally:
                pool.close();pool.join();m._FUSED_SETUP_CTX=None
            wall=time.perf_counter()-start;times[i].append(wall);sig=([p.read_bytes() for p in paths],[np.concatenate([r[k] for r in rows]).tolist() for k in (1,2,3)],[s for r in rows for s in r[4]])
            assert [len(b) for b in sig[0]]==[2*n,n] and len(sig[-1])==len(idx);assert base is None or sig==base;base=sig
            print(json.dumps(dict(arm=i,tokens=n,seconds=wall)),flush=True)
print(json.dumps(dict(packed_over_parent=sum(times[1])/sum(times[0]))))
