"""Serial calibration and full worker timings on identical train records, no extrapolation."""
import hashlib,importlib.util,json,sys,tempfile,time
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import train as cand
parent=Path(sys.argv[1]).resolve()/'train.py';assert hashlib.sha256(parent.read_bytes()).hexdigest()=='09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf'
spec=importlib.util.spec_from_file_location('old_train',parent);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
tokens,off=cand.load_source_tokens('/data/train');dec=cand.SourceDecoder('/data/tokenizer/tokenizer.json');idx=np.linspace(0,len(off)-1,24,dtype=np.int64);rng=np.random.default_rng(5365);panel=rng.choice(np.setdiff1d(np.arange(len(off)),idx),1024,replace=False)
tok=cand.fit_copy_tokenizer(tokens,off[panel],dec,32768,512,5365,slice_toks=4096,max_mb=12);tag=cand.ToolArgsTokenTagger(tok);texts=[dec.decode_body(tokens,*map(int,off[i]))[0] for i in idx];mb=sum(len(s.encode()) for s in texts)/1e6
sig=None;stats=np.zeros((2,3,2));total=0
# Opposite arm order in the second round, with identical probe in the middle.
for j,order in enumerate(((0,1,2),(2,1,0))):
    for arm in order:
        with tempfile.TemporaryDirectory() as tmp:
            if arm!=1:
                mod=(old,None,cand)[arm];mod._FUSED_SETUP_CTX=(tokens,off,dec,tok,tag,idx,tmp)
            w=time.perf_counter();c=time.process_time()
            if arm==1:
                for s in texts:tok.encode(s)
            else:wid,lens,ph,sh,repos=mod._fused_worker_pass1((0,0,len(idx)))
            stats[j,arm]=[time.perf_counter()-w,time.process_time()-c]
            if arm!=1:
                mod._FUSED_SETUP_CTX=None;total=int(lens.sum());paths=[Path(tmp)/f for f in ('tok_0.u16','cat_0.u8')];assert [p.stat().st_size for p in paths]==[2*total,total];cur=(wid,lens.tolist(),ph.tolist(),sh.tolist(),repos,*[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]);sig=sig or cur;assert sig==cur
print(json.dumps(dict(mb=mb,docs=len(idx),tokens=total,seconds_parent_probe_merge=stats.tolist(),mb_per_second_wall_process=(2*mb/stats.sum(0)).tolist(),probe_over_worker_seconds=(stats.sum(0)[1]/stats.sum(0)[[0,2]]).tolist())))
