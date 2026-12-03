"""Compare native calibration and steady encoder call on the identical calibration texts."""
import hashlib,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(runtime/'train.py')=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha(cache)=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(runtime));import train as tr
sys.argv=[sys.argv[0],'--data','/data','--out','/unused'];args=tr.parse();tok=tr.M.CopyTikTok.load(str(cache));assert hasattr(tok._enc,'encode_to_numpy');src,off=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json');n=len(off);world=8;threads=max(2,min(12,len(os.sched_getaffinity(0))//world));texts=[dec.decode_body(src,*off[i])[0] for i in np.linspace(0,n-1,min(n,24),dtype=np.int64)];size=sum(len(x.encode('utf8')) for x in texts);expected=None;runs=[]
with ThreadPoolExecutor(max_workers=threads) as pool:
    for arm in ('batch','numpy','batch','numpy','numpy','batch'):
        start=time.perf_counter();cpu=time.process_time();res=tok.encode_batch(texts,num_threads=threads) if arm=='batch' else list(pool.map(tok.encode_to_numpy,texts));wall=time.perf_counter()-start;cpu=time.process_time()-cpu
        arrays=[np.asarray(a,dtype='<u4') for a in res];sig=[(len(a),hashlib.sha256(a).hexdigest()) for a in arrays];expected=sig if expected is None else expected;assert sig==expected
        speed=(size/1e6)/max(.001,wall);est=(size/1e6/len(texts)*n)/max(.5,speed*world*.85);used=n if est<=args.retok_max_s else min(n,max(1,round(n*max(.55,min(1.,args.retok_max_s/est)))))
        runs.append(dict(arm=arm,wall=wall,cpu=cpu,projected_seconds=est,projected_docs=used));del arrays,res
with out.open('x') as f:json.dump(dict(threads=threads,source_docs=n,calibration_docs=len(texts),utf8_bytes=size,positions=sum(x[0] for x in expected),retok_max_s=args.retok_max_s,warm=runs[:2],measured=runs[2:]),f,indent=2);f.write('\n')
