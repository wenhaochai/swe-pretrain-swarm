"""Concurrent rank-0/follower pre-CUDA function; no process group or model."""
import gzip, hashlib, importlib.util, json, multiprocessing as mp, os, sys, tempfile, time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import numpy as np

repo, data = map(Path, sys.argv[1:]); fork = mp.get_context('fork')
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
sha = lambda b: hashlib.sha256(b).hexdigest()


def fixture(dest, seed):
    split = dest/'train'; split.mkdir(parents=True); (dest/'tokenizer.json').symlink_to(data/'tokenizer/tokenizer.json')
    offs = np.load(data/'train/offsets.npy', allow_pickle=False); src = np.memmap(data/'train/tokens.bin', np.uint32, 'r')
    ids = set(np.random.default_rng(seed).choice(min(128,len(offs)),48,replace=False)); ends=[0]; meta=[]
    with gzip.open(data/'train/sessions.jsonl.gz','rb') as f, gzip.open(split/'sessions.jsonl.gz','wb',compresslevel=1) as g, (split/'tokens.bin').open('wb') as h:
        for i,line in enumerate(f):
            if i>max(ids):break
            if i not in ids:continue
            g.write(line); a,b=offs[i]; src[a:b].tofile(h); ends.append(ends[-1]+int(b-a)); rec=json.loads(line);meta.append((int(bool(rec['resolved'])),rec.get('repo_key') or rec.get('repo') or '',rec.get('instance_id') or ''))
    np.save(split/'offsets.npy',np.stack((ends[:-1],ends[1:]),1));return meta


def rank_call(k,rank,args,ready,done,q,expected):
    mod=mods[k]; ready.wait(90); t=time.perf_counter(); ret=mod.run_pre_cuda_fused_setup(args,rank,2,time.time()); ctok=ret[4]; toks,cats,offs,ids,ph,sh,repos,scanner,tmp,info=ret[6:];
    if not rank:
        meta,_,error=scanner.join();assert error is None and list(zip(*meta))==expected
    end=time.perf_counter(); done.wait(90)  # Neither rank digests blobs until both clocks have stopped.
    assert info['workers']==2 and info['cal_mb_s_1c']>0 and np.array_equal(ids,np.arange(len(expected)))
    sig=[sha(x.tobytes()) for x in (toks,cats,offs,ids,ph,sh)]+[sha((Path(args.out)/'custom_tok.json').read_bytes())]; mids=list(ctok.system_bodies.values()); hits=int(np.isin(toks,mids).sum()); assert hits>0
    q.put(dict(rank=rank,start=t,end=end,sig=sig,hits=hits,tokens=len(toks),fallback=sha(json.dumps(repos).encode()) if rank==0 else None,tmp=tmp,fit=info['tok_fit_s'],retok=info['retok_s']))


if __name__=='__main__':
    import subprocess
    with tempfile.TemporaryDirectory() as wd:
        work=Path(wd); ref=work/'ref';alt=work/'alt';ref.mkdir();alt.mkdir()
        def export(root,commit,sub,fn):
            (root/fn).write_bytes(subprocess.check_output(['git','-C',str(repo),'show',f'{commit}:sr-53/{sub}/{fn}']))
        for name in 'train model cuda_kernels triton_kernels fit_pointer pointer optim_zero1'.split():export(ref,'d0609844','system-body-token',name+'.py')
        export(alt,'055e57dd','macro-native-pack','train.py');assert sha((ref/'train.py').read_bytes())=='09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf' and sha((alt/'train.py').read_bytes())=='10d1d40eba4e72f1bcf928b0d532c5ee9ed6cc0a65365c51bf00f40164bfe784'
        sys.path.insert(0,str(ref));import train
        sp=importlib.util.spec_from_file_location('candidate',alt/'train.py');candidate=importlib.util.module_from_spec(sp);sys.modules[sp.name]=candidate;sp.loader.exec_module(candidate);mods=[train,candidate]; rows=[]
        for seed in (56,57):
            src=work/str(seed);expected=fixture(src,seed);base=None;pairs=[]
            for i in range(3):
                pair=[None,None]
                for k in ((seed+i)%2,(seed+i+1)%2):
                    out=work/f'o{seed}-{i}-{k}';args=SimpleNamespace(data=str(src),out=str(out),meta_timeout_s=60,dyn_eval=False,ptr_enable=False,ema_enable=False,target_vocab=4096,tok_fit_docs=32,seed=seed,tok_fit_slice_toks=1024,tok_fit_max_mb=4.,tok_fit_tc_frac=.1,max_steps=0,retok_max_s=1000,seq_len=32768)
                    q=fork.Queue();a,b=fork.Barrier(2),fork.Barrier(2);ps=[fork.Process(target=rank_call,args=(k,r,args,a,b,q,expected)) for r in (0,1)]
                    for p in ps:p.start()
                    for p in ps:p.join(140);assert p.exitcode==0,p.exitcode
                    x,y=sorted([q.get(timeout=2),q.get(timeout=2)],key=lambda z:z['rank']);q.close();assert x['sig']==y['sig'] and x['hits']==y['hits'];sig=(x['sig'],x['fallback']);base=sig if base is None else base;assert sig==base
                    pair[k]=dict(wall=max(x['end'],y['end'])-min(x['start'],y['start']),fit=x['fit'],retok=x['retok'],tokens=x['tokens'],macro_ids=x['hits']);train._cleanup_retok_dir(x['tmp'],0)
                pairs.append(pair)
            rows.append(dict(seed=seed,pairs=pairs,ratio=median(a['wall']/b['wall'] for a,b in pairs)));print('finished',seed,file=sys.stderr,flush=True)
        print(json.dumps(rows,indent=2))
