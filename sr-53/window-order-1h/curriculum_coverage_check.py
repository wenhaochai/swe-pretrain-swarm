"""Train-only paired crop audit. No data-derived outputs are written."""
import gzip,itertools,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1]);import train as tr
base=Path(sys.argv[2]);N=int(sys.argv[3]);raw,orig=tr.load_source_tokens(str(base/'train')); start=int(sys.argv[4]);orig=orig[start:start+N]; dec=tr.SourceDecoder(str(base/'tokenizer/tokenizer.json'));tok=tr.fit_copy_tokenizer(raw,orig,dec,32768,N,0,max_mb=48); tag=tr.ToolArgsTokenTagger(tok); arr=[]; tags=[]
for a,b in orig:
    text,hb,he=dec.decode_body(raw,int(a),int(b)); x=np.asarray(([tok.bos_id] if hb else [])+tok.encode(text)+([tok.eos_id] if he else []),dtype=np.uint16); arr.append(x); no_eos=x[:-1] if x[-1]==tok.eos_id else x; cat=tag.tag_session_slice(no_eos,0,len(no_eos));tags.append(np.pad(cat,(0,len(x)-len(cat))))
o=np.r_[0,np.cumsum([len(x) for x in arr])]; offsets=np.column_stack((o[:-1],o[1:])); x=np.concatenate(arr);cat=np.concatenate(tags); del arr,tags
with gzip.open(base/'train/sessions.jsonl.gz','rt') as fh:
    meta=[(r.get('resolved'),r.get('repo_key',''),r.get('instance_id','')) for r in map(json.loads,itertools.islice(fh,start,start+N))]
r,repo,inst=zip(*meta); meta=(np.array([-1 if a is None else int(a) for a in r]),repo,inst);ph,h,sh,ns,ng=tr.compute_prompt_hashes_and_shards(x,offsets,tag,16,1000);p,repo,stats=tr.compute_selection_plan(offsets,meta,ph,set(),32768,True,.75,.50,.16,.22);rs=tr.GoldenEpochResampler(p,repo,set(),777)
print('docs',N,'tokens',len(x),'vocab',tok.vocab_size,'selection',stats,flush=True)
# Stage step counts from the 1h parent; scale workload by number of sessions, not runtime.
seen=np.zeros((2,len(x)),bool); weight=np.where((cat==6)|(cat==7),tok.pb_lens[x],0); exposure=np.zeros(2,np.int64); ep,frac=0,0.
for T,B,parent_steps in [(16384,16,3779),(32768,8,8816),(32768,16,2805)]:
    todo=round(parent_steps*N/48035); nsteps=todo
    while todo:
        bins,bounds,cost=tr.pack_epoch_sharded_bins(offsets,T,sh,ng,rs,h,True,min(8192,T//4),ep,[1024,2048,4096,8192,2048,-1]*2)
        perm=tr.build_serpentine_workmatched_perm(bounds,cost,B,B//8,64,1000,ep); m=len(perm)//B; pos=min(m-1,round(frac*m)); take=min(todo,m-pos)
        for j in perm[B*pos:B*(pos+take)]:
            for i,a,b,skip in bins[j]:
                lo,hi=map(int,offsets[i]);n=hi-lo;S=T//2;nw=1+(max(0,n-T)+S-1)//S; w=((int(h[i])&0x7fffffff)+ep)%nw; q=lo+min(w*S,max(n-T,0));end=min(q+T,hi);warm=min(8192,T//4) if w else 0
                for k,(st,en) in enumerate(((q+max(1,warm),end),(a+max(1,skip),b))):
                    seen[k,st:en]=True;exposure[k]+=weight[st:en].sum()
        todo-=take; pos+=take
        if pos==m:ep+=1;frac=0.
        else:frac=pos/m
    distinct=[int(weight[s].sum()) for s in seen];synth=[int(weight[s & (cat==6)].sum()) for s in seen];print(f'T={T} B={B} steps={nsteps} cursor={ep}+{frac:.3f} unique={distinct} synth={synth} exposure={exposure.tolist()}',flush=True)
