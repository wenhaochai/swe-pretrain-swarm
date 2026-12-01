"""Train-only paired crop audit. No data-derived outputs are written."""
import gzip,itertools,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1]);import train as tr
base=Path(sys.argv[2]);N=int(sys.argv[3]);raw,orig=tr.load_source_tokens(str(base/'train')); orig=orig[:N]; dec=tr.SourceDecoder(str(base/'tokenizer/tokenizer.json'));tok=tr.fit_copy_tokenizer(raw,orig,dec,32768,N,0,max_mb=48); tag=tr.ToolArgsTokenTagger(tok); arr=[]; tags=[]
for a,b in orig:
    text,hb,he=dec.decode_body(raw,int(a),int(b)); x=np.asarray(([tok.bos_id] if hb else [])+tok.encode(text)+([tok.eos_id] if he else []),dtype=np.uint16); arr.append(x); no_eos=x[:-1] if x[-1]==tok.eos_id else x; cat=tag.tag_session_slice(no_eos,0,len(no_eos));tags.append(np.pad(cat,(0,len(x)-len(cat))))
o=np.r_[0,np.cumsum([len(x) for x in arr])]; offsets=np.column_stack((o[:-1],o[1:])); x=np.concatenate(arr);cat=np.concatenate(tags); del arr,tags
with gzip.open(base/'train/sessions.jsonl.gz','rt') as fh:
    meta=[(r.get('resolved'),r.get('repo_key',''),r.get('instance_id','')) for r in map(json.loads,itertools.islice(fh,N))]
r,repo,inst=zip(*meta); meta=(np.array([-1 if a is None else int(a) for a in r]),repo,inst);ph,h,_,_,_=tr.compute_prompt_hashes_and_shards(x,offsets,tag,16,1000);p,repo,stats=tr.compute_selection_plan(offsets,meta,ph,set(),32768,True,.75,.50,.16,.22);rs=tr.GoldenEpochResampler(p,repo,set(),777)
print('docs',N,'tokens',len(x),'vocab',tok.vocab_size,'selection',stats,flush=True)
# Compare first four whole sampled epochs at a fixed context; do not model partial stage handoffs.
for T in (16384,32768):
    seen=np.zeros((2,len(x)),bool); bytes_=tok.pb_lens[x];counts=[0,0]
    for ep in range(4):
        selected=np.flatnonzero(rs.sample_mask(ep));alt=tr.build_eval_aligned_bins(offsets,T,selected,True,h,8192,ep)
        for group in alt:
            for i,a,b,skip in group:
                lo,hi=map(int,offsets[i]);n=hi-lo; S=T//2; nw=1+(max(0,n-T)+S-1)//S; w=((int(h[i])&0x7fffffff)+ep)%nw; q=lo+min(w*S,max(n-T,0));end=min(q+T,hi); warm=min(8192,T//4) if w else 0
                for k,(start,stop) in enumerate(((q+max(1,warm),end),(a+max(1,skip),b))):
                    seen[k,start:stop]=True; counts[k]+=int(bytes_[start:stop][(cat[start:stop]==6)|(cat[start:stop]==7)].sum())
        def summary(s):return [int(bytes_[s & (cat==v)].sum()) for v in (6,7)]
        old,new=map(summary,seen);print('T',T,'ep',ep+1,'n_selected',len(selected),'arg_bytes_unique_adjacent',sum(old),'interleaved',sum(new),'delta_pct',round(100*(sum(new)/sum(old)-1),3),'synth_delta_pct',round(100*(new[0]/old[0]-1),3),'total_arg_exposure_ratio',round(counts[1]/counts[0],5),flush=True)
