"""Train-only audit of prefix copy damping; independent sequential oracle for the window label."""
import sys, time
import numpy as np
sys.path.insert(0,sys.argv[1]); import train as tr
src,off=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
tok=tr.fit_copy_tokenizer(src,off[:512],dec,32768,256,0,max_mb=4.); tag=tr.ToolArgsTokenTagger(tok)
rng=np.random.default_rng(5311); counts={}; timings=[[],[]]
for doc in rng.choice(np.arange(576,len(off)),256,replace=False):
    s,b,e=dec.decode_body(src,*map(int,off[doc])); z=np.asarray(([tok.bos_id] if b else [])+tok.encode(s)+([tok.eos_id] if e else []),dtype=np.uint16)
    cat=tag.tag_session_slice(z[:len(z)-int(e)].astype(np.int64),0,len(z))
    for T in [16384,32768]:
        if len(z)<=T: continue
        nrot=(len(z)-T+T//2-1)//(T//2); start=min(int(rng.integers(1,nrot+1))* (T//2),len(z)-T)
        warm=128; segs=[(0,start,start+T,warm)]; args=(z,cat,segs,T,tok.bos_id,tok.eos_id)
        ts=time.perf_counter(); x,a,el=tr.assemble_and_tag_bin_fast(*args); t1=time.perf_counter(); y,b2,e2=tr.assemble_and_tag_bin_fast(*args,canon_lut=tag.canon_lut); t2=time.perf_counter();timings[0].append(t1-ts);timings[1].append(t2-t1)
        assert np.array_equal(x,y) and np.array_equal(el,e2)
        gold=a.copy(); can=tag.canon_lut[x].tolist(); seen=set(); far_miss=far_tot=0
        for i in range(1,len(can)):
            pair=can[i-1],can[i]; hit=pair in seen
            if a[i]==9 and hit: gold[i]=7
            if i>=4096 and a[i]==7: far_tot+=1; far_miss+=not hit
            seen.add(pair)
        assert np.array_equal(gold,b2)
        row=counts.setdefault(T,np.zeros(6,dtype=np.int64)); row += [1,(a==9).sum(),(a!=b2).sum(),far_tot,far_miss,np.isin(a,[6,7,9]).sum()]
for k,row in counts.items(): print(k,'rotated, damped, restored_visible, far_copy, far_missing, arg_labels',row.tolist())
print('median assembly us (parent-first, warm-cache comparison)',[round(1e6*np.median(x),1) for x in timings])
