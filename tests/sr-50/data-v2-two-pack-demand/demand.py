"""Fixed-cadence cold two-worker demand; score actual popped windows and indexed primary fallback offline."""
import hashlib,inspect,json,os,sys,textwrap,time,types
from pathlib import Path
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(runtime/'train.py')=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha(runtime/'extra_stream.py')=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0' and sha(cache)=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(runtime));import train as tr,extra_stream as es
T=32768;tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);info=es.auto_discover_subsets('/data/train')
s=textwrap.dedent(inspect.getsource(es.ExtraWindowStream._producer_loop));a=s.index('    pack_ids = None');b=s.index('    def _emit_window',a);s=s[:a]+'''    packs=[[],[]]; used=[0,0]; doc_seq=wid*1000003
    def flush(j):
        ids=np.full(T,self.bos_id,np.int64);cats=np.zeros(T,np.uint8);elig=np.zeros(T,bool);pos=0
        for x,c in packs[j]:
            end=pos+len(x);ids[pos:end]=x;cats[pos:end]=c;elig[pos:end]=True;pos=end
        assert pos==used[j];_pad_tail_2048(ids,pos,T,self.eos_id);_emit_window(ids,cats,elig);packs[j]=[];used[j]=0
'''+s[b:];s=s.replace('if pack_ids is None or pack_T != T:\n                _reset_pack(T)','assert T==32768');a=s.index('                if pack_pos + L');b=s.index('    except BaseException:',a);s=s[:a]+'''                fits=[j for j,u in enumerate(used) if u+L<=T];j=max(fits or range(2),key=used.__getitem__)
                if not fits:flush(j)
                packs[j].append((ids,cats));used[j]+=L
                if used[j]>=T-256:flush(j)
'''+s[b:];assert 'pack_pos' not in s and '_reset_pack' not in s;ns=vars(es).copy();exec(s,ns)
def count(win):
    x,c,e=win;_,role,valid=tr.build_dense_targets(x[None,:],c[None,:],e[None,:],tok.eos_id);return np.bincount(role[valid],minlength=9)
src,off=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json');fallback=[]
for i in np.linspace(0,len(off)-1,64,dtype=np.int64):
    text,b,e=dec.decode_body(src,*off[i]);x=np.r_[[tok.bos_id] if b else [],tok.encode_to_numpy(text),[tok.eos_id] if e else []].astype(np.int64);L=len(x);assert L>0;c=tag.tag_session_slice(x[:L-int(x[-1]==tok.eos_id)],0,L);fallback.append(count(tr.assemble_and_tag_bin_fast(x,c,[(0,0,min(T,L),0)],T,tok.bos_id,tok.eos_id)))
rows=[]
for arm in ('native','two','two','native'):
    st=es.ExtraWindowStream('/data/train',tok,tag,rank=2,world=8,seed=31337,target_T=T,n_workers=2,max_queue=40,discovered_info=info)
    if arm=='two':st._producer_loop=types.MethodType(ns['_producer_loop'],st)
    wins=[];late=[];start=time.monotonic();assert st.start();threads=st._threads[:];assert len(threads)==2
    try:
        for i in range(64):
            due=start+(i+1)*.15;time.sleep(max(0,due-time.monotonic()));late.append(time.monotonic()-due);wins.append(st.try_pop_window(T));assert all(t.is_alive() for t in threads)
    finally:st.stop()
    assert not any(t.is_alive() for t in threads) and st.wins_popped+st.wins_missed==64
    extra=np.zeros(9,np.int64);primary=extra.copy()
    for i,win in enumerate(wins):
        if win is None:primary+=fallback[i]
        else:extra+=count(win)
    row=dict(arm=arm,hits=st.wins_popped,extra=extra.tolist(),combined=(extra+primary).tolist(),max_late_s=max(late),p95_late_s=float(np.quantile(late,.95)));rows.append(row);print(row,flush=True)
with out.open('x') as f:json.dump(dict(requests=64,period_s=.15,rows=rows),f,indent=2);f.write('\n')
