"""Independent CPU-only follow-up. Run: python -I study.py NEW_OUTPUT_DIR."""
import gzip, hashlib, json, os, sys, subprocess, zlib
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FOLDERS={'parent':ROOT/'sr-69/exp08-inkling-noloop-60m','gain':ROOT/'sr-50/inkling12-subscale-only/recipe'}
DATA=Path('/data/train/sessions.jsonl.gz')
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PROXY_RECIPE']=str(FOLDERS[sys.argv[3] if len(sys.argv)>3 else 'parent'])
sys.path[:0]=[str(HERE),'/task']; sys.dont_write_bytecode=True
import run as R
import gain_factors as G
from nanotb import score
from nanotb.appl import decode_offsets

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def repo(o): return str(o.get('repo_key') or o.get('repo') or 'unknown')
def sessions():
    with gzip.open(DATA,'rt',encoding='utf8') as f:
        for line in f: yield json.loads(line)

def original_pool(it):
    seen=set(); train=set(); counts=[0]*3; texts=[]; n=0
    for o in it:
        k=repo(o); seen.add(k)
        if not o.get('resolved'): continue
        snips=R.extract_snippets_from_session(o['text'])
        if not snips: continue
        b=zlib.crc32(k.encode())%20; i=0 if b<14 else 1 if b<17 else 2
        if i==0: texts.extend(s[0] for s in snips); train.add(k)
        counts[i]+=len(snips); n+=1
        if n>=320 and min(counts[1:])>=90: break
    assert len(train)==148 and 'unknown' not in train
    return R.fit_tiktok_from_texts(texts),train,seen

def records(tok,o,cap):
    text=o['text']; ids=tok.encode(text); assert tok.decode(ids)==text
    off=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,text)
    if off is None: return
    last=np.maximum(off[:,1]-1,off[:,0]); emitted=off[:,1]>off[:,0]; n=0
    for call in score.tool_call_spans(text,score.assistant_spans(text)):
        spans=score.tool_args_spans(text,[call]);
        if len(spans)!=1: continue
        a,b=spans[0]; end=int(np.searchsorted(last,call[1],side='left')); start=end-383
        if start<0 or off[start,0]>a: continue
        pos=np.flatnonzero(score.model_output_mask(text,off[start:end],spans))+1
        if len(pos)<4 or pos[0]-1<288: continue
        assert np.array_equal(np.flatnonzero((last>=a)&(last<b)&emitted),start+pos-1)
        nb=score.span_bytes(text,spans); assert nb==len(text[a:b].encode())
        arr=np.array([tok.bos_id,*ids[start:end]],dtype=np.int64); assert len(arr)==384
        yield arr,384,pos,nb,repo(o),str(o['id']),a,b,start
        n+=1
        if n==cap: break

def prep(out):
    it=sessions(); tok,fit,excluded=original_pool(it); old=set(fit)
    # Replay historical selection exactly, while excluding ALL repos seen in that prefix,
    # even unresolved/unselected ones. Also exclude first 8,000 later records conservatively.
    it0=sessions(); tok0,fit0,_=original_pool(it0); assert fit0==fit and tok.pb==tok0.pb
    with gzip.open(DATA,'rt') as f: old=G.old_pool(f)
    prev=None
    for stage in range(10):
        cnt=[Counter(),Counter()]; nb=[0,0]
        for o in it:
            k=repo(o); excluded.add(k); i=zlib.crc32(k.encode())%2
            if not o.get('resolved') or k=='unknown' or k in old or sum(cnt[i].values())==60 or cnt[i][k]==3:continue
            text=o['text']
            for c in score.tool_call_spans(text,score.assistant_spans(text)):
                ss=score.tool_args_spans(text,[c]); rec=G.pack(tok,text,c,ss[0]) if ss else None
                if rec is None:continue
                cnt[i][k]+=1; nb[i]+=rec[1]
                if sum(cnt[i].values())==60 or cnt[i][k]==3:break
            if all(sum(x.values())==60 for x in cnt): break
        old.update(cnt[0]); old.update(cnt[1]); prev=nb
    assert prev==[7071,6822],prev
    for _ in range(8000):excluded.add(repo(next(it)))
    train=[]
    for o in sessions():
        if o.get('resolved') and repo(o) in fit:
            train.extend(records(tok,o,min(6,640-len(train))))
        if len(train)==640:break
    assert len(train)==640
    panels=[[],[]]; pc=[Counter(),Counter()]
    for o in it:
        k=repo(o); i=zlib.crc32(k.encode())%2
        if not o.get('resolved') or k=='unknown' or k in excluded or pc[i][k]==3 or len(panels[i])==60:continue
        rec=list(records(tok,o,min(3-pc[i][k],60-len(panels[i])))); panels[i].extend(rec);pc[i][k]+=len(rec)
        if min(map(len,panels))==60:break
    trainrepos={r[4] for r in train}; A,B=({r[4] for r in panel} for panel in panels)
    assert fit>=trainrepos and not (A&B or (A|B)&(fit|old|excluded)) and all(len(p)==60 for p in panels)
    audit=dict(prior_panel_replay_bytes=prev,excluded_repos=len(excluded),tokenizer_fit_repos=sorted(fit),sets={})
    data=dict(v=np.array([tok.vocab_size,tok.bos_id,tok.eos_id]),lens=tok.pb_lens)
    for tag,rows in zip(('train','A','B'),[train,*panels]):
        hist=[int(r[2][0]-1) for r in rows]; lens=[len(r[2]) for r in rows]; mask=np.zeros((len(rows),384),bool)
        for i,r in enumerate(rows): mask[i,r[2]]=True
        data[tag]=np.stack([r[0] for r in rows]);data[tag+'mask']=mask; data[tag+'bytes']=np.array([r[3] for r in rows]);
        audit['sets'][tag]=dict(windows=len(rows),repo_ids=sorted({r[4] for r in rows}),real_tokens_per_window=383,bos_per_window=1,pad=0,first_argument_real_predecessors=dict(min=min(hist),median=float(np.median(hist)),mean=float(np.mean(hist)),max=max(hist)),arg_tokens=sum(lens),arg_bytes=sum(r[3] for r in rows),selection_sha256=hashlib.sha256(json.dumps([r[4:] for r in rows]).encode()).hexdigest())
    np.savez(out/'windows.npz',**data);R.save(out/'panel.json',audit); print('Prepared',[(k,v['first_argument_real_predecessors']) for k,v in audit['sets'].items()],flush=True)

def worker(out,arm,seed):
    z=np.load(out/'windows.npz'); v,b,e=map(int,z['v']); spec=SimpleNamespace(vocab_size=v,bos_id=b,eos_id=e)
    tag='A' if seed<58 else 'B'
    def rows(k):return [(arr,384,np.flatnonzero(mask)) for arr,mask in zip(z[k],z[k+'mask'])]
    train,panel=rows('train'),rows(tag); lens=z['lens']; cfg=dict(loop_num_passes=1,loop_start=3,loop_end=9,layers=12,n_layers_per_attn_res_block=3)
    assert Path(R.M.__file__).resolve()==FOLDERS[arm]/'model.py' and Path(R.O.__file__).resolve()==FOLDERS[arm]/'optim_zero1.py'
    row=R.run_arm_seed(arm,cfg,seed,spec,lens,train,panel,100); row['pid']=os.getpid();row['raw_arg_bytes']=int(z[tag+'bytes'].sum())
    row['arg_bits']=row['swa_arg']*sum(int(lens[arr[pos]].sum()) for arr,_,pos in panel); row['span_bpb']=row['arg_bits']/row['raw_arg_bytes'];R.save(out/f'{arm}-{seed}.json',row)

def main(out):
    out.mkdir(); prep(out); pairs=[]
    for seed in range(56,60):
        jobs=[subprocess.Popen([sys.executable,'-I',__file__,str(out),'worker',a,str(seed)]) for a in FOLDERS]
        codes=[p.wait() for p in jobs];assert codes==[0,0],codes
        a,b=[json.loads((out/f'{arm}-{seed}.json').read_text()) for arm in FOLDERS]; assert a['sample_hash']==b['sample_hash'] and a['sampled_arg_tokens']==b['sampled_arg_tokens'] and a['pid']!=b['pid'] and b['n_params']-a['n_params']==1536
        row=dict(seed=seed,panel='A' if seed<58 else 'B',parent=a['span_bpb'],gain=b['span_bpb'],delta=b['span_bpb']-a['span_bpb']); pairs.append(row);print(row,flush=True)
    R.save(out/'results.json',dict(pairs=pairs,strict_wins=sum(r['delta']<0 for r in pairs),mean_delta=float(np.mean([r['delta'] for r in pairs])),sources={a:sha(p/'model.py') for a,p in FOLDERS.items()},optimizer=sha(FOLDERS['parent']/'optim_zero1.py')))

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    assert sha(FOLDERS['parent']/'optim_zero1.py')==sha(FOLDERS['gain']/'optim_zero1.py')
    if len(sys.argv)>2: worker(out,sys.argv[3],int(sys.argv[4]))
    else: main(out)
