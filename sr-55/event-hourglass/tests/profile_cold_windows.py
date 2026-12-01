#!/usr/bin/env python3
"""CPU-only train-session diagnostic. Run: python -I profile_cold_windows.py
Requires NumPy; reads only train data and the provided Marin vocabulary. Outputs
aggregate JSON. Eval follows nanotb.bpb.plan: text only, no prepended BOS, S=L//2,
first BOS not scored. Train uses all possible half-window rotations (last crop
flush right), plus one uniform rotation/session for the bin experiment. Short
sessions are packed intact longest-first into the least-filled compatible bin.
Oracle counts use literal [open,close) spans, token-start attribution. Cold
routing cannot inherit a call across a segment start. Bin emissions count all
positions including anchors on padding. This predicts counts, not step time.
"""
import argparse
import collections
import gzip
import hashlib
import heapq
import json
import re
from pathlib import Path
import numpy as np

TAGS = re.compile(br'</?tool_call>')
TVALUES = (16384, 32768)


def load_table(path):
    raw = path.read_bytes()
    cfg = json.loads(raw)
    if cfg['decoder']['type'] != 'ByteLevel' or cfg['model']['type'] != 'BPE':
        raise ValueError('expected Marin byte-level BPE')
    plain = [*range(33,127), *range(161,173), *range(174,256)]
    inv = {chr(i):i for i in plain}
    inv.update({chr(256+j):i for j,i in enumerate(sorted(set(range(256))-set(plain)))})
    tbl = {i:bytes(inv[c] for c in k) for k,i in cfg['model']['vocab'].items()}
    tbl.update({x['id']:x['content'].encode() for x in cfg['added_tokens']})
    spec = {x['content']:x['id'] for x in cfg['added_tokens']}
    return [tbl[i] for i in range(len(tbl))], spec, hashlib.sha256(raw).hexdigest()


def get_spans(ids, tbl, lens, diag):
    data = b''.join(map(tbl.__getitem__,ids.tolist()))
    edges = np.empty(len(ids)+1,dtype=np.int64); edges[0]=0
    np.cumsum(lens[ids],out=edges[1:]); assert len(data)==edges[-1]
    spans=[]; start=None
    for m in TAGS.finditer(data):
        if m[0]==b'<tool_call>':
            if start is None: start=m.start()
            else: diag['redundant_open']+=1
        elif start is not None:
            spans.append((start,m.start())); start=None
        else: diag['stray_close']+=1
    if start is not None:
        spans.append((start,len(data))); diag['unclosed']+=1
    arr=np.asarray(spans,dtype=np.int64).reshape(-1,2)
    ix=edges.searchsorted(arr)
    diag['span_boundaries_inside_token']+=int((edges[ix]!=arr).sum())
    return ix[:,0],ix[:,1]


def crops(n,T):
    if n<=T: return [0]
    return [*range(0,n-T,T//2), n-T]


def counts(a,b,lo,hi,score):
    """Oracle and carry-in in [score,hi), with context available from lo."""
    i=b.searchsorted(score,side='right'); j=a.searchsorted(hi)
    if j<=i: return 0,0
    n=int((np.minimum(b[i:j],hi)-np.maximum(a[i:j],score)).sum())
    missed=int(min(b[i],hi)-score) if a[i]<lo else 0
    return n,missed


def row(lo,hi,score,c,m):
    return np.array([1,hi-score,c,m,int(m>0)],dtype=np.float64)


def summarize(vector):
    windows,positions,calls,miss,affected=map(float,vector)
    return dict(windows=windows,positions=positions,oracle_call_tokens=calls,carry_tokens=miss,
                carry_per_call=miss/calls if calls else None,carry_per_position=miss/positions,
                affected_window_fraction=affected/windows)


def emitted(a,b,lo,hi,stride=4):
    # Exclude full-rate promotion for the initial clipped call. Context anchors
    # at lo, lo+s, ... still fire inside that clipped span.
    i=a.searchsorted(lo); j=a.searchsorted(hi)
    x=a[i:j]-lo; y=np.minimum(b[i:j],hi)-lo
    count=(hi-lo+stride-1)//stride
    return int(count+np.sum(y-x-((y+stride-1)//stride-(x+stride-1)//stride)))


def pack(pieces,T):
    bins=[]; heap=[]
    for length,emit in sorted(pieces,reverse=True):
        if heap and heap[0][0]+length<=T:
            used,i=heapq.heappop(heap); bins[i]+=emit; used+=length
        else:
            i=len(bins); bins.append(emit); used=length
        if used<T: heapq.heappush(heap,(used,i))
    for used,i in heap: bins[i]+=(T-used+3)//4
    return np.array(bins),sum(T-used for used,i in heap)


def simulate(bins,rng,reps):
    total=len(bins)//64*64
    if total==0: return None
    acc=collections.defaultdict(list)
    for _ in range(reps):
        x=rng.permutation(bins)[:total].reshape(-1,64)
        for name,data in [('random',x),('sorted64',np.sort(x,axis=1))]:
            for kind,load in [('emitted',data),('tile256',((data+255)//256)*256)]:
                g=load.reshape(-1,8); av=g.mean(1); mx=g.max(1)
                acc[name,kind].append(np.array([av,mx,g.min(1)]))
    out={}
    for (name,kind),arr in acc.items():
        av,mx,mn=np.concatenate(arr,axis=1); ratio=mx/av
        out.setdefault(name,{})[kind]=dict(steps=len(av),avg_rank_tokens=float(av.mean()),
            avg_slowest_rank_tokens=float(mx.mean()),mean_step_max_over_mean=float(ratio.mean()),
            p95_step_max_over_mean=float(np.quantile(ratio,.95)),mean_step_max_over_min=float((mx/mn).mean()),
            pooled_idle_fraction=float(1-av.sum()/mx.sum()))
    return out


def session_se(rows,population):
    # Linearization for a token-weighted ratio under session SRS without replacement.
    r=np.array(rows); rates=r[:,1].sum()/r[:,0].sum()
    return float(np.std(r[:,1]-rates*r[:,0],ddof=1)/r[:,0].mean()*np.sqrt((1-len(r)/population)/len(r)))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train',type=Path,default=Path('/data/train'))
    p.add_argument('--tokenizer',type=Path,default=Path('/data/tokenizer/tokenizer.json'))
    p.add_argument('--sessions',type=int,default=8192);p.add_argument('--seed',type=int,default=55)
    p.add_argument('--shuffles',type=int,default=100);args=p.parse_args()
    if args.train.resolve().name!='train' or json.loads((args.train/'stats.json').read_bytes())['split']!='train': p.error('expected train split')
    off=np.load(args.train/'offsets.npy',allow_pickle=False); tok=np.memmap(args.train/'tokens.bin',dtype='<u4',mode='r')
    if not 2<=args.sessions<=len(off) or args.shuffles<1: p.error('need >=2 sessions and >=1 shuffle')
    tbl,spec,sha=load_table(args.tokenizer); lens=np.array(list(map(len,tbl)),dtype=np.int32)
    bos=spec['<|begin_of_text|>']; eos=spec['<|end_of_text|>']
    with gzip.open(args.train/'sessions.jsonl.gz','rb') as f: example=json.loads(f.readline())['text'].encode()
    assert example==b''.join(map(tbl.__getitem__,tok[off[0,0]:off[0,1]-1].tolist()))
    rs,rc,rb=map(np.random.default_rng,np.random.SeedSequence(args.seed).spawn(3))
    selected=np.sort(rs.choice(len(off),args.sessions,replace=False)); diag=collections.Counter()
    ev={T:np.zeros(5) for T in TVALUES}; tr={T:np.zeros(5) for T in TVALUES}; warm={T:np.zeros(5) for T in TVALUES}
    chosen={T:np.zeros(5) for T in TVALUES}; eval_session={T:[] for T in TVALUES}; pieces=[]
    for idx in selected:
        l,r=off[idx]; ids=tok[l:r]; assert ids[0]==bos and ids[-1]==eos
        n=len(ids)-1; a,b=get_spans(ids[:-1],tbl,lens,diag); oracle=int((b-a).sum())
        for T in TVALUES:
            L=T; lo=0; prev=1; agg=np.zeros(5)
            while True:
                hi=min(lo+L,n); c,m=counts(a,b,lo,hi,prev); agg+=row(lo,hi,prev,c,m)
                if hi==n:break
                prev=hi;lo+=L//2
            assert agg[1]==n-1 and agg[2]==oracle
            ev[T]+=agg; eval_session[T].append((oracle,agg[3]))
            nt=n+1; starts=crops(nt,T); take=rc.integers(len(starts)); wt=1/len(starts)
            for j,lo in enumerate(starts):
                hi=min(lo+T,nt); c,m=counts(a,b,lo,hi,lo); result=row(lo,hi,lo,c,m);tr[T]+=wt*result
                start=lo+(T//4 if lo else 0); c2,m2=counts(a,b,lo,hi,start);warm[T]+=wt*row(lo,hi,start,c2,m2)
                if j==take:
                    chosen[T]+=result
                    if T==32768: pieces.append((hi-lo,emitted(a,b,lo,hi)))
    out=dict(sessions=args.sessions,population_sessions=len(off),seed=args.seed,tokenizer_sha256=sha,
             marker_diagnostics=dict(diag),eval={},train={},shuffles=args.shuffles)
    for T in TVALUES:
        misses=np.array(eval_session[T])[:,1]; largest=float(misses.max()); affected=int((misses>0).sum())
        out['eval'][T]=dict(**summarize(ev[T]),affected_sessions=affected,call_miss_ratio_sampling_se=session_se(eval_session[T],len(off)),
            largest_session_missed=int(largest),largest_session_fraction_of_missed=largest/ev[T][3] if ev[T][3] else 0.)
        out['train'][T]=dict(expected_one_rotation=summarize(tr[T]),expected_after_warmup=summarize(warm[T]),
                             sampled_one_rotation=summarize(chosen[T]))
    bins,pad=pack(pieces,32768); out['bins_32k']=dict(n=len(bins),padding_positions=pad,
            leftover_bins_per_shuffle=len(bins)%64,emit_fraction=float(bins.mean()/32768),imbalance=simulate(bins,rb,args.shuffles))
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__': main()
