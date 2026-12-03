"""Instrument the pinned loader without changing its codec inputs or historical fit rows."""
from collections import defaultdict
from types import SimpleNamespace
import hashlib
import numpy as np


def instrument(source,stage):
    def add(anchor,extra):
        nonlocal source
        assert source.count(anchor)==1,anchor
        source=source.replace(anchor,extra+anchor)
    stage.fit_source_records=[];stage.legacy=[];stage.controls=[]
    add('            docs.append((repo, text[lo:hi]', '            fit_source_records.append((repo,text,spans,lo,(obj.get("repo_key") or "").strip().casefold()))\n')
    add('            docs.append((repo,text[lo:hi]', '            controls.append((repo,text,(obj.get("repo_key") or "").strip().casefold()))\n')
    source=source.replace('    for repo, text, spans in docs:', '    for idx,(repo, text, spans) in enumerate(docs):')
    add('            train_repos.add(repo)', '            legacy.append((idx,int(off[start,0]),int(off[stop-1,1])))\n')
    return source


def measure(meta,indices):
    intervals=defaultdict(list); repos=set(); args=out=0; starts=[]; uniq=set(); covered_out=0
    for i in indices:
        sess,repo,a,b,arg,lo,hi,n=meta[i];intervals[sess].append((a,b));repos.add(repo);uniq.add((sess,a,b));args+=arg;out+=int(a<lo or b>hi);starts.append(a/n)
    union=extent=0
    for vals in intervals.values():
        vals.sort();end=0;extent+=max(b for a,b in vals)-vals[0][0]
        for a,b in vals:union+=max(0,b-max(a,end));end=max(end,b)
    return dict(draws=len(indices),unique_ranges=len(uniq),sessions=len(intervals),repos=len(repos),arg_targets=args,supervised_targets=158*len(indices),arg_fraction=args/(158*len(indices)),ranges_not_inside_original_crop=out,unique_render_chars=union,summed_session_extent_chars=extent,mean_normalized_char_start=float(np.mean(starts)))


def make(s,x,y,w):
    from nanotb import score
    from nanotb.appl import decode_offsets
    tok=s.head_tok;eos=tok.eos_id;dec=SimpleNamespace(detokenize=tok.decode)
    old=w.numpy();legacy=s.legacy;assert len(legacy)==len(old)==1469
    by=defaultdict(list)
    for row,(idx,a,b) in enumerate(legacy):by[idx].append((row,a,b))
    fit=[(repo,t,key) for repo,t,_,_,key in s.fit_source_records if repo in s.head_fit_repos]; held=s.controls+[(repo,t,key) for repo,t,_,_,key in s.fit_source_records if repo not in s.head_fit_repos]
    def identities(rows):return ({v for r,t,key in rows for v in (r,key) if v},{hashlib.sha256(t.encode()).digest() for r,t,key in rows})
    for a,b in zip(identities(fit),identities(held),strict=True):assert a.isdisjoint(b)
    nx=np.empty_like(x.numpy());ny=np.empty_like(y.numpy());nw=np.empty_like(old);std=[];wide=[];Ntot=0;zeroarg=0;dup=0
    for idx,(repo,t,g,lo,key) in enumerate(s.fit_source_records):
        if idx not in by:continue
        assert repo in s.head_fit_repos
        ids=np.asarray(tok.encode(t),dtype=np.int64);assert tok.decode(ids.tolist())==t
        off=decode_offsets(dec,ids,t);assert off is not None and off[-1,1]==len(t)
        a=score.assistant_spans(t);c=score.tool_call_spans(t,a);assert g==[(u,v) for u,v in score.tool_args_spans(t,c) if u<v]
        mask=score.model_output_mask(t,off,g);assert np.array_equal(mask,mask & score.model_output_mask(t,off,a) & score.model_output_mask(t,off,c))
        valid=np.r_[True,off[1:,0]>=off[:-1,1],True];L=len(ids);W=159;potential=np.arange(L-W+1);ep=np.r_[0,np.cumsum(ids==eos)]
        starts=potential[valid[potential]&valid[potential+1]&valid[potential+W]&(ep[potential]==ep[potential+W])];N=len(starts);Ntot+=N;k=len(by[idx]);assert N>=k>0
        sel=starts[((2*np.arange(k)+1)*N)//(2*k)];assert np.all(np.diff(sel)>0)
        for (row,u,v),st in zip(by[idx],sel,strict=True):
            assert row==len(wide);en=st+W;block=ids[st:en];ma=mask[st:en].copy();ma[0]=False
            nx[row]=np.r_[eos,block];ny[row]=np.r_[block,eos];nw[row]=np.r_[np.where(ma,1.,.22),0.];nw[row,0]=0
            left=int(off[st,0]);right=int(off[en-1,1]); hi=min(len(t),lo+20480)
            assert (0<=left<right<=len(t) and tok.decode(block.tolist())==t[left:right] and valid[st] and valid[st+1] and valid[en] and (block!=eos).all())
            assert tok.decode(y[row,:-1].tolist())==t[lo+u:lo+v]
            std.append((idx,repo,lo+u,lo+v,int((old[row]==1.).sum()),lo,hi,len(t)));wide.append((idx,repo,left,right,int(ma.sum()),lo,hi,len(t)));zeroarg+=int(not ma.any());dup+=int((lo+u,lo+v)==(left,right))
    assert len(wide)==1469 and len({r[1] for r in wide})==152 and np.array_equal(nx[:,1:],ny[:,:-1]) and (nx[:,0]==eos).all() and (ny[:,-1]==eos).all() and (nw[:,[0,-1]]==0).all() and np.isin(nw[:,1:-1],np.array([.22,1],dtype=nw.dtype)).all();assert (np.array([r[4] for r in wide])==(nw==1).sum(axis=1)).all()
    sets={'population':range(len(wide)),**{str(seed):np.random.default_rng(seed).integers(0,len(wide),size=(256,2)).ravel() for seed in (46211,46212)}}
    exp={k:{'standard':measure(std,ii),'widefit':measure(wide,ii)} for k,ii in sets.items()};exp.update(eligible_starts=Ntot,wide_zero_arg_ranges=zeroarg,identical_slot_ranges=dup,selected_fit_sessions=len(fit),zero_quota_fit_sessions=len(fit)-len(by),fit_vs_original_transfer_alias_and_fulltext_overlaps=0)
    return nx,ny,nw,exp
