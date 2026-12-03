"""Data-only replay and whole-session selector; no fitted parameters or losses as inputs."""
import collections, gzip, hashlib, itertools, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

DATA = '/data/train/sessions.jsonl.gz'
D = Path('/workspace')
RANGE = (3000, 6000)  # zero-based, among rows >=1024 characters

def fingerprint(text): return hashlib.sha256(text.encode('utf8')).digest()
def norm(o,k): return (o.get(k) or '').strip().casefold()
def aliases(o): return {norm(o,'repo'),norm(o,'repo_key')}-{''}
def rows():
    with gzip.open(DATA,'rt',encoding='utf8') as f: yield from map(json.loads,f)
def eligible(): return (o for o in rows() if len(o['text'])>=1024)
def spans(s,t):
    a=s.assistant_spans(t); c=s.tool_call_spans(t,a); g=[(x,y) for x,y in s.tool_args_spans(t,c) if x<y];return a,c,g

class Group:
    def __init__(self): self.names=set(); self.texts=set(); self.n=0
    def add(self,o):
        self.names.update(aliases(o)); self.texts.add(fingerprint(o['text'])); self.n+=1

def select(s):
    groups={k:Group() for k in ('diag_fit','diag_eval','long_eval','s2','s3','transfer','gate32')}
    diag_src=(D/'sysmacro-window46/run.py').read_bytes(); assert hashlib.sha256(diag_src).hexdigest()=='c41f378c50205ebed09992f7053c0b9638d02ef86cb00b77d7f25e50221a5a7b'
    env=dict(plan={'fit_repos':64,'holdout_repos':12,'whole_doc_max_utf8_bytes':393216},report={},sha=lambda b: hashlib.sha256(b).hexdigest(),gzip=gzip,json=json,itertools=itertools,collections=collections)
    src=diag_src.decode();exec(src[src.index('def select()'):src.index('fit,ev=select()')],env); fit,ev=env['select'](); diag={i:(k,fingerprint(t)) for k,lst in [('diag_fit',fit),('diag_eval',ev)] for i,t in lst}; del fit,ev
    lref=(D/'hydra-conflictlong46/results.json').read_bytes();assert hashlib.sha256(lref).hexdigest()=='c9ee1fa8a320375967611af3e87ad2dfd8509bfcd0afbde465a5d895de0e85e8'; lref=json.loads(lref)
    long=groups['long_eval']; s2_repos=set(); old=set(); gate=set(); j=-1
    for i,o in enumerate(rows()):
        t=o['text']; aa=aliases(o); repo=norm(o,'repo'); tg=None
        if i in diag:
            k,h=diag[i]; assert fingerprint(t)==h; groups[k].add(o)
        if 768<=i<1800 and long.n<24 and aa and len(t.encode())<=393216:
            gs=[groups[k] for k in ('diag_fit','diag_eval','long_eval')];h=fingerprint(t)
            if not any(aa&g.names or h in g.texts for g in gs):
                tg=spans(s,t)[2]
                if tg:
                    assert s.span_bytes(t,tg)==lref['docs'][long.n]['bytes'];long.add(o)
                    if long.n==24: assert i+1==lref['source_rows_scanned']
        if len(t)<1024: continue
        j+=1
        if 220<=j<460 or 480<=j<720:
            if repo and (tg if tg is not None else spans(s,t)[2]):
                groups['s2' if j<460 else 's3'].add(o)
                if j<460: s2_repos.add(repo)
        elif 960<=j<1600 and len(old)<32 and repo and repo not in s2_repos|old and spans(s,t)[2]:
            old.add(repo);groups['transfer'].add(o)
        elif 1800<=j<3000 and len(gate)<32:
            # Replay original gate selector, which excluded diag_eval but NOT diag_fit, S3 or long_eval.
            if repo and norm(o,'repo_key') and not any(aa & groups[k].names for k in ('s2','transfer','diag_eval','gate32')) and spans(s,t)[2]:
                gate.add(repo);groups['gate32'].add(o)
                if len(gate)==32: assert j==1877
        if j>=1877:break
    assert len(old)==len(gate)==32 and len(s2_repos)==166 and long.n==24
    assert hashlib.sha256(json.dumps(sorted(old)).encode()).hexdigest()=='6a8379df26ae386bceea423445206244cec8522768104e0d311f46a0096bab27'
    assert [len(groups[k].names) for k in ('s2','transfer','diag_eval','gate32')]==[332,64,24,64]
    # Strengthen equality guard for full-session candidates vs text actually ingested in legacy crops too.
    cropped=set()
    for j,o in enumerate(itertools.islice(eligible(),1878)):
        k='s2' if 220<=j<460 else 's3' if 480<=j<720 else 'transfer' if 960<=j<1600 else 'gate32' if 1800<=j<1878 else None
        t=o['text']
        if k and fingerprint(t) in groups[k].texts and (g:=spans(s,t)[2]):
            lo=max(0,g[0][0]-256);cropped.add(fingerprint(t[lo:lo+20480]))
    forbidden=set.union(*(g.names for g in groups.values())); texts=cropped.union(*(g.texts for g in groups.values())); fresh=Group(); chosen=[]; skips=collections.Counter()
    for n,o in enumerate(itertools.islice(eligible(),*RANGE),1):
        t=o['text']; aa=aliases(o); h=fingerprint(t)
        if not norm(o,'repo') or not norm(o,'repo_key'): why='missing_alias'
        elif aa & forbidden: why='historical_alias'
        elif h in texts: why='historical_text'
        elif aa & fresh.names or h in fresh.texts: why='within_panel_duplicate'
        elif not (t.startswith('<|begin_of_text|>') and t.endswith('<|eot_id|>')): why='incomplete_render'
        elif not (g:=spans(s,t))[2]: why='no_tool_arguments'
        else:
            chosen.append((t,g));fresh.add(o)
            if len(chosen)==32:break
            continue
        skips[why]+=1
    assert fresh.n==len(fresh.texts)==32 and fresh.names.isdisjoint(forbidden) and fresh.texts.isdisjoint(texts) and 32+sum(skips.values())==n
    audit=dict(range=list(RANGE),scanned=n,skip_first_reason=dict(skips),historical={k:dict(rows=g.n,aliases=len(g.names),texts=len(g.texts),alias_overlap=len(g.names&fresh.names),text_overlap=len(g.texts&fresh.texts)) for k,g in groups.items()},unique_historical_aliases=len(forbidden),unique_historical_texts_including_crops=len(texts),crop_text_overlap=len(cropped&fresh.texts),repos=fresh.n,aliases=len(fresh.names),distinct_texts=len(fresh.texts))
    return chosen,audit

def encode_panel(chosen,tok,s,decode_offsets):
    panel=[]; d={k:[] for k in ('arg_bytes','arg_targets','other_targets','lexical_tokens','blocks')}
    for t,(a,c,g) in chosen:
        ids=tok.encode(t);assert tok.decode(ids)==t
        off=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,t);assert off is not None
        mask=np.logical_and.reduce([s.model_output_mask(t,off,v) for v in (a,c,g)])
        assert np.array_equal(mask,s.model_output_mask(t,off,g)) and not mask[0] and min(x for x,y in g)>=off[0,1]
        seq=np.array(ids+[tok.eos_id],dtype=np.int64); am=np.r_[mask,False]; nb=sum(len(t[x:y].encode('utf8')) for x,y in g);assert nb==s.span_bytes(t,g)>0 and am.any() and not am[seq==tok.eos_id].any()
        # Block [lo:hi] has input indices lo..hi-1, target indices lo+1..hi.
        # Overlap ONE token at each seam: no skipped or double-scored target.
        blocks=[(seq[lo:lo+1024],am[lo:lo+1024]) for lo in range(0,len(seq)-1,1023)]
        assert np.array_equal(np.concatenate([v[1:] for v,_ in blocks]),seq[1:]) and np.array_equal(np.concatenate([v[1:] for _,v in blocks]),am[1:])
        panel.append(blocks);counts=(nb,int(am.sum()),int((~am[1:]&(seq[1:]!=tok.eos_id)).sum()),len(ids),len(blocks))
        for k,v in zip(d,counts,strict=True):d[k].append(v)
    return panel,d
