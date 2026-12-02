#!/usr/bin/env python3
"""python -IB run.py (resume completed aggregate rows after interruption)."""
from collections import Counter
import gzip
import hashlib
from itertools import islice
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
from statistics import fmean
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ABL = HERE.parent / 'inkling2-noloop-hc-xsa-60m' / 'ablation'
sys.path.insert(0, str(ABL))
os.environ.update(CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import verify_stage7_balanced as h

stage, base = h.stage, h.base
torch, np = stage.torch, base.np
load = lambda p: json.loads(p.read_text())
seeds = load(HERE / 'plan.json')['seeds']
digest = lambda b: hashlib.sha256(b).hexdigest()
recipe = digest(Path(__file__).read_bytes() + (HERE/'plan.json').read_bytes())
progress = HERE / 'aggregate_rows'
metrics = ('equal_repo','pooled_byte')


def canon(s):
    if not isinstance(s, str):
        return None
    s = re.sub(r'^(?:https?://(?:www\.)?github\.com/|git@github\.com:)', '', s.strip().lower()).rstrip('/').removesuffix('.git')
    # GitHub owners cannot contain underscores; repo names can. Canonicalize
    # conservatively across both field encodings (collisions exclude extra).
    m = re.fullmatch(r'([a-z0-9][a-z0-9-]*)[/_]([a-z0-9._-]+)', s)
    if not m:
        return None
    parts = [re.sub('[^a-z0-9]+','_',v).strip('_') for v in m.groups()]
    if any(v in ('','unknown','none','null','missing','n_a','na','undefined') for v in parts):
        return None
    return '_'.join(parts)


def extra_segments(native):
    deny = {canon(r) for r in native}
    assert None not in deny
    native_hash = {digest(b) for rows in native.values() for b in rows}
    kept, added, counts, audit = [], set(), Counter(), Counter()
    with gzip.open('/data/train/extra/a/sessions.jsonl.gz','rt',encoding='utf-8') as f:
        for line in islice(f,20000):
            row = json.loads(line)
            audit['scanned'] += 1
            if row.get('resolved') != 1:
                audit['unresolved'] += 1; continue
            keys = {canon(row[k]) for k in ('repo_key','repo') if row.get(k)}
            if len(keys)!=1 or None in keys:
                audit['bad_identity'] += 1; continue
            rk, = keys
            if rk in deny:
                audit['native_repo'] += 1; continue
            if counts[rk]>=2 or (rk not in counts and len(counts)>=96):
                audit['quota'] += 1; continue
            raw = row['text'].encode('utf-8')
            anchor = raw.find(b'<tool_call>')
            if anchor<0:
                audit['no_call'] += 1; continue
            anchor = max(0,anchor-4096)
            seg = raw[anchor:anchor+28672]
            if base.find_tool_arg_byte_mask(seg).sum()<160:
                audit['low_arg_bytes'] += 1; continue
            key = digest(seg)
            if key in native_hash or key in added:
                audit['native_hash' if key in native_hash else 'extra_hash'] += 1; continue
            kept.append(seg); added.add(key); counts[rk]+=1
            if len(counts)==96 and sum(n==2 for n in counts.values())>=76:
                break
    assert kept and not (added & native_hash or counts.keys() & deny)
    assert audit['scanned']==sum(audit.values())-audit['scanned']+len(kept)
    return kept, dict(audit, accepted=len(kept), repos=len(counts), two_session_repos=sum(n==2 for n in counts.values()),
                      native_keys_checked=len(deny), native_segments_checked=len(native_hash), accepted_repo_overlap=0, accepted_segment_overlap=0)


def extra_pool(segments,tok):
    ids, weights = [], []
    for raw in segments:
        mask = base.find_tool_arg_byte_mask(raw)
        v, spans = tok.encode_with_spans(raw)
        prefix = np.r_[0,np.cumsum(mask)]
        w = np.where(prefix[spans[:,1]] > prefix[spans[:,0]],2.,.35).astype(np.float32)
        ids.append(v); weights.append(w)
    def pack(parts):
        flat=np.concatenate(parts)
        return torch.from_numpy(flat[:len(flat)//128*128].reshape(-1,128))
    v,w=pack(ids),pack(weights)
    ix=((w[:,1:]>1).sum(1)>=8).nonzero().flatten().numpy()
    assert len(ix)
    return v,w,ix


def archived(seed):
    return next(r for r in load(HERE.parent/'ink1p-arg-window-dose'/'results.json')['runs'] if (r['rich_draws'],r['seed'])==(4,seed))


def verify(r,seed,arm):
    ref=archived(seed)
    assert (r['recipe'],r['seed'],r['arm'],r['updates'],r['exposure']['draws'])==(recipe,seed,arm,110,660)
    for k in ('panel_sha256','panel_bytes','panel_repos'):
        assert r[k]==ref[k]
    assert all(math.isfinite(v) for v in r['bpb'].values())
    assert r['screen']['causal_diff']==r['screen']['stateless_diff']==0
    assert r['screen']['phys_params']==ref['screen']['phys_params']
    if arm=='native':
        assert all(r['exposure'][k]==v for k,v in ref['exposure'].items())
        assert all(r['screen'][k]==v for k,v in ref['screen'].items()) and r['bpb']==ref['bpb']
        assert max(r['raw_abs_errors'].values())<=1e-6
    else:
        assert r['paired_five_sha256']==load(path(seed,'native'))['paired_five_sha256']


def path(seed,arm):
    return progress/f'{seed}-{arm}.json'


def run(task):
    seed,arm=task
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    repos=stage.load_repo_grouped_sessions(96,3)
    fitted=[]
    fit=base.FastByteBPE.fit
    def capture(*a,**kw):
        tok=fit(*a,**kw); fitted.append(tok); return tok
    with patch.object(base.FastByteBPE,'fit',side_effect=capture):
        ds,panel,_,coverage=h.dataset_and_panel(repos,seed)
    tok,=fitted
    assert coverage==next(r for r in load(ABL/'stage7_balanced_coverage.json')['coverage'] if r['seed']==seed)
    audit=None
    ix=[]
    if arm=='extra':
        segments,audit=extra_segments(repos)
        ev,ew,ix=extra_pool(segments,tok)
    rng=np.random.default_rng(seed+54321)
    rich=set(ds['rich_idx'].tolist()); unique=set(); content=set(); paired=hashlib.sha256()
    n=arg=valid=anyrich=updates=0
    model=None
    def observe(idx,ids,w):
        nonlocal n,arg,valid,anyrich
        batch=idx.tolist()
        assert len(batch)==6 and all(i in rich for i in batch[:4])
        actual=[('native',i) for i in batch]
        if arm=='extra':
            j=int(rng.choice(ix))
            # The stock worker passes fresh tensors from advanced indexing, not
            # views into the training set. Its loss is computed after this hook.
            ids[0].copy_(ev[j]); w[0].copy_(ew[j]); actual[0]=('extra',j)
        paired.update(idx[1:].tobytes()+ids[1:].numpy().tobytes()+w[1:].numpy().tobytes())
        unique.update(actual); content.update(digest(v.numpy().tobytes()) for v in ids)
        anyrich+=sum(i in rich for i in batch[4:])
        ok=ids[:,:-1]!=ds['eos_id']; arg+=int(((w[:,1:]>1)&ok).sum()); valid+=int(ok.sum()); n+=6
    def after(step,m):
        nonlocal updates,model
        updates+=1; assert updates==step; model=m
    print(seed,arm,'training',flush=True)
    result=stage.run_stage7_worker((h.CTRL,h.ARMS[h.CTRL],ds),after_update=after,observe_batch=observe)
    assert next(model.parameters()).device.type=='cpu'
    vals=[stage.eval_tool_args_bpb(model,ws,ds['bos_id'],ds['eos_id']) for ws in panel.values()]
    weights=[sum(w[2] for w in ws) for ws in panel.values()]
    scores=dict(equal_repo=fmean(vals),pooled_byte=math.fsum(v*b for v,b in zip(vals,weights))/sum(weights))
    screen={k:result[k] for k in archived(seed)['screen']}
    errors=None
    if arm=='native':
        ref=next(r for r in load(ABL/'results_stage7_noloop_hc_xsa_4seed.json')['runs'] if (r['arm'],r['seed'])==(h.CTRL,seed))
        raw=next(r['proxy_bpb']['raw_final'] for r in load(ABL/'swa_panel_results.json')['runs'] if r['seed']==seed)
        errors={k:abs(screen[k]-ref[k]) for k in ('step0_loss','seen_bpb','unseen_bpb')}
        errors.update(equal_repo=abs(scores['equal_repo']-raw['equal_repo']),pooled_byte=abs(scores['pooled_byte']-raw['pooled']))
    row=dict(recipe=recipe,seed=seed,arm=arm,updates=updates,panel_sha256=coverage['panel_sha256'],panel_repos=len(panel),panel_bytes=sum(weights),
             bpb=scores,screen=screen,raw_abs_errors=errors,extra_audit=audit,paired_five_sha256=paired.hexdigest(),
             exposure=dict(draws=n,unique_windows=len(unique),unique_native=sum(a=='native' for a,_ in unique),unique_extra=sum(a=='extra' for a,_ in unique),
                           distinct_token_sequences=len(content),extra_draws=110 if arm=='extra' else 0,extra_rich_pool=len(ix),rich_pool=len(rich),all_pool=len(ds['all_idx']),
                           all_draws=2*updates,all_draws_rich=anyrich,actual_rich_draws=4*updates+anyrich,arg_targets=arg,eligible_targets=valid,arg_target_fraction=arg/valid))
    verify(row,seed,arm)
    save(path(seed,arm),row)
    print(seed,arm,'verified',flush=True)


def save(p,obj):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        print(json.dumps(obj,indent=2,allow_nan=False),file=f); f.flush(); os.fsync(f.fileno())
    os.link(tmp,p); tmp.unlink()


def main():
    if not __debug__: raise RuntimeError('Assertions required')
    progress.mkdir(exist_ok=True)
    rows={}
    with mp.get_context('spawn').Pool(2,maxtasksperchild=1) as pool:
        for arm in ('native','extra'):
            pool.map(run,[(s,arm) for s in seeds if not path(s,arm).exists()],chunksize=1)
            for s in seeds:
                r=load(path(s,arm)); verify(r,s,arm); rows[s,arm]=r
    assert all(rows[s,'extra']['extra_audit']==rows[seeds[0],'extra']['extra_audit'] for s in seeds)
    pairs={s:{k:rows[s,'extra']['bpb'][k]-rows[s,'native']['bpb'][k] for k in metrics} for s in seeds}
    mean={k:fmean(p[k] for p in pairs.values()) for k in metrics}
    summary={}
    for arm in ('native','extra'):
        er=[rows[s,arm]['exposure'] for s in seeds]
        summary[arm]=dict(mean_bpb={k:fmean(rows[s,arm]['bpb'][k] for s in seeds) for k in metrics},
                          arg_target_fraction=sum(x['arg_targets'] for x in er)/sum(x['eligible_targets'] for x in er),
                          mean_unique_windows=fmean(x['unique_windows'] for x in er),mean_distinct_sequences=fmean(x['distinct_token_sequences'] for x in er))
    result=dict(status='verified complete',torch_version=str(torch.__version__),workers=2,recipe=recipe,summary=summary,extra_minus_native=pairs,
                mean_delta=mean,passes_research_promotion_gate=all(p['equal_repo']<0 for p in pairs.values()) and mean['pooled_byte']<=0,
                limitations='Rich eligibility matches, not argument density. Bounded extra sample, overlapping native folds and short proxy; no official evaluation.')
    out=HERE/'results.json'
    if out.exists(): assert load(out)==json.loads(json.dumps(result))
    else: save(out,result)

if __name__=='__main__': main()
