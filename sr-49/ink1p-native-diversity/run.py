#!/usr/bin/env python3
"""Run with python -IB run.py. Only aggregate rows persist across invocations."""
from collections import Counter
from importlib.util import spec_from_file_location, module_from_spec
from itertools import islice
from pathlib import Path
from statistics import fmean
from unittest.mock import patch
import gzip
import json
import multiprocessing as mp

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent / 'ink1p-extra-substitution'
spec = spec_from_file_location('substitution', ARCH / 'run.py')
a = module_from_spec(spec)
spec.loader.exec_module(a)
plan = a.load(HERE / 'plan.json')
seeds = plan['seeds']
recipe = a.digest((HERE/'run.py').read_bytes() + (HERE/'plan.json').read_bytes() + a.recipe.encode())
progress = HERE/'aggregate_rows'
ORIG = FRESH = None  # shared read-only fork inputs, never persisted


def select(original):
    deny = {a.canon(k) for k in original}
    assert None not in deny
    original_hash = {a.digest(b) for rows in original.values() for b in rows}
    seen, kept, counts, audit = set(), [], Counter(), Counter()
    stop = 'EOF'
    with gzip.open('/data/train/sessions.jsonl.gz', 'rb') as f:
        for line in islice(f, 120000):
            r = json.loads(line)
            audit['scanned'] += 1
            if r.get('resolved') != 1:
                audit['unresolved'] += 1; continue
            keys = {a.canon(r[k]) for k in ('repo_key','repo') if r.get(k)}
            if len(keys) != 1 or None in keys:
                audit['bad_identity'] += 1; continue
            rk, = keys
            if rk in deny:
                audit['original_repo'] += 1; continue
            if counts[rk] >= 2 or (rk not in counts and len(counts) >= 96):
                audit['quota'] += 1; continue
            raw = r['text'].encode('utf-8')
            start = raw.find(b'<tool_call>')
            if start < 0:
                audit['no_call'] += 1; continue
            start = max(0,start-4096)
            seg = raw[start:start+28672]
            if a.base.find_tool_arg_byte_mask(seg).sum() < 160:
                audit['low_arg_bytes'] += 1; continue
            key = a.digest(seg)
            if key in seen or key in original_hash:
                audit['original_hash' if key in original_hash else 'repeat_hash'] += 1; continue
            seen.add(key); kept.append(seg); counts[rk] += 1
            if len(counts) == 96 and sum(v==2 for v in counts.values()) >= 76:
                stop = 'target'; break
        else:
            if audit['scanned'] == 120000: stop = 'record cap'
    assert not deny.intersection(counts) and not original_hash.intersection(seen)
    assert len(seen)==len(kept)==sum(counts.values()) and len(kept)>=16 and 8<=len(counts)<=96 and max(counts.values())<=2
    assert audit['scanned'] == sum(audit.values())-audit['scanned']+len(kept)
    return kept, dict(audit,stop=stop,accepted=len(kept),repos=len(counts),two_session_repos=sum(v==2 for v in counts.values()),
                      max_accepted_per_repo=max(counts.values()),original_keys=len(deny),original_distinct_crops=len(original_hash),repo_overlap=0,crop_overlap=0)


def archived(s, arm):
    return a.load(ARCH/'aggregate_rows'/f'{s}-{arm}.json')


def path(s, arm):
    return progress/f'{s}-{arm}.json'


def verify(row, seed, arm):
    assert (row['recipe'],row['seed'],row['arm'])==(recipe,seed,arm)
    ref = archived(seed,'native'); extra = archived(seed,'extra')
    for k in ('updates','panel_sha256','panel_repos','panel_bytes','paired_five_sha256'):
        assert ref[k]==row[k]==extra[k]
    if arm=='native':
        assert {**row,'recipe':ref['recipe']} == ref
    else:
        for k in ('draws','rich_pool','all_pool','all_draws','all_draws_rich','actual_rich_draws','unique_native'):
            assert row['exposure'][k]==extra['exposure'][k]
        ex=row['exposure']; au=row['fresh_audit']
        assert ex['fresh_draws']==110 and ex['fresh_rich_pool']>=110
        assert 8<=au['repos']<=96 and au['accepted']>=16 and au['max_accepted_per_repo']<=2 and au['repo_overlap']==au['crop_overlap']==0
        assert row['screen']['phys_params']==ref['screen']['phys_params'] and row['screen']['causal_diff']==row['screen']['stateless_diff']==0
        assert all(a.math.isfinite(row['bpb'][k]) for k in a.metrics)


def run(task):
    seed, arm=task
    # Preserve archived worker including its checks; adapt its 'extra' source
    # in memory. Never enter archived extra file loader or write in ARCH.
    backend = 'native' if arm=='native' else 'extra'
    def pool(segs,tok):
        v,w,ix = pack(segs,tok)
        assert len(ix)>=110
        return v,w,ix
    pack=a.extra_pool
    def source(repos):
        assert repos is ORIG and FRESH is not None
        return FRESH
    def capture(_,row):
        row.update(recipe=recipe,arm=arm)
        if arm=='fresh':
            row['fresh_audit']=row.pop('extra_audit')
            ex=row['exposure']
            for k in ('extra_draws','unique_extra','extra_rich_pool'):
                ex[k.replace('extra','fresh')]=ex.pop(k)
        verify(row,seed,arm); save(path(seed,arm),row)
    save=a.save
    with patch.object(a.stage,'load_repo_grouped_sessions',return_value=ORIG), patch.object(a,'extra_segments',source), patch.object(a,'extra_pool',pool), patch.object(a,'save',capture), patch.object(a,'path',path):
        a.run((seed,backend))


def summarize(rows):
    pairs={}; means={}; direction={}; exposures={}
    for comp in ('native','extra'):
        pairs[comp]=p={s:{k:rows[s,'fresh']['bpb'][k]-archived(s,comp)['bpb'][k] for k in a.metrics} for s in seeds}
        means[comp]={k:fmean(x[k] for x in p.values()) for k in a.metrics}
        direction[comp]=next((name for sign,name in ((1,'fresh lower'),(-1,comp+' lower')) if all(sign*x['equal_repo']<0 for x in p.values()) and sign*means[comp]['pooled_byte']<0),'mixed or inconclusive')
    for s in seeds:
        exposures[s]=e={}
        for arm,src,r in [('fresh','fresh',rows[s,'fresh']),('extra','extra',archived(s,'extra'))]:
            x=r['exposure']; au=r[src+'_audit']
            e[arm]=dict(replacement_windows=x['unique_'+src],unique_windows=x['unique_windows'],distinct_sequences=x['distinct_token_sequences'],rich_pool=x[src+'_rich_pool'],repos=au['repos'],crops=au['accepted'],arg_target_fraction=x['arg_target_fraction'])
    differs=lambda keys:any(e['fresh'][k]!=e['extra'][k] for e in exposures.values() for k in keys)
    return dict(recipe=recipe,status='verified complete',workers=2,seeds=seeds,torch_version=str(a.torch.__version__),fresh_minus_archived=pairs,mean_delta=means,directional_screen=direction,exposure=exposures,
                diversity_unmatched=differs(('replacement_windows','unique_windows','distinct_sequences')),pool_unmatched=differs(('rich_pool','repos','crops')),arg_exposure_unmatched=differs(('arg_target_fraction',)),
                limitations='Descriptive paired results on overlapping train-only folds. Null contrasts do not establish equivalence. Neither matched slot count nor comparable uniqueness isolates provenance.')


def main():
    global ORIG,FRESH
    if not __debug__: raise RuntimeError('assertions required')
    progress.mkdir(exist_ok=True); rows={}
    ORIG=a.stage.load_repo_grouped_sessions(96,3)
    for arm in ('native','fresh'):
        missing=[(s,arm) for s in seeds if not path(s,arm).exists()]
        if missing:
            if arm=='fresh': FRESH=select(ORIG)
            with mp.get_context('fork').Pool(2,maxtasksperchild=1) as pool: pool.map(run,missing,chunksize=1)
        for s in seeds:
            row=a.load(path(s,arm)); verify(row,s,arm); rows[s,arm]=row
    assert all(rows[s,'fresh']['fresh_audit']==rows[seeds[0],'fresh']['fresh_audit'] for s in seeds)
    result=summarize(rows); out=HERE/'results.json'
    if out.exists(): assert a.load(out)==json.loads(json.dumps(result))
    else: a.save(out,result)

if __name__=='__main__': main()
