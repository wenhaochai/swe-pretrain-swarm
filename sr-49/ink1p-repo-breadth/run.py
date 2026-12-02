#!/usr/bin/env python3
"""Run with python -IB run.py. Only recipe-checked aggregate rows persist."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
import json
import multiprocessing as mp
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent / 'ink1p-extra-substitution'
spec = spec_from_file_location('slot', ARCH / 'run.py')
a = module_from_spec(spec)
spec.loader.exec_module(a)
import networkx as nx

np, torch = a.np, a.torch
SEEDS = a.load(HERE/'plan.json')['seeds']
RECIPE = a.digest((HERE/'run.py').read_bytes() + (HERE/'plan.json').read_bytes() + a.recipe.encode())
ROWS = HERE/'aggregate_rows'
DATA = '/data/train/sessions.jsonl.gz'
ORIG = CROPS = SCAN = None


def originals():
    opener = gzip.open
    @contextmanager
    def limited(path, *args, **kwargs):
        assert str(path) == DATA
        with opener(path, *args, **kwargs) as f:
            yield islice(f, 12000)
    with patch.object(gzip, 'open', limited):
        groups = a.stage.load_repo_grouped_sessions(96, 3)
    assert len(groups) == 96 and sum(len(v) >= 2 for v in groups.values()) >= 76
    return groups


def scan(deny, hashes, limit, cap, per, earlier=False):
    out, audit, seen = defaultdict(list), Counter(), set()
    stop = 'EOF'
    with gzip.open(DATA, 'rb') as f:
        for line in islice(f, limit):
            r = json.loads(line); audit['scanned'] += 1
            if r.get('resolved') != 1:
                audit['unresolved'] += 1; continue
            keys = {a.canon(r[k]) for k in ('repo','repo_key') if r.get(k)}
            if len(keys) != 1 or None in keys:
                audit['bad_identity'] += 1; continue
            rk, = keys
            if rk in deny:
                audit['denied_repo'] += 1; continue
            if (rk not in out and len(out) == cap) or len(out.get(rk, ())) >= per:
                audit['quota'] += 1; continue
            raw = r['text'].encode(); start = raw.find(b'<tool_call>')
            if start < 0:
                audit['no_call'] += 1; continue
            start = max(0, start-4096); crop = raw[start:start+28672]
            if a.base.find_tool_arg_byte_mask(crop).sum() < 160:
                audit['low_arg_bytes'] += 1; continue
            key = a.digest(crop)
            if key in seen or key in hashes:
                audit['duplicate'] += 1; continue
            seen.add(key); out[rk].append(crop)
            if len(out) == cap and (sum(len(v)==2 for v in out.values())>=76 if earlier else len(seen)==cap*per):
                stop = 'target'; break
        else:
            if audit['scanned'] == limit: stop = 'row cap'
    assert not seen & hashes and not deny.intersection(out)
    assert len(seen) == sum(map(len,out.values())) == 2*audit['scanned'] - sum(audit.values())
    return out, seen, dict(audit, accepted=len(seen), repos=len(out), stop=stop)


def universe():
    deny = {a.canon(k) for k in ORIG}; hs = {a.digest(v) for vs in ORIG.values() for v in vs}
    assert None not in deny
    old, seen, audit = scan(deny, hs, 12000, 96, 2, earlier=True)
    ref = a.load(HERE.parent/'ink1p-native-diversity'/'aggregate_rows'/'101-fresh.json')['fresh_audit']
    for k in ('scanned','accepted','repos','stop'): assert audit[k] == ref[k]
    deny.update(old); hs.update(seen)
    crops, _, audit = scan(deny, hs, 25000, 128, 6)
    return crops, dict(audit, denied_repos=len(deny), denied_distinct_crops=len(hs), crop_overlap=0, repo_overlap=0)


def matched(tok, seed):
    groups = defaultdict(lambda: defaultdict(list)); seen = set()
    for repo, crops in CROPS.items():
        for raw in crops:
            ids, spans = tok.encode_with_spans(raw)
            prefix = np.r_[0,np.cumsum(a.base.find_tool_arg_byte_mask(raw))]
            w = np.where(prefix[spans[:,1]] > prefix[spans[:,0]],2.,.35).astype(np.float32)
            for off in range(0,len(ids)-127,128):
                v = ids[off:off+128]; wt = w[off:off+128]; ok = v[:-1] != tok.eos_id
                k = (int(((wt[1:]>1)&ok).sum()), int(ok.sum()))
                if k[0] < 8: continue
                h = a.digest(v.tobytes())
                if h not in seen:
                    seen.add(h); groups[repo][k].append((repo,k,v,wt))
    eligible = sorted(r for r,g in groups.items() if sum(map(len,g.values()))>=16)
    assert len(eligible)>=80, f'{seed}: {len(eligible)} eligible repos <80'
    rng = np.random.default_rng(seed+87119)
    perm = rng.permutation(eligible).tolist(); narrow,broad = perm[:16],perm[16:80]
    graph = nx.DiGraph()
    for rs, quota in [(broad,3),(narrow,12)]:
        for r in rs:
            if rs is broad: graph.add_edge('S',r,capacity=quota)
            else: graph.add_edge(r,'T',capacity=quota)
            for k, items in groups[r].items():
                graph.add_edge(*( (r,k) if rs is broad else (k,r) ), capacity=len(items))
    n, flow = nx.maximum_flow(graph,'S','T',flow_func=nx.algorithms.flow.edmonds_karp)
    assert n==192, f'{seed}: matched flow {n} <192'
    buckets = []
    for rs in (broad,narrow):
        by = defaultdict(list)
        for r in rs:
            for k,items in groups[r].items():
                count = flow[r][k] if rs is broad else flow[k][r]
                rng.shuffle(items); by[k].extend(items[:count])
        buckets.append(by)
    pairs = []
    for k in sorted(buckets[0].keys()|buckets[1].keys()):
        left,right = [b[k] for b in buckets]; rng.shuffle(right)
        pairs.extend(zip(left,right,strict=True))
    rng.shuffle(pairs); assert len(pairs)==192 and all(b[1]==n[1] for b,n in pairs)
    output={}
    for i,(name,rs,cap) in enumerate([('broad',broad,3),('narrow',narrow,12)]):
        records=[pair[i] for pair in pairs]; repos,keys,v,w=zip(*records)
        assert Counter(repos)=={r:cap for r in rs}
        hist=Counter(keys)
        info=dict(eligible_repos=len(eligible), universe_distinct_rich=len(seen), repos=len(rs), per_repo=cap,
                  repo_set_sha256=a.digest(json.dumps(sorted(rs)).encode()), joint_hist={f'{x}/{y}':cnt for (x,y),cnt in sorted(hist.items())})
        output[name]=(torch.from_numpy(np.stack(v)),torch.from_numpy(np.stack(w)),repos,info)
    return output


def path(s,arm): return ROWS/f'{s}-{arm}.json'


def verify(row,s,arm):
    ref=a.load(ARCH/'aggregate_rows'/f'{s}-native.json')
    assert (row['recipe'],row['seed'],row['arm'])==(RECIPE,s,arm)
    for k in ('paired_five_sha256','updates','panel_bytes','panel_sha256','panel_repos'): assert row[k]==ref[k]
    if arm=='native':
        assert {**row,'recipe':ref['recipe']}==ref; return
    ex=row['exposure']; info=row['match']
    assert ex['slot_draws']==110 and ex['slot_rich_pool']==sum(info['joint_hist'].values())==192
    assert info['eligible_repos']>=80 and (info['repos'],info['per_repo'])==((64,3) if arm=='broad' else (16,12))
    assert row['screen']['phys_params']==ref['screen']['phys_params'] and row['screen']['causal_diff']==row['screen']['stateless_diff']==0
    assert all(a.math.isfinite(row['bpb'][k]) for k in a.metrics)


def run(task):
    seed,arm=task; stock=arm=='native'; matchinfo={}; recorded=[]; lookup={}; repos=[]
    def pool(_,tok):
        v,w,rs,info=matched(tok,seed)[arm]; repos.extend(rs); matchinfo.update(info)
        lookup.update((a.digest(x.numpy().tobytes()),j) for j,x in enumerate(v)); assert len(lookup)==192
        return v,w,np.arange(192)
    worker=a.stage.run_stage7_worker
    def observed(args,after_update,observe_batch):
        def observe(idx,ids,w):
            observe_batch(idx,ids,w)
            if not stock: recorded.append(lookup[a.digest(ids[0].numpy().tobytes())])
        return worker(args,after_update=after_update,observe_batch=observe)
    save=a.save
    def capture(_,row):
        row.update(recipe=RECIPE,arm=arm)
        if not stock:
            row['selection']=row.pop('extra_audit'); row['match']=matchinfo; ex=row['exposure']
            for k in ('extra_draws','unique_extra','extra_rich_pool'): ex[k.replace('extra','slot')]=ex.pop(k)
            draws=np.array(recorded,dtype='<i8'); counts=Counter(recorded)
            rng=np.random.default_rng(seed+54321)
            assert recorded==[int(rng.choice(192)) for _ in range(110)] and len(counts)==ex['unique_slot']
            ex.update(slot_indices_sha256=a.digest(draws.tobytes()),slot_repos_seen=len({repos[j] for j in recorded}),
                      slot_multiplicities={str(k):v for k,v in sorted(Counter(counts.values()).items())})
        verify(row,seed,arm); save(path(seed,arm),row)
    with patch.object(a.stage,'load_repo_grouped_sessions',return_value=ORIG),patch.object(a,'extra_segments',return_value=(None,SCAN)),patch.object(a,'extra_pool',pool),patch.object(a.stage,'run_stage7_worker',observed),patch.object(a,'save',capture),patch.object(a,'path',path):
        a.run((seed,'native' if stock else 'extra'))


def main():
    global ORIG,CROPS,SCAN
    if not __debug__: raise RuntimeError('requires assertions')
    ROWS.mkdir(exist_ok=True); ORIG=originals()
    for arms in [('native',),('broad','narrow')]:
        tasks=[(s,arm) for s in SEEDS for arm in arms]
        missing=[t for t in tasks if not path(*t).exists()]
        if missing:
            if 'broad' in arms: CROPS,SCAN=universe(); print('bounded selection',SCAN,flush=True)
            with mp.get_context('fork').Pool(2,maxtasksperchild=1) as p: p.map(run,missing,chunksize=1)
        for t in tasks: verify(a.load(path(*t)),*t)
    pairs={}; sets=set()
    for s in SEEDS:
        b,n=[a.load(path(s,arm)) for arm in ('broad','narrow')]
        assert b['selection']==n['selection'] and b['match']['joint_hist']==n['match']['joint_hist']
        assert {k:v for k,v in b['exposure'].items() if k not in ('slot_repos_seen','distinct_token_sequences')}=={k:v for k,v in n['exposure'].items() if k not in ('slot_repos_seen','distinct_token_sequences')}
        sets.add(n['match']['repo_set_sha256']); pairs[s]={k:b['bpb'][k]-n['bpb'][k] for k in a.metrics}
    assert len(sets)==4
    means={k:fmean(p[k] for p in pairs.values()) for k in a.metrics}
    result=dict(recipe=RECIPE,workers=2,stock_replays_verified=4,torch_version=str(torch.__version__),networkx_version=nx.__version__,broad_minus_narrow=pairs,mean_delta=means,
                promote_broad=all(p['equal_repo']<0 for p in pairs.values()) and means['pooled_byte']<=0,
                limitations='Finite repository, window and optimization draws on overlapping train-only folds. Exact shifted target matching does not isolate breadth from repository content or case mix. No equivalence or generalization claim.')
    out=HERE/'results.json'
    if out.exists(): assert a.load(out)==json.loads(json.dumps(result))
    else: a.save(out,result)

if __name__=='__main__': main()
