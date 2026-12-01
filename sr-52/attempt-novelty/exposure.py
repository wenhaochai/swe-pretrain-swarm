"""Train-only PPS exposure audit, outside the submitted recipe. Run with python -I."""
import argparse
import collections
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train
from action_overlap import secondary_weights
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans


def run(data, divisor, seed):
    root = Path(data)
    t, offs = train.load_source_tokens(root/'train')
    meta, elapsed, err = train.AsyncMetadataScanner(str(root/'train'), len(offs), timeout_s=300).join()
    assert meta is not None, err
    resolved, repos, insts = meta
    def selected(repo):
        return repo and int.from_bytes(hashlib.blake2b(repo.encode(), digest_size=8, person=f'exp52-{seed}'.encode()).digest(), 'little') % divisor == 0
    keep = np.array([i for i,r in enumerate(repos) if selected(r) and insts[i]])
    r = [repos[i] for i in keep]; inst = [insts[i] for i in keep]
    res = resolved[keep]; lens = np.diff(offs[keep], axis=1).ravel()
    end = np.cumsum(lens); off = np.stack([end-lens, end], axis=1)
    toks = np.empty(end[-1], dtype=t.dtype); cats = np.zeros(end[-1], dtype=np.uint8)
    dec = train.SourceDecoder(str(root/'tokenizer/tokenizer.json')); sizes = np.array([len(b) for b in dec.pb]); mult = collections.Counter(inst)
    for i, j in enumerate(keep):
        a,b = offs[j]; x = t[a:b]; lo,hi = off[i]; toks[lo:hi] = x
        if mult[inst[i]] < 2:
            continue
        raw = b''.join(map(dec.pb.__getitem__, x.tolist())); text = raw.decode()
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        char = np.frombuffer(raw, dtype=np.uint8); char_to_byte = np.r_[np.flatnonzero((char & 192) != 128), len(raw)]
        boundaries = np.cumsum(sizes[x]); assert len(char_to_byte) == len(text)+1 and boundaries[-1] == len(raw)
        for l,h in spans:
            u,v = np.searchsorted(boundaries, char_to_byte[[l,h]], side='right'); cats[lo+u:lo+v] = 6
    opts = dict(offs=off,meta=(res,r,inst),prompt_hashes=np.arange(len(keep)), holdout_set=set(),T=32768,one_win_per_sess=True,tier_a_frac=.85,repo_alpha=.5,res0_rel=.16,dup_rel=.22)
    plans={}; captured={}
    for arm in ('baseline','actual','constant','exact'):
        def calc(toks,cats,offs,by_inst,is_prim,dup_rel):
            w,s = secondary_weights(toks,cats,offs,by_inst,is_prim,dup_rel,limit=None if arm=='exact' else 512)
            captured[arm] = w.copy(); captured['secondary'] = ~is_prim
            if arm=='constant' and (~is_prim).any(): w[~is_prim] = np.mean(w[~is_prim])
            return w,s
        with patch.object(train,'secondary_weights',calc):
            plans[arm],repo_ids,_ = train.compute_selection_plan(**opts, **({} if arm=='baseline' else dict(toks=toks,cats=cats)))
    sec = captured['secondary']; eff = np.minimum(lens,opts['T']); print('repos docs secondary',len(set(r)),len(keep),sum(sec))
    for arm,p in plans.items():
        mass = p*eff
        print(arm,'expected_mass', mass.sum(),'secondary_share', mass[sec].sum()/mass.sum(), 'resolved_share', mass[res==1].sum()/mass.sum())
    for a,b in [('actual','baseline'),('actual','constant'),('actual','exact')]:
        print(a,b,'redistributed_mass_fraction', (eff*np.abs(plans[a]-plans[b])).sum()/(2*np.dot(eff,plans[a])))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coupling import audit
    audit(plans,repo_ids,eff)
    # Recover fractions from the linear secondary-weight formula.
    err = (captured['actual']-captured['exact'])[sec]/(.5*(1.-opts['dup_rel']))
    print('sketch_abs_err_mean_p95_max',np.abs(err).mean(),*np.quantile(np.abs(err),[.95,1.]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='/data');p.add_argument('--divisor',type=int,default=64);p.add_argument('--seed',type=int,default=0);run(**vars(p.parse_args()))
