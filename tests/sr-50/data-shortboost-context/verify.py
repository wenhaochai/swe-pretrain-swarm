"""Recompute the reported effects and compare support to the frozen panel, without fitting."""
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path


def verify(path):
    r=json.loads(path.read_bytes())
    parent=(Path(__file__).resolve().parent.parent/'data-shortboost-proxy/results.json').read_bytes()
    assert hashlib.sha256(parent).hexdigest()==r['parent_results_sha256']; p=json.loads(parent)
    assert r['status']=='complete' and 0<r['elapsed_seconds']<900
    assert set(r['seeds'])=={'51862','51863'} and r['held_plan_sha256']==p['held_plan_sha256']
    def near(a,b): return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-11)
    pooled=[]; macro=[]
    for key,s in r['seeds'].items():
        orig=p['seeds'][key]; rows=s['per_repo']; supported=[v for v in rows if v['raw_bytes']]
        B=sum(row['raw_bytes'] for row in rows); N=sum(row['targets'] for row in rows)
        ids=lambda rows:[(v['held_native_index'],v['raw_bytes'],v['targets']) for v in rows]
        assert ids(rows)==ids(orig['per_repo']); assert len(rows)==32 and (B,N,len(supported))==(15197,4279,28)
        assert s['parent_stream_sha256']==orig['stream_sha256'] and s['train_category_counts']==orig['train_category_counts']
        assert s['input_tokens']==49152 and s['original_crop_tokens']==24576 and s['valid_targets']==sum(s['train_category_counts'])
        assert s['adequate_support'] and s['train_argument_targets']==sum(s['train_category_counts'][6:8])>=1024
        au=s['audit']; assert au['checked_batches']==192 and au['max_relative_mass_error']<=2e-6 and min(au['short_mass_gain'].values())>0
        for arm,stat in s['arms'].items():
            assert stat['updates']==192
            for probe in (stat['init_probe'],stat['final_probe']):
                assert probe['distant_prefix_effect']>1e-5 and max(probe['cross_window_leak'],probe['suffix_leak'])<=1e-6
            arg=stat['arg']; assert (arg['arg_raw_bytes'],arg['targets'])==(B,N)
            for groups in [('short','wide'),('copy','synth')]:
                for field in ('arg_raw_bytes','targets','nll_nats'): assert near(arg[field],sum(stat[g][field] for g in groups))
            assert near(sum(v[arm+'_nll_nats'] for v in rows),arg['nll_nats']) and near(stat['arg_bpb'],arg['nll_nats']/(B*math.log(2)))
        for v in rows:
            assert near(v['delta_bits'],(v['boost_nll_nats']-v['control_nll_nats'])/math.log(2))
            assert near(v['delta_bpb'],v['delta_bits']/v['raw_bytes']) if v['raw_bytes'] else v['delta_bpb'] is None
        ds=[v['delta_bpb'] for v in supported]; bits=sum(v['delta_bits'] for v in rows); sm=s['repo_summary']
        assert near(bits/B,s['delta_arg_bpb']) and near(s['arms']['boost']['arg_bpb']-s['arms']['control']['arg_bpb'],bits/B)
        assert near(sm['macro_mean'],st.mean(ds)) and near(sm['macro_median'],st.median(ds))
        assert [sm[k] for k in ('improved','tied','worsened')]==[sum(d<0 for d in ds),ds.count(0),sum(d>0 for d in ds)]
        top=max(supported,key=lambda v:abs(v['delta_bits'])); assert sm['top_abs_contributor_index']==top['held_native_index'] and near(sm['micro_without_top'],(bits-top['delta_bits'])/(B-top['raw_bytes']))
        pooled.append(bits/B); macro.append(st.mean(ds))
    assert near(r['mean_delta_arg_bpb'],st.mean(pooled)) and near(r['mean_equal_repo_delta_bpb'],st.mean(macro))
    assert r['decision']==('favorable' if max(pooled)<0 else 'unfavorable' if min(pooled)>0 else 'mixed')
    print('Verified both pairs, frozen support, causal probes, pooled and equal-repo arithmetic.')


if __name__=='__main__': verify(Path(sys.argv[1]))
