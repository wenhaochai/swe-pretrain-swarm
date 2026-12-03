"""Bound the increase in the busiest rank's attention area after extra-row substitution."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('area',HERE.parent/'data-v2-row-area/run.py');area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area);t=area.t

def main():
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    T=a.seq_len;B=a.batch;assert T==32768 and B==8 and a.loop_passes==1 and a.one_win_per_sess
    windows=[-1 if i%a.full_attn_every==a.full_attn_offset%a.full_attn_every else a.sliding_window for i in range(a.layers)]
    cost=lambda bins:t.compute_bin_costs(bins,T,windows);ceiling=float(cost([[(0,0,T,0)]])[0]);p=a.extra_p_max;prob_any=1-(1-p)**B
    tok,ids,cats,offs,hs,_=area.load('data-native-pack-modes').prepare(seed=4949,exclude_seed=4917);rows=[]
    for ep in range(4):
        bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=True,sess_hashes=hs,ctx_warmup=a.ctx_warmup,epoch=ep,win_jitter=bool(a.win_jitter),adaptive_multi_win=bool(a.adaptive_multi_win));actual=[]
        for b in bins:
            v,_,_=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);cu,_,_,_=t.M.doc_boundaries_and_pos_np(v[None,:],eos_id=tok.eos_id);actual.append([(0,int(lo),int(hi),0) for lo,hi in zip(cu,cu[1:])]);assert actual[-1][-1][2]==T
        score=cost(actual);perm=t.build_serpentine_workmatched_perm([0,len(bins)],cost(bins),B,1,a.work_match_block,1000,ep);steps=score[perm].reshape(-1,B);assert np.all(steps<=ceiling+1e-12);mx=steps.max(axis=1);base=float(mx.mean());upper=base+prob_any*(ceiling-base)
        rows.append(dict(epoch=ep,bins=len(bins),steps=len(mx),at_ceiling=int(np.isclose(mx,ceiling,rtol=0,atol=1e-12).sum()),native_mean_rank_max=base,any_substitution_ratio_bound=ceiling/base,independent_plateau_ratio_bound=upper/base))
    print(json.dumps(dict(rows=rows,ceiling=ceiling,p=p,prob_any=prob_any,scope='Fresh 128 native TRAIN sessions excluding previous sample IDs, four crop epochs of same sessions; one shard, no resampling. Native permutation uses stock bin costs, measured maxima use actual EOS. Unsplit T is largest possible stock area (each per-layer segment area is superadditive). Upper bounds on ratio of mean per-step maximum areas, not on individual step latency or official performance. Plateau expectation assumes independent p per rank; unconditional bound needs no draws or delivery assumption.'),indent=2))

if __name__=='__main__':main()
