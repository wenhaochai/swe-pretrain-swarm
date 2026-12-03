"""Test whether supervising only argument targets in 32..63 beats supervising all roles there."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-nextt-1pass-60m'))
import screen as S
from screen import np


def run():
    p=S.build_windows(T=256,noninitial_only=True,fresh_split=True,uniform_train=True,tile_context=64); wins=p['train_wins']; test=p['val_wins']
    prior={tuple((r['seed'],r['cut'])):r['tile_bpb'] for r in json.loads((Path(__file__).resolve().parents[1]/'data-v2-warmup-tileeval/attempt.json').read_text())['arms']}
    suffix=[(ids,np.where(np.arange(256)>=64,c,0)) for ids,c in test]
    tiles=p['tiles']; tile_counts=np.zeros(2,dtype=np.int64)
    for ids,c in tiles:
        assert not np.any(c[:64]); args=ids[np.isin(c,(6,7))]; tile_counts+=(len(args),p['pb_lens'][args].sum())
    assert tile_counts.tolist()==[26852,68075] and np.array_equal(tile_counts,p['tile_counts'])
    def arg_prefix(elig,cats):
        out=elig.copy(); out[:,32:64]=np.isin(cats[:,32:64],(6,7)); return out
    for seed in (397,503):
        plan=np.random.default_rng(seed+900).integers(len(wins),size=(64,4))
        for arm,extra in (('full_cut32',{}),('arg_only_32_64',{'elig_rule':arg_prefix})):
            sup=int(sum((256-32 if arm=='full_cut32' else 192+int(np.isin(wins[i][1][32:64],(6,7)).sum())) for i in plan.ravel()))
            primary=[]
            def score_all(model,payload):
                primary.extend(S.eval_tool_args_bpb(model,w,payload['pb_lens']) for w in (tiles,suffix))
            _,_,all_bpb,_=S.run_arm(S.ARMS_12L[0]._replace(steps=64),seed,dict(p,batch_plan=plan,train_warmup=32,**extra),after_train=score_all)
            if arm=='full_cut32': assert abs(primary[0]-prior[seed,32])<1e-12
            print('RESULT',json.dumps(dict(seed=seed,arm=arm,tile_bpb=primary[0],centered_suffix_bpb=primary[1],all_bpb=all_bpb,stock_cut64_tile_bpb=prior[seed,64],supervised_positions=sup,tile_counts=tile_counts.tolist())),flush=True)


if __name__=='__main__':run()
