"""Compare static uniform crops against refreshing same-session crops on repeat slot visits."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-nextt-1pass-60m'))
import screen as S
from screen import np


def run():
    p=S.build_windows(T=256,noninitial_only=True,fresh_split=True,uniform_train=True,tile_context=64,refresh_pairs=True)
    wins=p['train_wins']; alts=p['alt_wins']; test=p['val_wins']; n=len(wins); assert len(alts)==n>0
    pool=wins+alts
    suffix=[(ids,np.where(np.arange(256)>=64,c,0)) for ids,c in test]
    tiles=p['tiles']; tile_counts=np.zeros(2,dtype=np.int64)
    for ids,c in tiles:
        assert not np.any(c[:64]); args=ids[np.isin(c,(6,7))]; tile_counts+=(len(args),p['pb_lens'][args].sum())
    assert tile_counts.tolist()==[26852,68075] and np.array_equal(tile_counts,p['tile_counts'])
    for seed in (431,557):
        base_plan=np.random.default_rng(seed+900).integers(n,size=(64,4))
        visits={}; refresh_plan=base_plan.copy(); refreshed=0
        for r in range(64):
            for c in range(4):
                idx=int(base_plan[r,c]); v=visits.get(idx,0); visits[idx]=v+1
                if v&1:
                    refresh_plan[r,c]=idx+n
                    refreshed+=int(not np.array_equal(wins[idx][0],alts[idx][0]))
        for arm,plan in (('static_uniform',base_plan),('refresh_repeat',refresh_plan)):
            args=int(sum(np.isin(pool[int(i)][1][64:],(6,7)).sum() for i in plan.ravel()))
            density=args/(plan.size*(256-64))
            primary=[]
            def score_all(model,payload):
                primary.extend(S.eval_tool_args_bpb(model,w,payload['pb_lens']) for w in (tiles,suffix))
            _,_,all_bpb,_=S.run_arm(S.ARMS_12L[0]._replace(steps=64),seed,dict(p,train_wins=pool,batch_plan=plan,train_warmup=64),after_train=score_all)
            print('RESULT',json.dumps(dict(seed=seed,arm=arm,tile_bpb=primary[0],centered_suffix_bpb=primary[1],all_bpb=all_bpb,refreshed_slots=refreshed if arm=='refresh_repeat' else 0,train_arg_density=density,tile_counts=tile_counts.tolist(),train_windows=n)),flush=True)


if __name__=='__main__':run()
