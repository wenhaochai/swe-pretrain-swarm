"""Measure the shared supervised suffix independently of the extra prefix targets."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-nextt-1pass-60m'))
import screen as S
from screen import np


def run():
    p=S.build_windows(T=256,noninitial_only=True,fresh_split=True,uniform_train=True); wins=p['train_wins']; test=p['val_wins']
    suffix=[]; counts=np.zeros((2,2),dtype=np.int64)
    for ids,c in test:
        tail=c.copy(); tail[:64]=0; suffix.append((ids,tail))
        for j,cut in enumerate((16,64)):
            args=ids[cut:][np.isin(c[cut:],(6,7))]; counts[j]+=(len(args),p['pb_lens'][args].sum())
    assert wins and counts[0,1]>=counts[1,1]>0
    for seed in (397,503):
        plan=np.random.default_rng(seed+900).integers(len(wins),size=(64,4))
        for cut in (64,32):
            args=np.asarray([np.isin(c[cut:],(6,7)).sum() for _,c in wins])[plan].sum()
            density=float(args)/(plan.size*(256-cut))
            primary=[]
            def score_suffix(model,payload):
                primary.append(S.eval_tool_args_bpb(model,suffix,payload['pb_lens']))
            _,_,all_bpb,_=S.run_arm(S.ARMS_12L[0]._replace(steps=64),seed,dict(p,batch_plan=plan,train_warmup=cut),after_train=score_suffix)
            print('RESULT',json.dumps(dict(seed=seed,cut=cut,suffix_bpb=primary[0],train_arg_density=density,all_bpb=all_bpb,eval_counts=counts.tolist(),train_windows=len(wins),eval_windows=len(test))),flush=True)


if __name__=='__main__':run()
