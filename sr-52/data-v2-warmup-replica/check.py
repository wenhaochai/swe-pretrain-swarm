"""Paired short-context scratch quality; evaluation mask stays fixed."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-nextt-1pass-60m'))
import screen as S
from screen import np


def run():
    p=S.build_windows(noninitial_only=True,fresh_split=True); wins=p['train_wins']; test=p['val_wins']; assert wins and test
    def counts(w,cut):
        ids,c=w; args=ids[cut:][np.isin(c[cut:],(6,7))]; return len(args),int(p['pb_lens'][args].sum())
    ev=np.sum([counts(w,16) for w in test],axis=0).tolist()
    for seed in (379,487):
        plan=np.random.default_rng(seed+900).integers(len(wins),size=(108,4))
        for cut in (24,12):
            exp=np.asarray([counts(w,cut) for w in wins])[plan].sum(axis=(0,1)).tolist()
            _,_,bpb,_=S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,dict(p,batch_plan=plan,train_warmup=cut))
            print('RESULT',json.dumps(dict(seed=seed,cut=cut,train_args=exp,eval_args=ev,train_windows=len(wins),eval_windows=len(test),bpb=bpb)),flush=True)


if __name__=='__main__':run()
