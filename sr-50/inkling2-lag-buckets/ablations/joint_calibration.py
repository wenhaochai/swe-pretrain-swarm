"""Joint vs sequential checkpoint/temperature selection with untouched assessment repositories."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import multiprocessing as mp
from pathlib import Path
import sys
import math
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gain_plasticity import R, G, BASE

TAUS = [round(.88+.02*k,4) for k in range(21)]
UNIT = TAUS.index(1.)


def choices(tables, byte_counts):
    """Input is per-window total NLL at each tau, in nats."""
    b = np.asarray(byte_counts); winners = {}; best = {}
    for mode,nll in tables.items():
        curves = [nll[part].sum(axis=0)/(math.log(2)*b[part].sum()) for part in (slice(None),slice(0,None,2),slice(1,None,2))]
        raw = curves[0][UNIT]; j = int(curves[0].argmin())
        if not all(c[UNIT]-c[j]>=eps for c,eps in zip(curves,(2e-4,1e-4,1e-4))):
            j = UNIT
        for policy,score in [('sequential',raw),('joint',curves[0][j])]:
            if policy not in best or score < best[policy]-1e-5:
                winners[policy] = (mode,j); best[policy] = score
    return winners


@torch.no_grad()
def grid(m, windows, taus):
    rows=[]; width=len(windows[0][0]); m.eval()
    for start in range(0,len(windows),12):
        batch=windows[start:start+12]; ids=torch.from_numpy(np.concatenate([w[0] for w in batch])).long()
        cu=torch.arange(0,len(ids)+1,width,dtype=torch.int32); h=m.hidden(ids,cu,width).float()
        for i,(_,_,pos) in enumerate(batch):
            j=torch.from_numpy(pos+i*width).long(); y=ids[j]
            logits=torch.nn.functional.linear(h[j-1],m.lm_head.weight.float()); target=logits.gather(1,y[:,None]).squeeze(1)
            rows.append([(torch.logsumexp(logits/t,1)-target/t).double().sum().item() for t in taus])
    return np.array(rows)


class Study:
    def __init__(self, panels, sizes):
        self.panels,self.sizes=panels,sizes

    def snapshot(self,s,opt):
        if s>=86 and s%8==0: opt.swa_update()
        if s>=78 and s%4==0: opt.pema_update(s/100.,gamma=3.5)

    def evaluate(self,seed,train_s,m,opt,lens):
        assert (opt.swa_count,opt.pema_count)==(2,6)
        opt.sync_fp32_to_model(); backup=None
        def load(mode):
            nonlocal backup
            if mode=='live': opt.restore_live_model(backup)
            else:
                avg,a=mode.split('_'); backup=opt.sync_avg_to_model(avg,float(a),backup)
        tables={}
        for mode in ('live','swa_0.75','swa_1.0','pema_0.75','pema_1.0'):
            load(mode); tables[mode]=grid(m,self.panels[0],TAUS)
        picks=choices(tables,self.sizes[0]); scores={}; cache={}
        for policy,(mode,j) in picks.items():
            if (mode,j) not in cache:
                load(mode); nll=grid(m,self.panels[1],[TAUS[j]]).sum()
                cache[mode,j]=float(nll/(math.log(2)*sum(self.sizes[1])))
            scores[policy]=cache[mode,j]
        load('live')
        return dict(seed=seed,train_s=train_s,picks={p:[m,TAUS[j]] for p,(m,j) in picks.items()},assessment=scores,
                    delta=scores['joint']-scores['sequential'],selection_curves={m:(t.sum(0)/(math.log(2)*sum(self.sizes[0]))).tolist() for m,t in tables.items()})


def run_one(sd,spec,lens,train,panels,sizes):
    return R.run_arm_seed('joint_calibration',BASE,sd,spec,lens,train,None,100,Study(panels,sizes))


def main():
    out=R.HERE/('joint-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));out.mkdir()
    R.save(out/'protocol.json',dict(seeds=[28,29,30,31],steps=100,temperatures=TAUS,decision='Joint must strictly beat sequential on independent panel B on all four seeds; ties fail.',
        caveat='Train-only short-call window/byte sums and parity gate. Not full validation documents, H100 time, or official dev.'))
    spec,lens,train,panels,_,audit=G.prepare(skip_panels=3,include_span_bytes=True); sizes=audit.pop('span_bytes');assert list(map(sum,sizes))==audit['argument_bytes']
    print(out,audit,flush=True);R.save(out/'panel.json',audit)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(run_one,sd,spec,lens,train,panels,sizes) for sd in range(28,32)];rows=[]
        for job in jobs:
            row=job.result(); rows.append(row); R.save(out/f"seed-{row['seed']}.json",row);print(row['seed'],row['picks'],row['delta'],flush=True)
    R.save(out/'final.json',{k:[r[k] for r in rows] for k in ('seed','picks','assessment','delta')})


if __name__=='__main__': main()
