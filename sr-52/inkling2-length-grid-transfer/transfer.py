"""Compare trainer grid fit with the continuous research oracle at fixed weights."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inkling2-output-length-bias'))
from probe_length import S, targets, bpb, torch, fit

spec=importlib.util.spec_from_file_location('production_length_trainer',ROOT/'inkling2-length-train-fit'/'recipe'/'train.py')
prod=importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)


def run(seed):
    independent=seed in (83,149)
    data=S.build_windows(independent_panel=independent,replication_panel=not independent)
    record='inkling2-output-length-confirm' if independent else 'inkling2-output-length-bias'
    ref=json.loads((ROOT/record/'attempt.json').read_text())['train_panel'][str(seed)]['length']['bpb']
    def report(net,data):
        net.eval(); pb=data['pb_lens']; x,y,_=targets(net,data['cal'],pb)
        def packet(lengths,scale):
            obj=prod.LengthCal(lengths,'cpu',scale)
            # Distinct contributing repos lower-bound the number of contributing docs.
            obj.docs+=sum(any(((cats[16:]==6)|(cats[16:]==7)).any() for _,cats in repo) for repo in data['cal_repos'])
            for z,t in zip(x.split(prod.HEAD_TILE),y.split(prod.HEAD_TILE)): obj.add(z.float(),None,t)
            result=obj.finish(False); assert result is not None
            return result,obj.feature
        grid,f=packet(pb,None); slope,_=packet(pb,grid)
        perm=torch.randperm(len(pb),generator=torch.Generator().manual_seed(5253)).numpy()
        shuffle,g=packet(pb[perm],grid)
        continuous=fit(0.,x,y,.5,2.); oracle=fit(x*continuous,f,y,-1.,1.)
        z,t,n=targets(net,data['test'],pb)
        scores={}
        for name,scale,s,feature in [('continuous',continuous,oracle,f),('grid',grid,0.,f),('length',grid,slope,f),('shuffled',grid,shuffle,g)]:
            scores[name]=bpb((z*scale+s*feature,t,n),1.)
            print(f'seed={seed} arm={name} scale={scale:.8f} slope={s:.8f} rows={len(t)} bytes={n} bpb={scores[name]:.8f}',flush=True)
        assert abs(scores['continuous']-ref)<1e-7
        print(f"seed={seed} delta={scores['length']-scores['continuous']:.8f} wins={sum(scores['length']<scores[k] for k in ('grid','shuffled'))}/2",flush=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--seed',type=int,required=True,choices=(57,163,83,149))
    run(ap.parse_args().seed)
