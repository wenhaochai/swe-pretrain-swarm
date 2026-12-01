"""Shallow bonus plus capped additional mass on deep-only IDs; diagnostic, no dev."""
import argparse
import json
import math
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from replicate import with_trunk
from pair import collect,fit_bonus,score_bonus

CAPS=(0.,.005,.01,.02,.05,.10,.20,1.)


def delta(oldmass,old_target,newmass,new_target,q):
    # The LM contributes one unit of total mass before either bonus is added.
    ratio=newmass/(1.+oldmass); weight=ratio/(1.+ratio) if q==1 else (ratio/(1.+ratio)).clamp(max=q)
    boost=(weight/(1.-weight))*new_target/newmass.clamp_min(1e-300)/old_target
    return -torch.log1p(-weight)-torch.log1p(boost)


def oracle():
    gen=torch.Generator().manual_seed(991); p=torch.randn(90,14,generator=gen,dtype=torch.float64).softmax(1); target=torch.arange(90)%14
    shallow=torch.zeros_like(p);shallow[:,1:5]=torch.rand(90,4,generator=gen,dtype=p.dtype); deep=torch.zeros_like(p);deep[:,5:9]=torch.rand(90,4,generator=gen,dtype=p.dtype);deep[::4]=0
    prior=p+shallow;prior=prior/prior.sum(1,keepdim=True);rr=torch.arange(len(p)); err=0.
    for q in CAPS:
        n=deep.sum(1); scale=torch.ones_like(n) if q==1 else (q*(1+shallow.sum(1))/((1-q)*n.clamp_min(1e-300))).clamp(max=1.)
        out=p+shallow+deep*scale[:,None];out/=out.sum(1,keepdim=True);actual=prior[rr,target].log()-out[rr,target].log();calc=delta(shallow.sum(1),prior[rr,target],n,deep[rr,target],q);err=max(err,float((actual-calc).abs().max()))
    assert err<1e-12;return err


@torch.no_grad()
def terms(net,data):
    result=[]
    for fo,fn,ll,ho,hn,extra in zip(*(v.split(512) for v in data)):
        old=net(fo).double().exp()*(fo[:,:,0]!=0);new=net(fn).double().exp()*extra
        total=old.sum(1);p=(ll[:,0].double().exp()+(old*ho).sum(1))/(1.+total)
        result.append((total,p,new.sum(1),(new*hn).sum(1)))
    return tuple(torch.cat(x) for x in zip(*result))


def compare(m,data,fit,conf):
    ref=json.loads((HERE/'replicate.json').read_text())['caps']['1024']; fr,tr=collect(m,data,fit,1024,include_novel=True);cr,te=collect(m,data,conf,1024,include_novel=True);assert fr==ref['fit'] and cr==ref['confirmation']
    den=sum(r['bytes'] for r in cr)*math.log(2);fden=sum(r['bytes'] for r in fr)*math.log(2);sizes=[r['positions'] for r in cr];results=[]
    a,b=te[3].any(1),te[4].any(1); groups={'gained':~a&b,'lost':a&~b,'both_hit':a&b,'both_miss':~a&~b}
    for diag in ref['results']:
        start=diag['start'];net=fit_bonus(tr,start,0); fit_terms=terms(net,tr); fit_delta=[float(delta(*fit_terms,q).sum())/fden for q in CAPS]; idx=min(range(len(CAPS)),key=fit_delta.__getitem__);q=CAPS[idx]
        sh=score_bonus(net,te,0).double(); fixeddeep=score_bonus(net,te,1).double(); assert [float(t.sum()) for t in sh.split(sizes)]==diag['extra_nats_old']
        change=delta(*terms(net,te),q); newdoc=torch.tensor([float(t.sum()) for t in (sh+change).split(sizes)],dtype=torch.float64);deepdoc=torch.tensor(diag['extra_nats_new'],dtype=torch.float64);diff=newdoc-deepdoc
        r=dict(start=start,selected_cap=q,fit_deltas_vs_shallow=fit_delta,confirmation_bpb=diag['old_bpb']+float(change.sum())/den,vs_shallow=float(change.sum())/den,vs_frozen_deep=float((sh+change-fixeddeep).sum())/den,vs_refit_deep=float(diff.sum())/den,better_than_refit_docs=int((diff<0).sum()),vs_shallow_strata={k:float(change[v].sum())/den for k,v in groups.items()});results.append(r);print(start,q,r['vs_refit_deep'],flush=True)
    return dict(results=results,positions_with_new_ids=int(te[5].any(1).sum()),max_union=int(((te[0][:,:,0]!=0).sum(1)+te[5].sum(1)).max()),oracle_error=oracle())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();oracle();res,meta=with_trunk(compare)
    with a.report.open('x') as f:json.dump(dict(**meta,**res),f,indent=2,allow_nan=False);f.write('\n')
