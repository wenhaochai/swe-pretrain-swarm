"""Cross bonus fitting depth with inference depth, holding the cap and checkpoint fixed."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from replicate import with_trunk
from pair import collect, fit_bonus, score_bonus


def compare(m,data,fit,conf):
    ref=json.loads((HERE/'replicate.json').read_text())['caps']['1024']
    fr,tr=collect(m,data,fit,1024); cr,te=collect(m,data,conf,1024)
    assert fr==ref['fit'] and cr==ref['confirmation']
    denom=sum(r['bytes'] for r in cr)*math.log(2);sizes=[r['positions'] for r in cr]
    a,b=te[3].any(1),te[4].any(1);groups={'gained':~a&b,'lost':a&~b,'both_hit':a&b,'both_miss_with_candidates':~a&~b};results=[]
    for diag in ref['results']:
        start=diag['start'];nets=[fit_bonus(tr,start,j) for j in (0,1)]
        vals=[[score_bonus(net,te,j).double() for j in (0,1)] for net in nets]
        perdoc=lambda x:[float(t.sum()) for t in x.split(sizes)]
        assert perdoc(vals[0][0])==diag['extra_nats_old'] and perdoc(vals[1][1])==diag['extra_nats_new']
        def contrast(x,y):
            diff=x-y; pieces={k:float(diff[v].sum())/denom for k,v in groups.items()}; pooled=float(diff.sum())/denom;assert abs(pooled-sum(pieces.values()))<1e-10
            return dict(delta_bpb=pooled,by_group=pieces,better_sessions=sum(z<0 for z in perdoc(diff)))
        res=dict(start=start,bpb_fit_rows_score_cols=[[ref['base_bpb']+float(v.sum())/denom for v in row] for row in vals],inference_only=contrast(vals[0][1],vals[0][0]),refit_at_ten=contrast(vals[1][1],vals[0][1]),refit_only_at_five=contrast(vals[1][0],vals[0][0]),joint=contrast(vals[1][1],vals[0][0]));results.append(res);print(start,res['inference_only']['delta_bpb'],res['refit_at_ten']['delta_bpb'],flush=True)
    return dict(results=results,candidate_rows={k:int(v.sum()) for k,v in groups.items()},no_candidate_rows=sum(r['targets']-r['positions'] for r in cr),bytes=sum(r['bytes'] for r in cr),diagonals_exact=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);args=p.parse_args();scores,meta=with_trunk(compare)
    with args.report.open('x') as f:json.dump(dict(**meta,**scores),f,indent=2,allow_nan=False);f.write('\n')
