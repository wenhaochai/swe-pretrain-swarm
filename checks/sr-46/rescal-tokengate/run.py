"""Frozen correction weighted by an estimate from the predictor token alone."""
import hashlib,json,math,runpy,sys
from pathlib import Path
root=Path(__file__).resolve().parent; base=Path('/workspace/residual-calibration46'); prev=Path('/workspace/rescal-temp46/results.json')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sha(base/'experiment.py')=='d1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c' and sha(prev)=='2144ab9d0d222ab7ad59cb8586cf4ad56e9486a8d4a103b6860ac4ed8830a438'
r=runpy.run_path(str(base/'experiment.py')); t,F,d,c,V=[r[k] for k in ('torch','F','d','c','V')]; old=json.loads(prev.read_bytes())

@t.inference_mode()
def main():
    fit,ev=d['reconstruct'](); vocab=c['vocabulary'](fit); keys=list(old['repos']); rows=[ev[int(k.split('_')[1])] for k in keys]; assert not {v[0] for v in fit}&{v[0] for v in rows}
    fd,fi,_=r['panel'](fit,vocab,'fit'); cd,ci,_=r['panel'](rows,vocab,'check'); assert fi==old['fit'] and ci==old['check']; x,y,a=fd; valid=y!=-100
    # The index is the input token at the predictor, never its label.
    occ=t.bincount(x[valid],minlength=V).double(); pos=t.bincount(x[a],minlength=V).double(); mean=a.sum().item()/valid.sum().item()
    gate=((pos+16*mean)/(occ+16)).float(); assert (gate>=0).all() and (gate<=1).all(); const=float(gate[x[valid]].double().mean()); assert t.all(gate[occ==0]==t.tensor(mean,dtype=t.float))
    data=dict(fit_mean=mean,constant=const,fit_sha=fi['selection_sha256'],check_sha=ci['selection_sha256'],reference_sha=sha(prev),source_sha=sha(root/'run.py'),repos=old['repos'],models={}); xx,yy,aa=cd; vv=yy!=-100
    data['mean_gate_check']={k:gate[xx[m]].double().mean().item() for k,m in [('arg',aa),('other',vv&~aa),('all',vv)]}; cuts=[v['windows'] for v in old['repos'].values()]; assert sum(cuts)==len(xx)
    for name in r['MODELS']:
        model=d['load'](name,V); b,_=r['fit_residual'](model,fd); scores={};
        for xs,ys,am,k in zip(xx.split(cuts),yy.split(cuts),aa.split(cuts),keys):
            sums={mode:[0.,0.] for mode in ('raw','full','constant','token')}
            for z,yv,av in zip(xs.split(8),ys.split(8),am.split(8)):
                logits=model(z); other=(yv!=-100)&~av
                for mode,scale in [('raw',0.),('full',1.),('constant',const),('token',gate[z].unsqueeze(-1))]:
                    loss=F.cross_entropy((logits+scale*b).transpose(1,2),yv,reduction='none').double()/math.log(2); sums[mode][0]+=loss[av].sum().item(); sums[mode][1]+=loss[other].sum().item()
            for mode,ref in [('raw','raw'),('full','residual')]:
                rr=old['models'][name]['scores'][k][ref]; assert max(abs(q-rr[tg]) for q,tg in zip(sums[mode],('arg_bits','nonarg_bits')))<1e-7
            scores[k]=sums
        data['models'][name]=scores
    with Path(sys.argv[1]).open('x') as f: json.dump(data,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__':main()
