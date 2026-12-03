"""Train-only readout comparison: matched fit targets + swap residuals between frozen seeds."""
import hashlib,json,os,runpy,sys,time
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
start=time.monotonic();root=Path(__file__).resolve().parent;oldroot=Path('/workspace/residual-calibration46');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(oldroot/'experiment.py')=='d1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c' and sha(oldroot/'results.json')=='d60a38189c388091e82daf20f734db7d04d75e1476660b305c506413748d6538'
parent=runpy.run_path(str(oldroot/'experiment.py'));old=json.loads((oldroot/'results.json').read_bytes());torch,np,d,c, panel= [parent[k] for k in ('torch','np','d','c','panel')];V=parent['V'];names=parent['MODELS'];assert len(names)==2
@torch.inference_mode()
def run():
    fit,ev=d['reconstruct']();check=[ev[i] for i in old['check_indices']];assert not ({z[0] for z in fit}&{z[0] for z in check}) and not ({z[1] for z in fit}&{z[1] for z in check})
    vocab=c['vocabulary'](fit);fd,fi,(allc,argc,_)=panel(fit,vocab,'fit');cd,ci,_=panel(check,vocab,'check');assert fi==old['fit'] and ci==old['check']; del fit,ev,check
    x,y,a=fd; valid=y!=-100; O=torch.bincount(y[a],minlength=V).double(); A=torch.bincount(y[valid],minlength=V).double();assert O.sum()==9785 and A.sum()==22673 and (O<=A).all()
    logp=lambda n:((n+1)/(n.sum()+V)).log();matched=(.5*(logp(O)-logp(A))).float();full=(.5*(logp(torch.tensor(argc).double())-logp(torch.tensor(allc).double()))).float()
    models={n:d['load'](n,V) for n in names};res={n:parent['fit_residual'](m,fd)[0] for n,m in models.items()}; del fd
    r=dict(source_sha=sha(Path(__file__)),parent_sha=sha(oldroot/'experiment.py'),reference_sha=sha(oldroot/'results.json'),fit=fi,check=ci,models={})
    methods=('raw','full_prior','matched_prior','own','swapped');args=cd[2];valid=cd[1]!=-100
    for i,n in enumerate(names):
        model=models[n];other=names[1-i];bias=(0.,full,matched,res[n],res[other]);bits={k:[0.,0.] for k in methods};
        for xx,yy,aa in zip(*(v.split(8) for v in cd)):
            raw=model(xx);vv=yy!=-100
            for key,b in zip(methods,bias):
                ce=parent['F'].cross_entropy((raw+b).transpose(1,2),yy,reduction='none').double()/parent['math'].log(2);bits[key][0]+=float(ce[aa].sum());bits[key][1]+=float(ce[vv&~aa].sum())
        ref=old['models'][n]['scores']['total'];
        for k,h in [('raw','raw'),('full_prior','prior'),('own','residual')]:
            assert abs(bits[k][0]-ref[h]['arg_bits'])<1e-7 and abs(bits[k][1]-ref[h]['nonarg_bits'])<1e-7
        r['models'][n]=dict(checkpoint_sha=d['CHECKPOINTS'][n],other_checkpoint_sha=d['CHECKPOINTS'][other],bits=bits);print(n,bits,flush=True)
    r['seconds']=time.monotonic()-start
    with (root/'results.json').open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
run()
