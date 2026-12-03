"""Isolate class-frequency correction vs argument-specific residuals on identical windows."""
import hashlib,json,runpy,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent;src=Path('/workspace/residual-calibration46/experiment.py');refp=Path('/workspace/rescal-match46/results.json');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert sha(src)=='d1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c' and sha(refp)=='1f77c2aec9ee06dc318591cab1cde7990504166afc7702c1839ea9589fe507bb';p=runpy.run_path(str(src));torch,d,c,V=p['torch'],p['d'],p['c'],p['V'];ref=json.loads(refp.read_bytes());start=time.monotonic()
@torch.inference_mode()
def main():
    fit,ev=d['reconstruct']();check=[ev[i] for i in p['old']['split_row_index']['test']]; assert not {z[0] for z in fit}&{z[0] for z in check} and not {z[1] for z in fit}&{z[1] for z in check};voc=c['vocabulary'](fit);fd,fi,_=p['panel'](fit,voc,'fit');cd,ci,_=p['panel'](check,voc,'check');assert fi==ref['fit'] and ci==ref['check'];del fit,ev,check
    report=dict(source_sha=sha(Path(__file__)),parent_sha=sha(src),reference_sha=sha(refp),fit=fi,check=ci,models={});x,y,mask=fd;valid=y!=-100; A=torch.bincount(y[valid],minlength=V).double();O=torch.bincount(y[mask],minlength=V).double();assert int(A.sum())==22673 and int(O.sum())==9785
    for n in p['MODELS']:
        m=d['load'](n,V); Ea=torch.zeros_like(A);Eo=torch.zeros_like(A)
        for xx,yy,aa in zip(*(v.split(8) for v in fd)):
            probs=m(xx).double().softmax(-1);Ea+=probs[yy!=-100].sum(0);Eo+=probs[aa].sum(0)
        assert abs(float(Ea.sum()-A.sum()))<1e-8 and abs(float(Eo.sum()-O.sum()))<1e-8;back=(.5*((A+1)/(Ea+1)).log()).float();arg=(.5*((O+1)/(Eo+1)).log()).float()
        cell={k:[0.,0.] for k in ('raw','all','argument','argument_minus_all')};
        for xx,yy,aa in zip(*(v.split(8) for v in cd)):
            z=m(xx);keep=yy!=-100
            for k,b in zip(cell,(0.,back,arg,arg-back)):
                bits=p['F'].cross_entropy((z+b).transpose(1,2),yy,reduction='none').double()/p['math'].log(2);cell[k][0]+=float(bits[aa].sum());cell[k][1]+=float(bits[keep&~aa].sum())
        for k,j in [('raw','raw'),('argument','own')]:assert max(abs(a-b) for a,b in zip(cell[k],ref['models'][n]['bits'][j]))<1e-7
        report['models'][n]=cell;print(n,cell,flush=True)
    report['seconds']=time.monotonic()-start
    with (root/'results.json').open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
main()
