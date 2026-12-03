"""Train-only calibration equivalence check. Run on one CPU with python -IB."""
import collections
import hashlib
import json
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
base = Path('/workspace/residual-calibration46')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sha(base/'experiment.py') == 'd1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c'
assert sha(base/'results.json') == 'd60a38189c388091e82daf20f734db7d04d75e1476660b305c506413748d6538'
r = runpy.run_path(str(base/'experiment.py'))
d, c, torch, V = [r[k] for k in ('d','c','torch','V')]
ref = json.loads((base/'results.json').read_bytes())

@torch.inference_mode()
def main(out):
    fit,_ = d['reconstruct'](); (x,y,a),info,_ = r['panel'](fit,c['vocabulary'](fit),'fit'); assert info == ref['fit']
    n,t = x.shape; obs = torch.bincount(y[a], minlength=V); assert int(obs.sum()) == 9785
    ends = torch.where(a, torch.arange(1,t+1), 0).amax(1); hist = collections.Counter(ends.tolist())
    res = dict(windows=n, width=t, last_predictor_plus_one=dict(sorted(hist.items())), selected=int(obs.sum()), fit_selection=info['selection_sha256'], models={})
    for name in r['MODELS']:
        m = d['load'](name,V); head=m.body[-1]; assert sha(d['RUN']/(name+'.pt')) == d['CHECKPOINTS'][name]
        dense = torch.cat([m(xx) for xx in x.split(8)])
        exp0 = dense[a].double().softmax(-1).sum(0); exp1 = torch.zeros_like(exp0); obs1=torch.zeros_like(obs); err=0.
        for k in sorted(hist):
            if not k: continue
            for ix in (ends==k).nonzero().flatten().split(8):
                xx=x[ix,:k]; aa=a[ix,:k]; h=m.body[:-1](m.emb(xx)+m.pos[:k]); z=head(h[aa]); z0=dense[ix,:k][aa]
                err=max(err,(z-z0).abs().max().item()); exp1+=z.double().softmax(-1).sum(0); obs1+=torch.bincount(y[ix,:k][aa],minlength=V)
        bias=lambda e:(.5*((obs.double()+1)/(e+1)).log()).float(); be=(bias(exp1)-bias(exp0)).abs().max().item(); ee=(exp1-exp0).abs().max().item()
        assert torch.equal(obs,obs1) and err<1e-4 and be<1e-5 and abs(exp1.sum().item()-obs.sum().item())<1e-8
        res['models'][name]=dict(checkpoint=sha(d['RUN']/(name+'.pt')),max_logit_error=err,max_count_error=ee,max_bias_error=be)
    with out.open('x') as f: json.dump(res,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': main(Path(sys.argv[1]))
