"""Exercise actual fit/score routines on known likelihoods; compare with explicit categorical distributions."""
import ast,math
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parent;src=root/'run.py';tree=ast.parse(src.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('fit','score_rows')];assert len(tree.body)==2;exec(compile(tree,str(src),'exec'));grid=[.05,.2,.31,.5,.65,.8,.9,.95];rng=np.random.default_rng(46213);rows=[];neural=[];choices=[];labels=[]
for j in range(5):
    probs=rng.dirichlet([1.,1.,2.,2.],size=120); order=np.tile((0,2,4,8),30);c=rng.integers(4,size=120);y=rng.integers(4,size=120);hit=rng.random(120)<np.choose(order//4,[.1,.45,.85]);y[hit]=c[hit];a=(rng.random(120)<.7); active=order!=0; ww=np.array([rng.uniform(0,.8,len(y)),rng.uniform(0,.8,len(y))]);ww[:,~active]=0;rows.append(tuple(map(torch.as_tensor,(-np.log(probs[np.arange(len(y)),y]),a,~a,active,c==y,order,ww))));neural.append(probs);choices.append(c);labels.append(y)
cf=fit(rows);result,_=score_rows(rows,cf)
for j,((_,am,om,act,_,k,ww),p,c,y) in enumerate(zip(rows,neural,choices,labels)):
    for name in result:
        if name=='raw':w=0.
        elif name.startswith('w'):w=float(name[1:])
        elif name=='fit':w=cf[0]
        elif name=='orderfit':w=np.array([cf[int(t)] if t else 0. for t in k])
        else:w=ww[int(name=='per_order')].numpy()
        w=np.where(act,w,0.);dense=(1-w[:,None])*p;dense[np.arange(len(y)),c]+=w;np.testing.assert_allclose(dense.sum(axis=1),1.);loss=-np.log2(dense[np.arange(len(y)),y]);
        for key,mask in [('arg_bits',am),('other_bits',om)]:np.testing.assert_allclose(result[name][key][j],loss[mask.numpy()].sum(),rtol=2e-14)
# Constant base p=.25, 60% of active predictions hit. Interior optimum (r-p)/(1-p).
k=np.tile([2,4,8],10);hit=np.tile([True]*3+[False]*2,6);row=(torch.full((30,),math.log(4),dtype=torch.float64),torch.ones(30,dtype=torch.bool),torch.zeros(30,dtype=torch.bool),torch.ones(30,dtype=torch.bool),torch.tensor(hit),torch.tensor(k),None);fit_known=fit([row]);assert all(abs(v-(.60-.25)/.75)<1e-12 for v in fit_known.values());print('Dense scorer and analytic interior optimum passed for pooled and order-specific fits.')
