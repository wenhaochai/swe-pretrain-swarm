"""Direct dense-vs-selected equivalence on CPU synthetic self-contained tensors."""
from pathlib import Path
import runpy,torch,hashlib,json,sys
from torch.nn import functional as F
p=Path(__file__).with_name('readout.py'); g=runpy.run_path(str(p)); count,bias=g['argument_marginals'],g['residual'];torch.manual_seed(46031);torch.set_num_threads(1); dim,v,n=32,2048,319
h,w=torch.randn(n,dim),torch.randn(v,dim);y=torch.randint(v,(n,)); rows=torch.rand(n)<.16;tot=rows.sum().item(); expected=F.linear(h,w).double().softmax(-1)[rows].sum(0);observed=torch.bincount(y[rows],minlength=v);b=bias(observed,expected);err=0.;eb=0.
for chunk in (1,7,64,512):
    o,e=count(h,w,y,rows,chunk=chunk); assert torch.equal(o,observed);err=max(err,(e-expected).abs().max().item());eb=max(eb,(bias(o,e)-b).abs().max().item());assert torch.allclose(e,expected,atol=1e-5,rtol=1e-5)
# Additive shards; unused targets must not enter the estimate, empty mask => no correction.
mid=117;oa,ea=count(h[:mid],w,y[:mid],rows[:mid]);ob,ee=count(h[mid:],w,y[mid:],rows[mid:]);assert torch.equal(oa+ob,observed) and torch.allclose(ea+ee,expected,atol=1e-5,rtol=1e-5);o,e=count(h,w,y,torch.zeros_like(rows));assert bias(o,e).count_nonzero()==0
z=y.clone();z[~rows]=-100;o2,e2=count(h,w,z,rows);assert torch.equal(o2,observed) and torch.allclose(e2,expected,atol=1e-5,rtol=1e-5);assert eb<1e-5
print(json.dumps(dict(source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=n,selected=tot,vocab=v,chunk_sizes=[1,7,64,512],max_abs_expected_error=err,max_abs_bias_error=eb,zero_mask='zero bias',shards='additive',device='cpu',torch=torch.__version__),indent=2))
