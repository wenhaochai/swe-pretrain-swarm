"""CPU-only one-pass retained forward saves. Run with run.sh; stdout is JSON."""
import contextlib, functools, hashlib, json, os, sys, weakref
from pathlib import Path
from collections import Counter
from contextvars import ContextVar
import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.multiprocessing.reductions import StorageWeakRef

root = Path(sys.argv[1]).resolve()
blobs = {'model.py':'103e79be7b2a3e91385ac2f5bf232477b77dc858','inkling_attn_fused.py':'f1bda28d56da7404cf177cd487227f6a55f4412b','inkling_attnres.py':'780a5e6eeb6fc5d1f0f1db25cd2279505bf2e38b','inkling_sconv.py':'760d9cbf7aad2e732b7b469731e4913390857a78'}
for f, expected in blobs.items():
    data = (root/f).read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest() == expected
sys.path.insert(0,str(root))
import model as m
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ.get('TRITON_INTERPRET','0')=='0'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# Track parameter-only temporaries (e.g. BF16 weight casts) separately from actual
# parameter storage and token-dependent activations. Weak storage handles, not data_ptrs:
# they disambiguate aliases/empty allocations and prevent storage-ID recycling.
def key(t): return StorageWeakRef(t.untyped_storage())
def tensors(x): return [v for v in tree_leaves(x) if isinstance(v,torch.Tensor)]
class WeightOps(TorchDispatchMode):
    def __init__(self,params): self.params=params; self.derived=set()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}; inputs=tensors((args,kwargs)); out=func(*args,**kwargs)
        if inputs and all((s:=key(v)) in self.params or s in self.derived for v in inputs):
            self.derived.update(key(v) for v in tensors(out))
        return out
class Pack:
    def __init__(self,t): self.tensor=t.detach()

stage=ContextVar('stage',default=(-1,'other'))
@contextlib.contextmanager
def label(i,name):
    tok=stage.set((i,name))
    try: yield
    finally: stage.reset(tok)

def run(N,D,policy):
    torch.manual_seed(69)
    cfg=dict(m.CONFIG, hidden=D, heads=D//64, kv_heads=D//256, inter=D*3, vocab=256, seq_len=N, loop_num_passes=1,checkpoint_loop=False)
    net=m.Inkling2Mini(cfg); net.init_weights(69)
    params={key(p) for p in net.parameters()}; ops=WeightOps(params)
    meta=set(); rows=[]; nested=[]
    def record(t): return (key(t), t.untyped_storage().nbytes(),t.numel()*t.element_size(),*stage.get())
    def pack(t):
        obj=Pack(t); rows.append((weakref.ref(obj),record(t))); return obj
    def ck(fn,*args):
        # Non-reentrant checkpoint's _NoopSaveInputs holds non-Tensor args (notably
        # the normed_blocks list) directly, outside saved_tensors_hooks.
        for a in args:
            if isinstance(a,list): nested.extend(record(t) for t in tensors(a))
        return m.grad_ckpt(fn,*args,use_reentrant=False)
    def wrap(fn,name):
        @functools.wraps(fn)
        def call(*args):
            i=stage.get()[0] if name=='mlp' else args[0].layer_idx
            with label(i,name):
                if 3<=i<9 and (policy==name or (policy=='split' and name in ('pre','post'))):
                    return ck(fn,*args)
                return fn(*args)
        return call
    orig_meta=m.build_doc_meta
    def capture_meta(cu,*args):
        out=orig_meta(cu,*args); meta.update(key(t) for t in (*out,cu)); return out
    from unittest.mock import patch
    ids=torch.randint(0,256,(N,)); cu=torch.tensor([0,N//2,N],dtype=torch.int32)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(m,'build_doc_meta',capture_meta))
        for attr,name in [('_block_pre','pre'),('_block_attn','attn'),('_block_post','post'),('_MLP_POST','mlp')]:
            stack.enter_context(patch.object(m,attr,wrap(getattr(m,attr),name)))
        with ops,saved_tensors_hooks(pack,lambda obj: obj.tensor):
            out=net.hidden(ids,cu,N//2)
        live=[r for ref,r in rows if ref() is not None]
        def kind(k): return 'param' if k in params else 'weight_tmp' if k in ops.derived else 'meta_input' if k in meta or k==key(ids) else 'activation'
        def stats(rr):
            unique={k:n for k,n,*_ in rr}; cats=Counter()
            for k,n in unique.items(): cats[kind(k)]+=n
            return dict(saves=len(rr),logical_B=sum(r[2] for r in rr),storages=len(unique),unique_B=sum(unique.values()),**{c+'_B':cats[c] for c in ('param','weight_tmp','meta_input','activation')})
        def core(rr):return [r for r in rr if 3<=r[3]<9]
        cc=core(live); active=cc+nested
        attn={r[0] for r in cc if r[4]=='attn'}
        elsekeys={r[0] for r in active if r[4]!='attn'}
        result=dict(N=N,D=D,policy=policy,core_hook=stats(cc),trunk_hook=stats(live),core_with_list=stats(active),trunk_with_list=stats(live+nested),core_attention_exclusive_B=sum({k:n for k,n,*_ in cc if k in attn-elsekeys and kind(k)=='activation'}.values()),per_core=[stats([r for r in active if r[3]==i]) for i in range(3,9)])
        out.backward(torch.randn_like(out))
    h=hashlib.sha256(); h.update(out.detach().numpy().tobytes())
    for name,p in net.named_parameters():
        h.update(name.encode()); g=p.grad
        if g is not None:
            assert g.isfinite().all(); h.update(g.contiguous().numpy().tobytes())
    return dict(**result,output_grad_sha256=h.hexdigest())

results=[]
for N,D in [(32,256),(64,256),(64,512)]:
    group=[run(N,D,p) for p in ('none','pre','post','mlp','split')]
    assert len({r['output_grad_sha256'] for r in group})==1
    results.extend(group)
print(json.dumps(dict(revision='89eb75f571d13adce60dc1d2f3f04199119ba965',torch=torch.__version__,python=sys.version.split()[0],seed=69,results=results),indent=2))
