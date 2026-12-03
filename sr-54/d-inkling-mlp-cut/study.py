"""Run with python -I /workspace/aot54/study.py /workspace/stageck/model.py"""
import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(ROOT / '.cache')
os.environ['TMPDIR'] = str(ROOT / '.tmp')
(ROOT / '.tmp').mkdir(exist_ok=True)
import torch
import torch.nn.functional as F
from torch._functorch import config
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

torch.set_num_threads(1)
model = Path(sys.argv[1]).resolve()
source = model.read_bytes()
# Compile only these four unchanged definitions: do not import CUDA kernels or train.py.
names = {'_mlp_and_sconv', 'static_sconv', 'rms_norm_f32', 'softcap'}
tree = ast.parse(source)
tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
assert {n.name for n in tree.body} == names
env = dict(torch=torch, F=F, math=math)
exec(compile(tree, str(model), 'exec'), env)
def fn(*args):
    return env['_mlp_and_sconv'](*args, 4.0, 25.0, 1e-6)

labels = ['mlp_in_f32','ln_w','wg','wu','wd','pm_sconv_w','same1','same2','same3']
budgets = [1.0, 0.9, 0.75, 0.5]
decomps = select_decomp_table()

def inputs(n,d,i,fake):
    shapes = [(n,d),(d,),(i,d),(i,d),(d,i),(4,1,d)] + [(n-k,1) for k in (1,2,3)]
    if fake:
        assert torch._guards.detect_fake_mode() is not None
        return [torch.empty(shape,device='cpu',dtype=torch.float32,requires_grad=j<6) for j,shape in enumerate(shapes)]
    assert n*d*i < 1000000
    vals = [torch.randn(s) for s in shapes[:6]]
    vals[1] = 1 + vals[1] / 8
    for j in (2,3,4): vals[j] /= math.sqrt(shapes[j][-1])
    seg = torch.arange(n) // 7
    return [x.requires_grad_() for x in vals] + [(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)]

def compile_at(budget, record, tag=None):
    def partition(joint, args, *, num_fwd_outputs, **kwargs):
        fw,bw = min_cut_rematerialization_partition(joint, args, compiler='inductor',num_fwd_outputs=num_fwd_outputs,**kwargs)
        assert num_fwd_outputs == 1
        def gemms(g):
            return [n for n in g.graph.nodes if n.target in (torch.ops.aten.mm.default,torch.ops.aten.addmm.default,torch.ops.aten.bmm.default)]
        fmm,bmm = gemms(fw),gemms(bw)
        assert len(fmm)==3
        roles = {n.name:k for n,k in zip(fmm,['gate','up','down'])}
        # FX extraction preserves original joint-node names. Verify identities and operands.
        orig = {n.name:n for n in joint.graph.nodes}
        def annotate(n):
            assert orig[n.name].target == n.target and [a.name for a in n.all_input_nodes]==[a.name for a in orig[n.name].all_input_nodes]
            return dict(node=n.name, role=roles.get(n.name,'derivative'),operands=[a.name for a in n.all_input_nodes],shapes=[list(a.meta['val'].shape) for a in n.all_input_nodes])
        record['fw_gemms'] = [annotate(n) for n in fmm]
        record['bw_gemms'] = [annotate(n) for n in bmm]
        assert sum(n.name not in roles for n in bmm)==6
        if tag:
            for k,g in [('forward',fw),('backward',bw)]: (ROOT/f'{tag}_{k}.txt').write_text(g.code)
        outs = list(next(n for n in fw.graph.nodes if n.op=='output').args[0]); saved=outs[num_fwd_outputs:]
        placeholders=[n for n in fw.graph.nodes if n.op=='placeholder']; assert len(placeholders)==len(labels)
        def key(n):
            v=n.meta['val']; assert isinstance(v,FakeTensor) and v.device.type=='cpu'; return v.untyped_storage()._cdata
        inputs_by_storage={key(n):label for n,label in zip(placeholders,labels)}
        group={}; producer={}
        for n in fw.graph.nodes:
            if isinstance(n.meta.get('val'),torch.Tensor): producer.setdefault(key(n),n)
        inventory=[]
        for n in saved:
            v=n.meta['val']; s=key(n); base=producer[s]; gid=group.setdefault(s,len(group)); cat=('input:'+inputs_by_storage[s] if s in inputs_by_storage else 'returned_output' if s==key(outs[0]) else 'intermediate')
            inventory.append(dict(node=n.name,op=str(n.target),operands=[a.name for a in n.all_input_nodes],shape=list(v.shape),stride=list(v.stride()),dtype=str(v.dtype),logical_bytes=v.numel()*v.element_size(),storage_group=gid,storage_bytes=v.untyped_storage().nbytes(),category=cat,storage_producer=base.name,producer_op=str(base.target)))
        unique={r['storage_group']:r for r in inventory}.values()
        record.update(saved=inventory,saved_logical_bytes=sum(r['logical_bytes'] for r in inventory),saved_unique_bytes=sum(r['storage_bytes'] for r in unique), non_input_non_output_unique_bytes=sum(r['storage_bytes'] for r in unique if r['category']=='intermediate'))
        return fw,bw
    return aot_function(fn, fw_compiler=lambda g,_:make_boxed_func(g.forward),bw_compiler=lambda g,_:make_boxed_func(g.forward),partition_fn=partition,decompositions=decomps,dynamic=False)

def run():
    result=dict(source=str(model),sha256=hashlib.sha256(source).hexdigest(),torch=str(torch.__version__),torch_git=torch.version.git_version,decomposition_count=len(decomps),runtime_estimator=config.activation_memory_budget_runtime_estimator,solver=config.activation_memory_budget_solver,S3={},real={})
    result.update(S3_shape={'N':65536,'D':1024,'I':3072},real_shape={'N':29,'D':16,'I':48},seed=54,inputs=labels,inputs_dtype='float32',requires_grad=labels[:6],caps=[4.0,25.0],eps=1e-6,gradient_reference='eager CPU VJP, same primals and random output tangent, document breaks every seven tokens',tolerance=dict(atol=0.004,rtol=0.02),context='Follow-on to #4f3dbeb: Chen selective checkpointing and Checkmate memory-constrained scheduling motivate a stage-local split-block policy. This probes a different granularity: one compiled MLP region within S3, not the outer policy or a Checkmate optimizer.',limitations=[
        'Static contiguous CPU FakeTensors, explicit tensor arguments to aot_function, Inductor select_decomp_table but no Dynamo or Inductor lowering, fusion, buffer planning or code generation. Target device, graph boundaries, static weight treatment and Torch version may change the cut.',
        'Budgets are normalized between the partitioner input-size baseline and runtime-optimized cut; they are not fractions of VRAM or hard byte targets. FLOP proxy/heuristics are not measured runtime costs.',
        'Saved storage counts fw outputs after the single user output, deduplicated by backing storage. Input references are not new allocations. Non-input storage includes the BF16 weight casts. Neither number is a liveness peak, nor does it include backward workspace, other blocks, checkpoint-wrapper replay, distributed training or allocator effects.',
        'GEMMs are FX nodes, not physical launches. No GPU timing, peak memory, fit under the claimed 62 GiB guard, stage policy, or BPB conclusion. Real small-shape gradient comparison is not an S3 numerical test.'
    ])
    assert config.activation_memory_budget_runtime_estimator=='flops'
    for b in budgets:
        rec=result['S3'][str(b)]={}
        with FakeTensorMode(),config.patch(activation_memory_budget=b):
            xs=inputs(65536,1024,3072,True); y=compile_at(b,rec,f'b{b}')( *xs); assert isinstance(y,FakeTensor)
            torch.autograd.grad(y,xs[:6],torch.empty_like(y))
    torch.manual_seed(54); xs=inputs(29,16,48,False); tangent=torch.randn_like(xs[0])
    def evaluate(f):
        y=f(*xs); return (y, *torch.autograd.grad(y,xs[:6],tangent))
    ref=evaluate(fn)
    for b in budgets:
        rec=result['real'][str(b)]={}
        with config.patch(activation_memory_budget=b): vals=evaluate(compile_at(b,rec))
        errors={}
        for label,y,r in zip(['output',*labels[:6]],vals,ref):
            delta=(y-r).detach(); errors[label]=dict(max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/r.detach().norm().clamp_min(1e-30)))
            torch.testing.assert_close(y,r,atol=0.004,rtol=0.02)
        rec['errors']=errors
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for b,r in result['S3'].items(): print(b, len(r['saved']),r['saved_unique_bytes']/2**20,r['non_input_non_output_unique_bytes']/2**20,[n['role'] for n in r['bw_gemms'] if n['role']!='derivative'])
    for b,r in result['real'].items(): print('CPU',b,r['errors'])

if __name__=='__main__': run()
