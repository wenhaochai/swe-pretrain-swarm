"""SM90 resource screen from actual bound dQ/dRel arguments; never launches on GPU."""
import hashlib,importlib.util,itertools,json,re,subprocess,sys,tempfile
from pathlib import Path
import torch,triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
from triton.compiler import ASTSource,compile,make_backend
from triton.runtime.jit import create_function_from_signature
src=Path(__file__).resolve().parent;torch.set_num_threads(1);target=GPUTarget('cuda',90,32);backend=make_backend(target)
ptxas=get_ptxas(90);print('Triton',triton.__version__,'ptxas',ptxas.version,flush=True);seen={}

class Capture:
    def __init__(self,fn,op,label):self.fn,self.op,self.label=fn,op,label;self.bind=create_function_from_signature(fn.signature,fn.params,backend)
    def __getitem__(self,grid):
        def call(*args,**kw):
            fn=self.fn;bound,_,_=self.bind(*args,**kw)
            if self.op=='bwd_dq_drel':
                assert kw['num_warps']==4 and kw['num_stages']==2 and kw['BLOCK_M']==kw['BLOCK_N']==64 and tuple(grid)==(32,6)
                for w,s in itertools.product((4,8),(1,2)):
                    opts=dict(kw,num_warps=w,num_stages=s);bound,spec,launch=self.bind(*args,**opts);opt,sig,c,attr=fn._pack_args(backend,opts,bound,spec,launch);ast=ASTSource(fn,sig,c,attr);key=(kw['IS_SLIDING'],w,s)
                    signature=(sig,c,attr,opt.__dict__);assert key not in seen or seen[key]==signature;seen[key]=signature
                    k=compile(ast,target=target,options=opt.__dict__);assert k.asm['cubin'][:4]==b'\x7fELF'
                    with tempfile.TemporaryDirectory() as tmp:
                        p=Path(tmp)/'dq.ptx';p.write_text(k.asm['ptx']);log=subprocess.run([ptxas.path,'-lineinfo','-v','--gpu-name='+sm_arch_from_capability(90),str(p),'-o',str(p.with_suffix('.o'))],capture_output=True,text=True,check=True).stderr
                    regs=int(re.search(r'Used (\d+) registers',log)[1]);stack,st,ld=map(int,re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',log).groups());shared=k.metadata.shared
                    # Bounds only: raw per-SM capacity divided by per-block requirements, ignoring rounding etc.
                    ceiling=min(65536//(32*w*regs),233472//shared,64//w,32)
                    print(json.dumps(dict(arm=self.label,sliding=bool(kw['IS_SLIDING']),warps=w,stages=s,regs=regs,stack=stack,spill_store=st,spill_load=ld,shared=shared,blocks_upper=ceiling)),flush=True)
            for name in {'fwd':('OUT_ptr','LSE_ptr'),'bwd_dq_drel':('DQ_ptr','DREL_ptr'),'bwd_dkv':('DK_ptr','DV_ptr')}[self.op]:bound[name].zero_()
        return call

for label,path,sha in [('zero',Path(sys.argv[1])/'model.py','bafa2c1282589d84b16c6d7292eeaa66ecd2b51e920ec8070c5668f909b73cb8'),('tail',src/'model.py','245d526275277fb9ce3df5b920767842997eeec43425f15ca09f16218dd012e6')]:
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha;sp=importlib.util.spec_from_file_location(label,path);m=importlib.util.module_from_spec(sp);sys.modules[label]=m;sp.loader.exec_module(m)
    for op in ('fwd','bwd_dq_drel','bwd_dkv'):
        attr=f'_inkling_attn_{op}_kernel';setattr(m,attr,Capture(getattr(m,attr),op,label))
    n=2048;ds,de,*_=m.build_doc_meta(torch.tensor([0,65,n],dtype=torch.int32),n,16,1.)
    for sliding in (False,True):
        xs=[torch.zeros(shape,dtype=dtype,requires_grad=True) for shape,dtype in [((n,6,64),torch.bfloat16),((n,2,64),torch.bfloat16),((n,2,64),torch.bfloat16),((n,6,16),torch.bfloat16),((1024,16),torch.float32),((n,6),torch.float32)]]
        out=m._InklingTritonAttn.apply(*xs,ds,de,sliding,1024,1024);torch.autograd.grad(out,xs,torch.zeros_like(out))
assert len(seen)==8
