"""Separate query reduction width from GQA rolling. Two modes: interp / compile."""
import hashlib,importlib.util,itertools,json,os,re,subprocess,sys,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import dkv_gpu_gate as gate
path=Path(sys.argv[1]).resolve()/'model.py';assert hashlib.sha256(path.read_bytes()).hexdigest()=='364c47637e6d119d2e9b54d64123855e623c14a332fb4068e103df633ff6c679';assert hashlib.sha256((src/'model.py').read_bytes()).hexdigest()=='bafa2c1282589d84b16c6d7292eeaa66ecd2b51e920ec8070c5668f909b73cb8'
spec=importlib.util.spec_from_file_location('stock',path);stock=importlib.util.module_from_spec(spec);sys.modules['stock']=stock;spec.loader.exec_module(stock)
attr='_inkling_attn_bwd_dkv_kernel';arms=[('static',getattr(stock,attr)),('rolled',getattr(gate.M,attr))];torch.set_num_threads(1)
fixed='--fixed64' in sys.argv[3:]
variants=[(label,fn,64,warps,stages) for label,fn in arms for warps,stages in ([(4,2)] if label=='static' else [(4,1),(8,1)])] if fixed else [(label,fn,m,4,1) for label,fn in arms for m in (64,32)]
if sys.argv[2]=='interp':
    assert os.environ.get('TRITON_INTERPRET')=='1'
    def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
    for fn in (gate.M._inkling_attn_fwd_kernel,*(f for _,f in arms)):fn.fn.__globals__['range']=scalar_range
    class Tile:
        def __init__(self,fn,m,stages):self.fn,self.m,self.stages=fn,m,stages
        def __getitem__(self,grid):
            def call(*args,**kw):return self.fn[grid](*args,**dict(kw,BLOCK_M=self.m,num_stages=self.stages))
            return call
    for rank,w in itertools.product((1,3),(0,65)):
        cpu=tuple(x.half() if x.dtype==torch.bfloat16 else x for x in gate.case(rank,259))
        if fixed:
            lengths=[1,62,1,1,64,129,1];end=torch.tensor(lengths).cumsum(0);ds=torch.repeat_interleave(end-torch.tensor(lengths),torch.tensor(lengths)).int();cpu=(*cpu[:-1],ds)
        launch,k,_=gate.prepare(cpu,w,'cpu');got={}
        for label,fn,m,warps,stages in variants:
            setattr(gate.M,attr,Tile(fn,m,stages));ab=tuple(torch.full_like(k,float('nan')) for _ in range(2));launch(*ab,warps);assert all(torch.isfinite(x).all() for x in ab);got[label,warps if fixed else m]=ab
        diff=lambda a,b:[int(torch.count_nonzero(x!=y)) for x,y in zip(a,b)]
        if fixed:
            counts=[diff(got['static',4],got['rolled',u]) for u in (4,8)];print(json.dumps(dict(rank=rank,window=w,changed=counts)),flush=True);assert counts==[[0,0],[0,0]];continue
        print(json.dumps(dict(rank=rank,window=w,roll64=diff(got['static',64],got['rolled',64]),roll32=diff(got['static',32],got['rolled',32]),tile_static=diff(got['static',64],got['static',32]),tile_rolled=diff(got['rolled',64],got['rolled',32]))),flush=True)
elif sys.argv[2]=='compile':
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
    from triton.compiler import ASTSource,compile
    for (label,fn,m,warps,stages),sliding in itertools.product(variants,(False,True)):
        const=dict(GQA_GROUPS=3,HD=64,REL_EXTENT=1024,WINDOW=1024,IS_SLIDING=sliding,BLOCK_M=m,BLOCK_N=64);types=['*bf16']*5+['*fp32','*fp32','*i32','*bf16','*bf16']+['i32']*8+['fp32']+['constexpr']*len(const)
        ast=ASTSource(fn,dict(zip(fn.arg_names,types,strict=True)),const,{(i,):[['tt.divisibility',16]] for i in (*range(16),17)})
        out=compile(ast,target=GPUTarget('cuda',90,32),options=dict(num_warps=warps,num_stages=stages))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'dkv.ptx';p.write_text(out.asm['ptx']);log=subprocess.run([get_ptxas(90).path,'-lineinfo','-v','--gpu-name='+sm_arch_from_capability(90),str(p),'-o',str(p.with_suffix('.o'))],check=True,capture_output=True,text=True).stderr
        print(json.dumps(dict(loop=label,m=m,warps=warps,stages=stages,sliding=sliding,shared=out.metadata.shared,spill=list(map(int,re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',log).groups())),regs=int(re.search(r'Used (\d+) registers',log)[1]))),flush=True)
else:raise ValueError(sys.argv[2])
