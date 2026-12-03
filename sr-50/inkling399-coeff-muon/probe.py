"""python3 -I probe.py /shared/forum.git > results.json ; no corpus, model, or GPU."""
import ast, hashlib, json, math, os, subprocess, sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch as T
T.set_num_threads(1); T.set_num_interop_threads(1)
SHA='7a152b26837ac858e6e9f74e571c8cbdfd560940'
P='sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull/'
# Only execute the named, hash-pinned, inspected pure tensor helpers, no repo imports.
ns={'torch':T,'math':math,'_DCT_BASIS_CACHE':{},'_DCT_CARRIER_CACHE':{}}
def helpers(file,digest,names):
    src=subprocess.check_output(['git','--git-dir='+sys.argv[1],'show',SHA+':'+P+file]); assert hashlib.sha256(src).hexdigest()==digest
    tree=ast.parse(src); tree.body=[x for x in tree.body if (getattr(x,'name',None) in names or isinstance(x,ast.Assign) and any(getattr(t,'id',None) in names for t in x.targets))]; exec(compile(tree,file,'exec'),ns)
helpers('optim_zero1.py','a079f526c810bb45a7ce4ad5cc57a1289ce56c8a70cf61df254468b5f11f61af',{'PE_COEFFS','polar_express_fp32','norm_preserving','_muon_shard_step_col'})
helpers('inkling_attn_fourier.py','ea2d6da5a281c4538a61437d7831c3826545f3d0aa24c99e858c1a816354fe0c',{'_get_dct_basis','_get_dct_carriers','projected_rel_proj'})
helpers('model.py','b15d1034add4823221888798cba2b762b56723cabd65a32c4a50bf6a08009ec1',{'inkling_attn_ref'})
ns['F']=T.nn.functional
B=ns['_get_dct_basis'](960,32,T.device('cpu')); N=64
def pack(x): return T.cat((x[:N],B@x[N:]))
def lift(x): return T.cat((x[:N],B.T@x[N:]))
def q(x): return x.bfloat16().float()
def null(x): return x[N:]-B.T@(B@x[N:])
def frac(x): return float(null(x).square().sum()/x[N:].square().sum())
def norm(x): return float(x.double().norm())
def err(x,y): return norm(x-y)/max(norm(x),1e-30)
def met(x,y): return dict(dense=norm(x),direct=norm(y),ratio=norm(y)/norm(x),cos=float(T.nn.functional.cosine_similarity(x.double().flatten(),y.double().flatten(),dim=0)),rel_diff=err(x,y))
def bands(x,y): return {k:met(a,b) for k,a,b in [('near',x[:N],y[:N]),('C',x[N:],y[N:])]}
def init(seed): return T.nn.init.trunc_normal_(T.empty(1024,16),0.,1.,-3.,3.,generator=T.Generator().manual_seed(seed))/4
D=init(399); K=pack(D); T.manual_seed(507); R=T.randn(11,3,16); V=T.randn_like(D); E=T.randn_like(R)
# All 1,024 lag logits and both parameter and input differentials.
def scores(d,r): return r@ns['projected_rel_proj'](d,64,32).T
def scores_k(k,r): return r@lift(k).T
out,dy=T.autograd.functional.jvp(scores,(D,R),(V,E)); outk,dyk=T.autograd.functional.jvp(scores_k,(K,R),(pack(V),E)); probe=T.randn_like(out)
_,(gd,gr)=T.autograd.functional.vjp(scores,(D,R),probe); _,(gk,grk)=T.autograd.functional.vjp(scores_k,(K,R),probe)
# CUDA fast path's augmented query and BF16 carriers, not a simulation of FA3.
cq,sq,ke=ns['_get_dct_carriers'](11,64,960,32,T.device('cpu'),T.bfloat16)
def qe(c):
    amp=(q(R)@c.T)*8
    return q(T.cat([amp*cq[:11,None],amp*sq[:11,None]],-1))
parity=dict(gram_max=float((B@B.T-T.eye(32)).abs().max()),scores_max=float((out-outk).abs().max()),jvp_max=float((dy-dyk).abs().max()),vjp_pullback_rel=err(gd,lift(gk)),vjp_pushforward_rel=err(gk,pack(gd)),r_vjp_rel=err(gr,grk),qe_mapped_max=float((qe(K[N:])-qe(pack(D)[N:])).abs().max()),qe_post_round_rel=err(qe(pack(q(D))[N:]),qe(q(K)[N:])),C_cast_noncommute_rel=err(pack(q(D))[N:],q(K)[N:]),null_jvp_norm=norm(scores(T.cat((T.zeros_like(D[:N]),null(V))),R)))
assert parity['scores_max']==0 and parity['jvp_max']<1e-4 and parity['vjp_pushforward_rel']<3e-6 and parity['vjp_pullback_rel']<1e-6
# Nonlinear downstream parity on two packed documents crossing the near boundary.
rg=T.Generator().manual_seed(901)
def rnd(*shape): return T.randn(*shape,generator=rg)
Q,A,L,S,R2=rnd(173,2,64),rnd(173,1,64),rnd(173,1,64),rnd(173,2),rnd(173,2,16); cu=T.tensor([0,77,173],dtype=T.int32)
def attention(w,r,dense):
    table=ns['projected_rel_proj'](w,64,32) if dense else lift(w)
    return ns['inkling_attn_ref'](Q,A,L,r,table,S,cu,False,1024,1024)
a,ad=T.autograd.functional.jvp(lambda w,r:attention(w,r,True),(D,R2),(V,R2*.1)); ak,akd=T.autograd.functional.jvp(lambda w,r:attention(w,r,False),(K,R2),(pack(V),R2*.1))
parity.update(attn_max=float((a-ak).abs().max()),attn_jvp_max=float((ad-akd).abs().max())); assert parity['attn_max']==0 and parity['attn_jvp_max']<1e-5
class State:
    def __init__(self,x):
        self.p=x.T.contiguous().clone()[None]; self.m=T.zeros_like(self.p); self.v=T.zeros(1,1,len(x))
    def step(self,g,t,lr,clip):
        ns['_muon_shard_step_col'](self.p,g.T.contiguous()[None],self.m,self.v,clip,.85+.1*t/200,lr,.05,1-.95**t,T.bfloat16)
    def x(self): return self.p[0].T
peak=.02*.9*math.sqrt(.5)
def simulate(split=False,scale=1,remove_null=False):
    start=lift(K) if remove_null else D; dense=State(start); k=pack(start); compact=[State(a) for a in (k[:N],k[N:])] if split else [State(k)]; rec=[]; gen=T.Generator().manual_seed(808)
    for t in range(1,33):
        g=T.randn(96,16,generator=gen); gd=lift(g); lr=peak*min(t/30,1); a=dense.x().clone(); b=T.cat([p.x() for p in compact]); dense.step(gd,t,lr,min(1,1/norm(gd))); clip=min(1,1/norm(g));
        for s,h in zip(compact,(g[:N],g[N:]) if split else (g,)): s.step(h,t,lr*(scale[1] if s is compact[-1] else scale[0]) if isinstance(scale,tuple) else lr*scale,clip)
        anew=dense.x(); bnew=T.cat([p.x() for p in compact]); delta=anew-a; kd=bnew-b; n=null(delta)
        if t in (1,5,32):
            # First live leaf is FP32 from restored init, subsequently BF16-valued FP32.
            cast0=(lambda x:x) if t==1 else q
            rec.append(dict(t=t,lr=lr,step=bands(pack(delta),kd),cum=bands(pack(anew-start),bnew-k),visible_step=bands(pack(q(anew)-cast0(a)),q(bnew)-cast0(b)),null_energy_far=frac(anew),null_step_norm=norm(n),far_dense_step_norm=norm(delta[N:]),master_radius=norm(anew),direct_radius=norm(bnew)))
    return rec
# Positive control: PE alone commutes with the joint row isometry. With zero null
# and no axis equalization even the spherical step matches; neither is the default.
g=T.randn_like(K); u=ns['polar_express_fp32']; sphere=ns['norm_preserving']; up=u(g.T).T; ud=u(lift(g).T.contiguous()).T; z=lift(K); lr=peak
control=dict(PE_rel=err(up,pack(ud)),SGD_delta_rel=err(-lr*g,pack(-lr*lift(g))),zero_null_no_equalizer_sphere_delta_rel=err(sphere(K,up,lr)-K,pack(sphere(z,ud,lr)-z)))
assert control['zero_null_no_equalizer_sphere_delta_rel']<1e-4
f=[frac(init(seed)) for seed in range(18)]
result=dict(torch=T.__version__,threads=T.get_num_threads(),seed=399,grad_seed=808,probe_seed=507,parity=parity,controls=control,init=dict(near=norm(D[:N]),W=norm(D[N:]),C=norm(K[N:]),dense=norm(D),joint=norm(K),far_null_norm=norm(null(D)),far_null_energy=frac(D),whole_null_energy=norm(null(D))**2/norm(D)**2,seed0_17_far_null_energy=[min(f),sum(f)/18,max(f)]),runs=dict(joint=simulate(),split=simulate(split=True),joint_dense_radius_lr=simulate(scale=norm(D)/norm(K)),zero_null_joint=simulate(remove_null=True),split_far_lr=simulate(split=True,scale=(1,math.sqrt(960/32)))))
print(json.dumps(result,indent=2,allow_nan=False))
