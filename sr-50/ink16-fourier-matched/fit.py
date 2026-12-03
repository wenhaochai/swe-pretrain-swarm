"""Run python3 -I /absolute/path/fit.py resume [windows.npz]. Linux, one CPU worker."""
import os, sys, json, hashlib, math, fcntl, subprocess, time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='', TRITON_INTERPRET='0', NANOTB_CPU_BF16_TEST='1')
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; BRANCH='sr-50/ink16-fourier-matched'; H=lambda b:hashlib.sha256(b).hexdigest()
INPUT='32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'; ARCH='2440ac51d6d795bb1711b0d97eb841d0d6a77762de88b15799850009b8426d59'
SEEDS=list(range(41501,41505)); ARMS={'exact':('sr-32/exp08a-b60m-ink16-dsir-sysmacro','e24b083e485676e40230a34a3a9dba3a7e742461'),'fourier':('sr-50/ink16-dsir-fourier','95b326e3a908bf1c24b399d8a4daf24a4b82193d')}
CACHE=Path('/workspace/ink16-screen-runtime/windows.npz'); ATTR='Co-Authored-By: Claude Code <noreply@anthropic.com>'; BUILDS='Builds-on: '+', '.join(k+'@'+v for k,v in ARMS.values())+'; panels sr-50/inkling12-gains-ctx384@4ed22ecf1.'
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*map(str,args)],text=True).strip()
def out(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def dataset(path):
    assert H(path.read_bytes())==INPUT
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    for tag in ('train','A','B'):
        x,m=d[tag],d[tag+'mask'];assert not m[:,:193].any() and (x[:,0]==d['v'][1]).all();d[tag]=np.concatenate([x[:,:1],x[:,-191:]],1);d[tag+'mask']=np.concatenate([m[:,:1],m[:,-191:]],1)
    return d
def plan(d,s):
    i=SEEDS.index(s);tag='AABB'[i];start=16*(i%2);idx=np.random.RandomState(s).randint(0,640,32);ids=d['train'][idx];mask=d['trainmask'][idx];sel=slice(start,start+16);m=d[tag+'mask'][sel];return dict(seed=s,steps=32,train_args=int(mask.sum()),train_nonargs=int(32*191-mask.sum()),stream_sha=H(idx.astype('<i8').tobytes()+ids.astype('<i8').tobytes()+mask.tobytes()),panel=tag,rows=[start,start+16],arg_tokens=int(m.sum()),arg_bytes=int(d[tag+'bytes'][sel].sum()),held_sha=H(d[tag][sel].astype('<i8').tobytes()+m.tobytes()+d[tag+'bytes'][sel].astype('<i8').tobytes())),idx,sel

def worker(arm,s,path):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(s)
    folder,commit=ARMS[arm];src=ROOT/folder;assert not git('diff',commit,'--',folder);sys.path.insert(0,str(src));import model,inkling_trunk as T,optim_zero1 as O
    assert all(Path(mod.__file__).resolve().parent==src for mod in (model,T,O));assert not T._use_triton_kernels(torch.tensor(0))
    d=dataset(path);p,idx,sel=plan(d,s);V,b,e=map(int,d['v']);c=dict(T.INKLING_CONFIG,vocab=V,bos_id=b,eos_id=e,seq_len=192,hidden=32,inter=96,heads=2,kv_heads=1,head_dim=16,layers=16,loop_start=4,loop_end=12,loop_num_passes=1,sliding_window_every_n=4,n_layers_per_attn_res_block=4,fourier_near=64,fourier_freqs=32);assert (c['rel_extent'],c['sliding_window_size'],c['d_rel'],c['attn_sublayer_scale'],c['mlp_sublayer_scale'])==(1024,1024,16,2.,.5)
    m=model.Inkling2Mini(c);m.reset_parameters(s);assert [i for i,bk in enumerate(m.layers) if not bk.is_sliding]==[3,7,11,15];dig=hashlib.sha256()
    for k,t in m.state_dict().items():dig.update(k.encode()+str(list(t.shape)).encode()+t.numpy().tobytes())
    o=O.ShardedSplitMuonH(m,rank=0,world=1,mom_warm_steps=4,head_row_eq=.15,wd_emb=.04);m.train();cu=torch.tensor([0,192],dtype=torch.int32);start=time.monotonic();cnt=0;log=[];probe=None
    for step,i in enumerate(idx,1):
        x=torch.from_numpy(d['train'][i]);mask=torch.from_numpy(d['trainmask'][i,1:]);w=torch.where(mask,1.,.28);cnt+=int(mask.sum());o.zero_grads();h=m.hidden(x,cu,192);head=o.head_act_pad.detach().float().requires_grad_();ce=F.cross_entropy(F.linear(h[:-1].float(),head),x[1:],reduction='none');loss=(ce*w).sum()/w.sum();assert loss.isfinite();loss.backward()
        if step==1:
            grads=[bk.rel_proj.weight.grad.detach() for bk in m.layers];probe=[float(g[64:192].norm()) for g in grads];assert min(probe)>0
            tail=max(float(g[192:].abs().max()) for g in grads);assert (tail>0)==(arm=='fourier') # DCT projection spreads visible gradient to unvisited tap rows
        cd=max(0.,(step-24)/8);mult=min(step/4,1.)*(1-.985*cd);o.step(.024*mult,.008*mult,head.grad,[],mom_cd_frac=cd)
        if step in (1,8,16,24,32):log.append(float(loss.detach()));print(arm,s,'step',step,flush=True)
    assert o.t==32 and cnt==p['train_args'];o.sync_fp32_to_model(mode='raw');m.eval();bits=0.;nt=0;tag=p['panel']
    with torch.no_grad():
        for row,mask in zip(d[tag][sel],d[tag+'mask'][sel],strict=True):
            x=torch.from_numpy(row);pos=torch.from_numpy(np.flatnonzero(mask));h=m.hidden(x,cu,192);bits+=F.cross_entropy(m.lm_head(h[pos-1]).float(),x[pos],reduction='none').double().sum().item()/math.log(2);nt+=len(pos)
    assert nt==p['arg_tokens'] and math.isfinite(bits);return dict(**p,arm=arm,init_sha=dig.hexdigest(),cfg_sha=H(json.dumps(c,sort_keys=True).encode()),params=m.param_counts()['total_params'],optimizer_sha=H((src/'optim_zero1.py').read_bytes()),commit=commit,code_sha=H(Path(__file__).read_bytes()),input_sha=INPUT,mid_grad_min=min(probe),unvisited_grad_max=tail,weighted_training_loss_checkpoints=log,arg_bits=bits,local_arg_bpb=bits/p['arg_bytes'],elapsed_s=time.monotonic()-start,torch_version=str(torch.__version__))

def publish(files,msg):
    git('add','--',*files)
    if git('diff','--cached','--name-only','--',*files): git('commit','--only','-m',msg,'-m',BUILDS,'-m',ATTR,'--',*files)
    git('push','origin','HEAD:refs/heads/'+BRANCH)

def resume(path):
    assert git('branch','--show-current')==BRANCH and not git('diff','HEAD','--',HERE/'fit.py',HERE/'prereg.json');pre=json.loads((HERE/'prereg.json').read_text());d=dataset(path);pairs=[]
    with open('/tmp/sr50-prefix-loss-control.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);print('runner pid',os.getpid(),'exclusive lock; one CPU thread',flush=True)
        for s,frozen in zip(SEEDS,pre['pairs'],strict=True):
            p,_,_=plan(d,s);assert p==frozen;rows=[]
            for arm in ARMS:
                dest=HERE/f'{arm}-{s}.json'
                if not dest.exists():subprocess.run([sys.executable,'-I',__file__,'worker',arm,str(s),str(path)],check=True,timeout=1200,pass_fds=(lock.fileno(),),env=dict(os.environ,SCREEN_LOCK_FD=str(lock.fileno())))
                r=json.loads(dest.read_text());assert all(r[k]==v for k,v in p.items()) and r['code_sha']==H(Path(__file__).read_bytes()) and r['input_sha']==INPUT and r['arm']==arm and r['commit']==ARMS[arm][1] and 0<r['arg_bits']<float('inf') and r['local_arg_bpb']==r['arg_bits']/p['arg_bytes'];rows.append(r);publish([dest],f'Preserve {arm} matched-step endpoint for {s}')
            a,b=rows;assert all(a[k]==b[k] for k in ('init_sha','cfg_sha','params','optimizer_sha','torch_version'));delta=b['local_arg_bpb']-a['local_arg_bpb'];pairs.append(dict(seed=s,exact=a['local_arg_bpb'],fourier=b['local_arg_bpb'],delta=delta));print(pairs[-1],flush=True)
        ds=[r['delta'] for r in pairs];out(HERE/'results.json',dict(pairs=pairs,mean_delta=sum(ds)/4,wins=sum(x<0 for x in ds),gate=all(x<0 for x in ds)));publish([HERE/'results.json'],'Report all four exact vs Fourier quality pairs')
if __name__=='__main__':
    if sys.argv[1]=='resume':resume(Path(sys.argv[2]) if len(sys.argv)>2 else CACHE)
    elif sys.argv[1]=='worker':
        fd=int(os.environ['SCREEN_LOCK_FD']);assert os.path.samefile('/tmp/sr50-prefix-loss-control.lock',f'/proc/self/fd/{fd}');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);arm,s=sys.argv[2],int(sys.argv[3]);r=worker(arm,s,Path(sys.argv[4]));out(HERE/f'{arm}-{s}.json',r)
