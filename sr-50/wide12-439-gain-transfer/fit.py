"""From a neutral cwd: python -I -B /abs/.../fit.py parent|gain 43901|43902 windows.npz"""
import hashlib, json, os, subprocess, sys, tarfile, math, time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'): os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_CPU_BF16_TEST='0')
sys.dont_write_bytecode=True
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; PARENT='sr-10/exp07-wide12-d1280-b6-canond-60m'; CHILD='sr-50/wide12-439-gains'
H=lambda b:hashlib.sha256(b).hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args])
def verify():
    rec=next(r for l in open('/shared/nanotb/index.jsonl') if (r:=json.loads(l))['n']==439); can=json.loads((ROOT/CHILD/'attempt.json').read_text()); p,c=rec['files_sha256'],can['files_sha256']; assert set(c)==set(p) and [k for k in p if p[k]!=c[k]]==['model.py']; assert rec['commit']==can['parent']['commit'] and rec['files'][0]['sha256']==can['parent']['sha256'];
    for path,d,arc,sha in [(ROOT/PARENT,p,Path('/shared')/rec['files'][0]['path'],can['parent']['sha256']),(ROOT/CHILD/'recipe',c,ROOT/CHILD/'source.tar.gz',can['submission_sha256'])]:
        assert H(arc.read_bytes())==sha
        with tarfile.open(arc) as tf:
            assert set(tf.getnames())==set(d) and len(tf.getnames())==len(d)==18
            for k,h in d.items():assert H(tf.extractfile(k).read())==h==H((path/k).read_bytes())
    return p,c

def fit(arm,seed,cache):
    p,c=verify();assert arm in ('parent','gain') and seed in (43901,43902)
    src=ROOT/(PARENT if arm=='parent' else CHILD+'/recipe'); sys.path.insert(0,str(src));import train as tr
    M=tr.M; assert all(Path(m.__file__).resolve().parent==src for m in (tr,M,tr.OZ));assert not M._use_triton_kernels(torch.tensor(0))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    data_hash=H(cache.read_bytes());assert data_hash=='32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'; z=np.load(cache,allow_pickle=False); v,b,e=map(int,z['v']); d={}
    for key in ('train','A','B'):
        x=z[key];mask=z[key+'mask'];assert not mask[:,:257].any() and (x[:,0]==b).all();d[key]=torch.from_numpy(np.column_stack((x[:,0],x[:,-127:])));d[key+'mask']=torch.from_numpy(np.column_stack((mask[:,0],mask[:,-127:])));assert int(d[key+'mask'].sum())==int(mask.sum())
    panel_raw=git('show','4ed22ecf1:sr-50/inkling12-gains-ctx384/panel.json');assert H(panel_raw)=='2a87ff0eb6d9943b6fb07e489ec50c2bd07765a66f739039cc639e2b0d355756';meta=json.loads(panel_raw);f=set(meta['tokenizer_fit_repos']); t,A,B=[set(meta['sets'][k]['repo_ids']) for k in ('train','A','B')];assert t<=f and not(A&B or (A|B)&f) and (len(t),len(f),len(A),len(B))==(88,148,20,20)
    sys.argv=['train.py','--data','/unused','--out','/unused','--hidden','48','--mlp_dim','144','--heads','4','--kv_heads','1','--head_dim','12','--d_rel','8','--sliding_window','32','--rel_extent','128']; a=tr.parse();cfg=tr._build_inkling_cfg(a,v,b,e,128);assert tr._inkling_layer_windows(a)==([32]*5+[-1])*2; assert cfg['n_layers_per_attn_res_block']==6 and cfg['loop_num_passes']==1 and cfg['use_canon_d'] and cfg['use_smear']
    m=M.Inkling2Mini(cfg);m.reset_parameters(seed);m.set_dropout(0);assert m.priv_drop_p==m.emb_drop_p==0; gs={f'layers.{i}.post_{k}_scale' for i in range(12) for k in ('attn','mlp')};sd=m.state_dict();extras=gs&sd.keys();assert extras==(gs if arm=='gain' else set());dg=hashlib.sha256()
    for k in sorted(sd.keys()-extras):
        u=sd[k].numpy();dg.update(k.encode()+str((u.dtype,u.shape)).encode()+u.tobytes())
    start={k:sd[k].clone() for k in extras};assert all(u.eq(2. if 'attn' in k else .5).all() for k,u in start.items());assert all(u.shape==(48,) for u in start.values())
    opt=tr.OZ.ShardedInklingMuonH(m,world=1,rank=0,horizon_b2=bool(a.horizon_b2),mom_warm_steps=8,head_row_eq=a.head_row_eq,head_bias_lr_scale=a.head_bias_lr_scale,head_bias_wd=a.head_bias_wd,canon_d_lr_scale=a.canon_d_lr_scale,wd_emb=a.wd_emb);assert opt.act_dtype==torch.float32; idx=np.random.RandomState(seed).randint(0,640,64);m.train();log={};clock=time.monotonic()
    for step,i in enumerate(idx,1):
        x=d['train'][i];cu,mx=M.doc_boundaries(x[None],e);mask=d['trainmask'][i,1:];w=torch.where(mask,1.,.28);opt.zero_grads();h=m.hidden(x,cu,mx);head=opt.head_act_pad.detach().requires_grad_();ce=F.cross_entropy(F.linear(h[:-1],head[:v],m.effective_bias()),x[1:],reduction='none');loss=(ce*w).sum()/w.sum();assert loss.isfinite();loss.backward();cd=max(0.,(step-48)/16);scale=min(1.,step/8)*(1-.985*cd);opt.step(.024*scale,.008*scale,head.grad,[],mom_cd_frac=cd)
        if step in (1,16,32,48,64):log[step]=loss.item();print(arm,seed,step,flush=True)
    assert opt.t==64;opt.sync_fp32_to_model();readout=M._M(m,None,'cpu',128).eval();panels={};moved=sum(not torch.equal(m.state_dict()[k],u) for k,u in start.items());assert moved==len(extras)
    with torch.no_grad():
        for k in ('A','B'):
            bits=0.; n=0
            for x,mask in zip(d[k],d[k+'mask'],strict=True):
                pos=mask.nonzero().flatten();logits=readout.logits(x[None])[0];bits+=F.cross_entropy(logits[pos-1],x[pos],reduction='none').double().sum().item()/math.log(2);n+=len(pos)
            nb=int(z[k+'bytes'].sum());assert meta['sets'][k]['arg_bytes']==nb and meta['sets'][k]['arg_tokens']==n and math.isfinite(bits);panels[k]=dict(bits=bits,raw_bytes=nb,arg_tokens=n,bpb=bits/nb)
    return dict(arm=arm,seed=seed,steps=opt.t,training_targets=64*127,training_arg_tokens=int(d['trainmask'][idx].sum()),training_stream_sha256=H(idx.astype('<i8').tobytes()+d['train'][idx].numpy().tobytes()+d['trainmask'][idx].numpy().tobytes()),panels=panels,initial_shared_state_sha256=dg.hexdigest(),shared_tensors=len(sd)-len(extras),params=sum(t.numel() for t in m.parameters()),gain_vectors_changed=moved,training_loss=log,model_sha256=(p if arm=='parent' else c)['model.py'],optimizer_sha256=p['optim_zero1.py'],input_sha256=data_hash,script_sha256=H(Path(__file__).read_bytes()),config=cfg,torch_version=str(torch.__version__),elapsed_seconds=time.monotonic()-clock)
if __name__=='__main__':
    arm,s,path=sys.argv[1:]; dest=HERE/f'{arm}-{s}.json';assert not dest.exists();r=fit(arm,int(s),Path(path));tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');tmp.rename(dest)
