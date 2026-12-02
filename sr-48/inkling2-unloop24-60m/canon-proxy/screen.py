import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
source='/data/train/sessions.jsonl.gz'
opened=set()
def guard(event,args):
    if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes)):
        p=os.path.realpath(os.fsdecode(args[0]))
        if p=='/data' or p.startswith('/data/'):
            if p!=source: raise RuntimeError(p)
            opened.add(p)
        if p.startswith(('/tmp/sr48','/workspace/')): raise RuntimeError(p)
    if event in ('socket.connect','socket.getaddrinfo'): raise RuntimeError(event)
sys.addaudithook(guard)
assert len(os.sched_getaffinity(0))<=2 and os.environ['CUDA_VISIBLE_DEVICES']==''
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    assert os.environ[name]=='1'
import math,torch,random,json,re,gzip,hashlib,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from torch import nn
from torch.nn import functional as F
def threadpool_info():
    assert len(os.listdir('/proc/self/task'))==1
    return [dict(num_threads=1,backend_status=torch.__config__.parallel_info())]
T,D,H,K,A,I,R,STEPS=128,128,4,2,32,352,16,152
norm=lambda x:F.rms_norm(x,(x.shape[-1],),eps=1e-6)
param=lambda *s:nn.Parameter(torch.zeros(*s))
def lin(a,b):return nn.Linear(a,b,bias=False)
def shifts(x):return torch.stack([F.pad(x,(0,0,i,0))[:x.shape[0]] for i in range(4)],1)
def mix(x,bank,read):
    s=torch.stack(bank+[norm(x)],1); return ((s@read.T/D**.5).softmax(1).transpose(1,2)@s).unbind(1)
def clip(x):return x*(2*math.sqrt(x.shape[-1])/x.norm(dim=-1,keepdim=True).clamp_min(1e-6)).clamp_max(1.)
class Layer(nn.Module):
    def __init__(self,i,canon):
        super().__init__(); self.i=i; self.full=i%6==5; n=3 if self.full else 1
        self.read=param(n,D) if i else None; self.n=nn.Parameter(torch.ones(n,D));self.mread=param(1,D);self.mn=nn.Parameter(torch.ones(D)); self.q=lin(D,D);self.k=lin(D,K*A);self.v=lin(D,K*A);self.rel=lin(D,H*R);self.bias=lin(R,16);self.sink=lin(D,H);self.g=lin(D,D);self.o=lin(D,D);self.gu=lin(D,I*2);self.down=lin(I,D);self.scaleq=nn.Parameter(torch.ones(H,A));self.scaler=nn.Parameter(torch.ones(H,R));self.kvconv=nn.Parameter(torch.zeros(2,4,K*A) if self.full else torch.randn(2,4,K*A)*.02);self.post=nn.Parameter(torch.randn(2,4,D)*.02)
        if self.full:self.dyn=nn.ModuleList([lin(D,K*4) for _ in range(2)])
        self.canon=param(4,D) if canon and self.full else None
    def forward(self,x,bank,lag,scale):
        h=(x,) if self.read is None else mix(x,bank,self.read); h=[norm(z)*w for z,w in zip(h,self.n)];a,b,c=h if self.full else h*3
        q=self.q(a)
        if self.canon is not None:q=q+(shifts(q)*self.canon).sum(1)
        q=clip(q.view(-1,H,A)*self.scaleq);rel=clip(self.rel(a).view(-1,H,R)*self.scaler)
        if self.full:q=q*scale;rel=rel*scale
        kv=[]
        for j,(z,u) in enumerate([(self.k(b),b),(self.v(c),c)]):
            w=self.kvconv[j]; denom=5**.5
            if self.full:w=w+self.dyn[j](u).view(-1,K,4).transpose(1,2).repeat_interleave(A,-1);denom=3.
            z=((z+(shifts(z)*w).sum(1))/denom).view(-1,K,A);kv.append((norm(z) if j else clip(z)).repeat_interleave(2,1).transpose(0,1))
        k,v=kv; logits=q.transpose(0,1)@k.transpose(1,2)/A**.5; r=self.bias(rel).transpose(0,1);logits=logits+r.gather(2,lag.clamp(0,15).expand(H,-1,-1))*(lag>=0)*(lag<16); invalid=(lag<0) if self.full else ((lag<0)|(lag>=16)); logits=logits.masked_fill(invalid,-torch.inf);p=torch.cat([logits,self.sink(a).T.unsqueeze(-1)],-1).softmax(-1)[...,:-1];y=self.o((p@v).transpose(0,1).reshape(-1,D)*self.g(a).sigmoid());y=(y+(shifts(y)*self.post[0]).sum(1))/5**.5
        if self.i%6==0:bank.append(norm(x));x=y
        else:x=x+y
        h=norm(mix(x,bank,self.mread)[0])*self.mn;g,u=self.gu(h).chunk(2,-1);m=self.down(4*(g/4).tanh()*g.sigmoid()*25*(u/25).tanh());return x+(m+(shifts(m)*self.post[1]).sum(1))/5**.5
class Net(nn.Module):
    def __init__(self,canon):
        super().__init__();self.emb=nn.Embedding(256,D);self.en=nn.Parameter(torch.ones(D));self.blocks=nn.ModuleList([Layer(i,canon) for i in range(18)]);self.rd=param(1,D);self.n=nn.Parameter(torch.ones(D));self.out=lin(D,256)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m,(nn.Linear,nn.Embedding)):
                    nn.init.trunc_normal_(m.weight,a=-3,b=3);m.weight.div_(D if m is self.emb else m.weight.shape[1]**.5)
    def forward(self,ids):
        x=norm(self.emb(ids))*self.en;t=torch.arange(len(ids));lag=t[:,None]-t;scale=(1+.1*((1+t)/32).clamp_min(1).log()).view(-1,1,1);bank=[]
        for l in self.blocks:x=l(x,bank,lag,scale)
        return self.out(norm(mix(x,bank,self.rd)[0])*self.n)
def windows(ds):
    rng=random.Random(ds);by={}; decoder=json.JSONDecoder(); assist=re.compile(r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)<\|eot_id\|>',re.S);call=re.compile(r'<tool_call>\s*(\{.*?)\s*</tool_call>',re.S)
    with gzip.open(source,'rt') as f:
        for idx,line in enumerate(f):
            if idx>=384:break
            row=json.loads(line);text=row['text'];repo=row['repo_key']; wins=[]
            for turn in assist.finditer(text):
                for m in call.finditer(turn[1]):
                    s=m[1];key=re.search(r'"arguments"\s*:\s*',s)
                    if key is None:continue
                    try:
                        obj=json.loads(s);v,n=decoder.raw_decode(s[key.end():]);assert 'arguments' in obj and v==obj['arguments']
                    except (ValueError,AssertionError):continue
                    at=turn.start(1)+m.start(1)+key.end();arg=s[key.end():key.end()+n].encode();ctx=text[max(0,at-T):at].encode();tail=text[at+n:at+n+T+1].encode(); center=rng.randrange(len(arg));start=len(ctx)+center-rng.randrange(32,97);raw=(ctx+arg+tail)[start:start+T+1];mask=bytes(int(len(ctx)<=start+i<len(ctx)+len(arg)) for i in range(1,T+1));
                    if start>=0 and len(raw)==T+1 and sum(mask):wins.append((raw,mask))
            if wins:by.setdefault(repo,[]).extend(rng.sample(wins,min(6,len(wins))))
    repos=sorted(by);rng.shuffle(repos);test=repos[:48];train=repos[48:];assert len(train)>50 and not set(test)&set(train)
    return ([rng.choice(by[rng.choice(train)]) for _ in range(STEPS)], [w for r in test for w in rng.sample(by[r],min(2,len(by[r])))],train,test)
def worker(ds):
    cpu=0 if ds==101 else 1;os.sched_setaffinity(0,{cpu});torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True); seed={101:11,202:22}[ds];train,test,tr,te=windows(ds)
    def tensor(w):return [(torch.tensor(list(raw)),torch.tensor(list(mask),dtype=torch.bool)) for raw,mask in w]
    batches=tensor(train);panel=tensor(test);results=[];initial=None
    for canon in [False,True]:
        torch.manual_seed(seed);net=Net(canon);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01); start=time.monotonic();cs=[l.canon for l in net.blocks if l.canon is not None];shared=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for k,p in net.named_parameters() if not k.endswith('.canon'))).hexdigest();losses=[]
        for t,(raw,mask) in enumerate(batches):
            opt.zero_grad(set_to_none=True);out=net(raw[:-1]);
            if t==0:
                if not canon:initial=out.detach().clone()
                else:assert torch.equal(initial,out) and shared==results[0]['shared_sha']
            loss=F.cross_entropy(out,raw[1:],reduction='none');loss=(loss*(1+3*mask)).sum()/(1+3*mask).sum();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.param_groups[0]['lr']=.001*min(1,(t+1)/12)*min(1,max(.015,(STEPS-t)/(STEPS*.25)));opt.step();losses.append(loss.item())
        sec=time.monotonic()-start;bits=0.;n=0
        with torch.no_grad():
            for raw,mask in panel:
                bits+=F.cross_entropy(net(raw[:-1])[mask],raw[1:][mask],reduction='none').double().sum().item()/math.log(2);n+=mask.sum().item()
        result=dict(canon=canon,params=sum(p.numel() for p in net.parameters()),shared_sha=shared,loss_first=losses[0],loss_last=losses[-1],bits=bits,bytes=n,bpb=bits/n,seconds_train=sec,lag_max=[p[1:].abs().max().item() for p in cs]);results.append(result);print(ds,result,flush=True)
    pools=threadpool_info();assert all(p['num_threads']==1 for p in pools);assert all(v>0 for v in results[1]['lag_max'])
    return dict(ds=ds,init_seed=seed,train_repo_pool=tr,panel_repos=te,train_windows=len(batches),panel_windows=len(panel),train_sha=hashlib.sha256(b''.join(x+y for x,y in train)).hexdigest(),panel_sha=hashlib.sha256(b''.join(x+y for x,y in test)).hexdigest(),cpu=list(os.sched_getaffinity(0)),threadpools=pools,intra=torch.get_num_threads(),interop=torch.get_num_interop_threads(),source=sorted(opened),results=results)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool: runs=list(pool.map(worker,[101,202]))
    (root/'results.json').write_text(json.dumps(dict(runs=runs,version=torch.__version__,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
