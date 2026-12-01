"""Bound edit programs and a monotone alignment cache over the old argument.
All candidate and row decisions in sequence() are made online. The same parser
also extracts training pairs, with no lookahead in the token-aligned spans.
"""
import collections
import json
import math
import os
import re
import time
import numpy as np
import torch

FIELD = re.compile(rb'"(old_str|new_str)"\s*:\s*"$')
NEF = 12
K = 8


class EditStream:
    def __init__(self, tok):
        self.tok = tok
        self.open = tok.token_to_id('<tool_call>')
        self.close = [x for s in ('</tool_call>', '<|eot_id|>', '<|start_header_id|>') if (x:=tok.token_to_id(s)) is not None]
        self.pb = tok.pb
        self.possible = {i for i,b in enumerate(tok.pb) if b.endswith(b'"')}
        self.quoting = {i for i,b in enumerate(tok.pb) if b'"' in b or b'\\' in b}

    def runs(self, x):
        if self.open is None: return
        starts = np.flatnonzero(x==self.open)
        closes = np.flatnonzero(np.isin(x, self.close+[self.open]))
        for a in starts:
            j = closes.searchsorted(a+1); b = int(closes[j]) if j<len(closes) else len(x)
            yield int(a), b

    def events(self, x):
        """Emit ('start',row,old) at new field opener, ('token',row,tid) inside it,
        and ('pair',row,(old,new)) after its closing. Never uses events at later rows
        to decide whether the current field should have any candidate output."""
        for a,b in self.runs(x):
            old, fld, buf, esc, tail = None, None, [], False, b''
            for p in range(a,b):
                tid = int(x[p]); by = self.pb[tid]
                tail = (tail+by)[-40:]
                if fld is not None:
                    done = False
                    if esc or tid in self.quoting:
                        for c in by:
                            if esc: esc=False
                            elif c == 92: esc=True
                            elif c == 34: done=True; break
                    if done:
                        if fld == 'old': old = tuple(buf)
                        elif old is not None: yield 'pair',p,(old,tuple(buf))
                        fld, buf, esc = None, [], False
                    else:
                        buf.append(tid)
                        if fld=='new' and old is not None: yield 'token',p,tid
                if fld is None and tid in self.possible and (m:=FIELD.search(tail)) is not None:
                    # An escaped literal key in a code string is not a JSON key.
                    if m.start() and tail[m.start()-1]==92: continue
                    fld = 'old' if m[1]==b'old_str' else 'new'
                    buf, esc = [], False
                    if fld=='old': old=None
                    elif old is not None and len(old): yield 'start',p,old


def canonical(tok,counts):
    v = len(counts); lut=np.arange(v,dtype='i4'); mark=np.argsort(-counts)[:max(64,v//32)]; keep=set(mark.tolist())
    for i,b in enumerate(tok.pb):
        w=b.strip(b' \t'); atom=w.lower().isalnum() or (w and all(ch in b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for ch in w))
        if i not in keep and w and atom:
            lut[i]=v+ (b!=w)*4 + (2 if w.isdigit() else (1 if w[:1].isupper() else 0))
    return lut


def mine(toks,cats,offs,holdout,repos,ctok,seed,out):
    import edit_rules
    ts=time.monotonic(); stream=EditStream(ctok); rng=np.random.default_rng(seed+19192); order=rng.permutation(len(offs)); counts=np.zeros(len(ctok.pb),'int64'); read=0
    for d in order:
        if int(d) in holdout: continue
        lo,hi=offs[d]; v=toks[lo:hi]; c=cats[lo:hi]; y=v[(c==6)|(c==7)]
        counts+=np.bincount(y,minlength=len(counts));read+=len(y)
        if read>=1_000_000:break
    canon=canonical(ctok,counts);np.save(os.path.join(out,'edit_class.npy'),canon)
    miner=edit_rules.RuleMiner(canon); pairs=0
    for d in order:
        if int(d) in holdout:continue
        lo,hi=offs[d]
        for event,_,value in stream.events(toks[lo:hi]):
            if event=='pair' and 0<len(value[0])<=768 and 0<len(value[1])<=1024:
                miner.add(*value,int(repos[d]));pairs+=1
        if pairs>=32_000 or time.monotonic()-ts>75:break
    miner.finish(os.path.join(out,'edit_rules.json')); print(f'[edit] learned from {pairs} old/new field pairs, {time.monotonic()-ts:.1f}s',flush=True)


class Alignment:
    def __init__(self,old,book):
        self.old=old; self.ops=collections.defaultdict(list);self.index=collections.defaultdict(list)
        for i in range(len(old)):
            for k in (1,2,4,8):
                if i+1>=k: self.index[old[i+1-k:i+1]].append(i+1)
        if len(old)<=2048:
            for lo,hi,rep,w in book.proposals(old):self.ops[lo].append((hi,tuple(rep),w))
        for i,x in self.ops.items():
            x.sort(key=lambda a:-a[2]);self.ops[i]=x[:12]
        self.beam={0:0.}; self.active=[]; self.tail=();self.anchor=0;self.n=0

    def group(self,pairs):
        count=collections.Counter()
        for t,w in pairs:
            if w>0:count[t]+=w
        vals=count.most_common(K); mass=sum(v for t,v in vals); ids=[t for t,v in vals];ws=[v/mass for t,v in vals];
        return ids+[0]*(K-len(ids)),ws+[0.]*(K-len(ws))

    def candidates(self):
        old=self.old; copy=[];spawn=[]
        for i,s in self.beam.items():
            if i<len(old):copy.append((old[i],math.exp(s)))
            for end,seq,support in self.ops.get(i,()):
                if seq:spawn.append((seq,0,end,s+math.log1p(support)*.6-2.5))
                elif end<len(old):spawn.append(((old[end],),0,end+1,s+math.log1p(support)*.6-2.5))
        self.live=sorted(self.active+spawn,key=lambda a:-a[3])[:32]
        ci,cw=self.group(copy); ri,rw=self.group([(seq[j], math.exp(min(10.,s))) for seq,j,_,s in self.live]);
        if not copy and not self.live:return None
        return (ci,ri),(cw,rw),(math.log1p(len(old))/8,math.log1p(self.anchor)/3,min(1,self.n/64),len(self.beam)/8,len(self.live)/32,max(cw),max(rw),bool(self.active))

    def step(self,t):
        old=self.old; beam={}; act=[]
        def add(i,s):beam[i]=max(beam.get(i,-100.),s)
        for i,s in self.beam.items():
            if i<len(old) and old[i]==t:add(i+1,s+.75)
        for seq,j,end,s in self.live:
            if seq[j]==t:
                if j+1<len(seq):act.append((seq,j+1,end,s+.25))
                else:add(end,s+.25)
        self.tail=(self.tail+(t,))[-8:];self.n+=1;self.anchor=0
        for k in (8,4,2,1):
            if len(self.tail)<k:continue
            positions=self.index.get(self.tail[-k:],());
            if not positions:continue
            self.anchor=k
            prior=max(self.beam,key=self.beam.get) if self.beam else min(self.n,len(old));mid=np.searchsorted(positions,prior); nearby=positions[max(0,mid-4):mid+4]
            for p in nearby:add(p,-2.5+.40*math.log(k)-.30*math.log1p(abs(p-prior-1)))
            break
        self.beam=dict(sorted(beam.items(),key=lambda a:-a[1])[:8]);self.active=sorted(act,key=lambda a:-a[3])[:12]
        norm=max([s for s in self.beam.values()]+[a[3] for a in self.active]+[-10.]); self.beam={p:s-norm for p,s in self.beam.items()};self.active=[(x,j,e,s-norm) for x,j,e,s in self.active]


class Expert:
    def __init__(self,out,tok):
        import edit_rules
        self.stream=EditStream(tok);self.book=edit_rules.RuleBook(os.path.join(out,'edit_rules.json'),np.load(os.path.join(out,'edit_class.npy')))

    def pack(self,x):
        rows,ids,ws,fs=[],[],[],[]; model=None
        for event,p,val in self.stream.events(x):
            if event=='start':model=Alignment(val,self.book) if len(val)<=4096 else None
            elif event=='pair':model=None
            elif model is not None:model.step(val)
            if model is None:continue
            cs=model.candidates()
            if cs is not None:
                ii,ww,ff=cs;rows.append(p);ids.append(ii);ws.append(ww);fs.append(ff)
        return tuple(np.asarray(z) for z in (rows,ids,ws,fs))

    def chunks(self,x,logits):
        cols=self.pack(x); dev=logits.device
        for i in range(0,len(cols[0]),256):
            r,c,w,f=[torch.as_tensor(col[i:i+256],device=dev) for col in cols];w=w.float();f=f.float();l=logits[r];z=l.logsumexp(-1);p=(l.gather(1,c.flatten(1))-z[:,None]).exp().view_as(w)
            features=torch.cat([f,(p*w).sum(-1), (p*(w>0)).amax(-1)],1)
            yield r,c,w,z,features,l

    def apply(self,x,logits,params):
        for r,c,w,z,f,l in self.chunks(x,logits):
            mix=mixgate(f,params,w.sum(-1)>0);extra=torch.zeros_like(l)
            for j in range(2):extra.scatter_add_(1,c[:,j],w[:,j]*(mix[:,j+1]/mix[:,0])[:,None]);
            logits[r]=torch.logaddexp(l,extra.log()+z[:,None]);
        return logits


def mixgate(f,pars,enabled):
    u,b,v,c=pars; lg=(torch.tanh(f@u+b)@v+c).clamp(-12,6);return torch.cat([torch.zeros_like(f[:,:1]),lg.masked_fill(~enabled,-100.)],1).softmax(1)


def fit_gate(data,device):
    a=torch.as_tensor(data,device=device);g=torch.Generator(device=device).manual_seed(296);pars=[x.requires_grad_() for x in (torch.randn(NEF,16,generator=g,device=device)*.25,torch.zeros(16,device=device),torch.zeros(16,2,device=device),torch.full((2,),-2.,device=device))];opt=torch.optim.AdamW(pars,lr=.025,weight_decay=.05)
    for _ in range(420):
        batch=a[torch.randint(len(a),(min(len(a),1024),),generator=g,device=device)];f,e,p=batch[:,:NEF],batch[:,NEF:NEF+2]>0,batch[:,NEF+2:];mix=mixgate(f,pars,e);loss=-(mix*p).sum(1).clamp_min(1e-30).log().mean();opt.zero_grad();loss.backward();opt.step()
    return [x.detach() for x in pars]
