"""Local CPU falsification; timeout 290s python -I -B /workspace/weighted-prior46/test_prior.py
Only aggregate scores are saved; weights, source text and token vocabulary stay in RAM.
"""
import copy, hashlib, json, math, os, runpy, sys, time
from pathlib import Path

start = time.monotonic()
HERE = Path(__file__).resolve().parent
REF = Path('/workspace/extra-fixedtoken46/compare.py')
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sys.flags.isolated and not sys.flags.optimize
assert sha(REF.read_bytes()) == '411b8dc7cdf70b867c35ec0255a2956fd700e4bb22c5a10ec67282077e446816'

def main_only(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to('/data') and p != Path('/data/train/sessions.jsonl.gz'):
            raise RuntimeError('only main training sessions may be opened')
sys.addaudithook(main_only)
c = runpy.run_path(str(REF)); np, torch, F = (c[k] for k in ('np','torch','F'))
T, STEPS, SEED, COEFF = 128, 96, 4601, 0.5
assert c['T']==T and c['STEPS']==STEPS and len(os.sched_getaffinity(0))==torch.get_num_threads()==1

def panel():
    prefix=[]; old_repos=set(); old_text=set(); er=set(); eh=set(); test=[]
    for i,(k,h,t) in enumerate(c['read'](c['ROOT'],16000)):
        if i < 2048:
            old_repos.add(k); old_text.add(h)
            if i < 112: prefix.append((k,h,t))
        elif k and c['held'](k) and k not in old_repos and h not in old_text and k not in er and h not in eh:
            test.append((k,h,t)); er.add(k); eh.add(h)
            if len(test)==12: break
    assert len(test)==len(er)==len(eh)==12 and not er & old_repos and not eh & old_text
    seen={h for k,h,t in prefix if k and c['held'](k)}; fit=[]
    for k,h,t in prefix:
        if k and not c['held'](k) and h not in seen: fit.append((k,h,t)); seen.add(h)
    assert sha(''.join(h for k,h,t in fit).encode())=='ffd5d8440e820c9af35a3e286443654ca19f0a5ee13b84f34d324344b6cbfe37'
    return fit,test,i+1

def mask(text,ends):
    args=c['tool_args_spans'](text,c['calls'](text)); b=np.zeros(len(text.encode()),bool); byte=last=0
    for a,z in args:
        assert last<=a<z<=len(text)
        byte+=len(text[last:a].encode()); n=len(text[a:z].encode()); b[byte:byte+n]=True; byte+=n; last=z
    size=c['span_bytes'](text,args); assert b.sum()==size and ends[-1]==len(b)
    return b[ends-1],size

def run():
    fit,test,rows_read=panel(); vocab=c['vocabulary'](fit); V=257+len(vocab)
    vh=sha(b''.join(bytes([len(p)])+p for p in vocab)); assert vh=='9dfd76664f4b618441f3e3648ce8637a3616e9c9429ce2543757ed32770d53c9'
    doc=[]; allc=np.zeros(V,np.int64); argc=allc.copy(); fitbytes=0
    for _,_,text in fit:
        ids,ends=c['encode'](text,vocab); m,n=mask(text,ends); doc.append((ids,m)); fitbytes+=n
        allc+=np.bincount(ids,minlength=V); argc+=np.bincount(ids[m],minlength=V)
    assert np.all(argc<=allc) and 0<argc.sum()<allc.sum()==12517766
    logp=lambda a:np.log((a+1)/(a.sum()+V)); bias=torch.tensor(logp(argc)-logp(allc),dtype=torch.float32)
    rng=np.random.default_rng(SEED); bs=[]; ms=[]
    for _ in range(STEPS):
        batch=[]; masks=[]
        for _ in range(4):
            ids,m=doc[rng.integers(len(doc))]; j=rng.integers(len(ids)-T)
            batch.append(ids[j:j+T+1]); masks.append(m[j+1:j+T+1])
        bs.append(batch); ms.append(masks)
    b=torch.from_numpy(np.array(bs,dtype=np.int64)); m=torch.from_numpy(np.array(ms)); lens=np.ones(V,np.int64)
    for p,i in vocab.items(): lens[i]=len(p)
    assert 0<m.sum()<m.numel() and lens[b[:,:,1:].numpy()].sum()==66167
    x,y,den=c['evaldata'](test,vocab); assert den['arg_bytes']>0 and den['arg_tokens']>0
    torch.manual_seed(SEED); init=c['Model'](V); pairs={}
    for name,scale in [('CE',1),('arg4',4)]:
        model=copy.deepcopy(init); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        for batch,bm in zip(b,m):
            opt.zero_grad(); z=model(batch[:,:-1]); loss=F.cross_entropy(z.flatten(0,1),batch[:,1:].reshape(-1),reduction='none')
            w=1+(scale-1)*bm.flatten().float(); ((w*loss).sum()/w.sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        model.eval(); bits=[0.,0.]; scored=0
        with torch.inference_mode():
            for xx,yy in zip(x.split(16),y.split(16)):
                z=model(xx); valid=yy!=-100; scored+=int(valid.sum())
                for j,zz in enumerate((z,z+COEFF*bias)):
                    bits[j]+=F.cross_entropy(zz[valid],yy[valid],reduction='none').double().sum().item()/math.log(2)
        assert scored==den['arg_tokens']; base,shift=(v/den['arg_bytes'] for v in bits)
        pairs[name]=dict(baseline_bits=bits[0],shift_bits=bits[1],baseline_bpb=base,shift_bpb=shift,delta_bpb=shift-base)
    report=dict(seed=SEED,steps=STEPS,context=T,batch_size=4,train_targets=m.numel(),train_arg_targets=int(m.sum()),train_target_bytes=66167,
                rows_read=rows_read,excluded_prefix=2048,fit_rows=len(fit),fit_repos=len({k for k,h,t in fit}),fit_tokens=int(allc.sum()),fit_arg_tokens=int(argc.sum()),fit_arg_bytes=fitbytes,test_repos=len(test),
                test_denominator=den,vocab_size=V,params=sum(p.numel() for p in init.parameters()),coefficient=COEFF,smoothing=1,arms=pairs,
                delta_arg4_minus_CE=pairs['arg4']['delta_bpb']-pairs['CE']['delta_bpb'],seconds=time.monotonic()-start,
                torch=torch.__version__,numpy=np.__version__,script_sha256=sha(Path(__file__).read_bytes()),reference_sha256=sha(REF.read_bytes()),judge_sha256={n:sha((Path('/task/nanotb')/n).read_bytes()) for n in ('score.py','bpb.py')})
    with (HERE/'aggregate.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': run()
