# Independent scoring/timing without any full pointer distribution requests.
import hashlib
from pathlib import Path
import sys
pilot=Path(__file__).with_name('pilot.py'); b=pilot.read_bytes(); assert hashlib.sha256(b).hexdigest()=='0955e527818383256bffd6e5abfbc2b86eb4f149e2fcb8bb38511f1a723c091c'; exec(compile(b.split(b'# Metadata-only overlap')[0],str(pilot),'exec'))
@torch.inference_mode()
def audit():
    texts=load(177,192,'fresh'); seconds=np.zeros(4); cost=np.zeros(4); n=0; nb=0; nw=0; expected=np.array(json.loads(next(t for t in Path(__file__).with_name('seed17.log').read_text().splitlines() if t.startswith('RESULT '))[7:])['rows']); rng=np.random.default_rng(51176)
    for i,t in enumerate(texts):
        session=np.zeros(4)
        for x,p,y in samples(t):
            lm,st=prep(x,p); n+=len(y); nw+=1; nb+=int(tok.pb_lens[y.numpy()].sum());
            for arm in rng.permutation(4):
                gd,rd=arms[arm]; before=time.perf_counter()
                if arm==0: out=head(x,p,lm,st,y)[0]
                else:
                    obs=Observe()
                    def shift(mod,inp,v):
                        delta=gd
                        if rd:
                            # Source-sized scratch, never a vocabulary-sized vote buffer.
                            uniq,idx=torch.unique(st[4][0],return_inverse=True); w=obs.w; votes=w.new_zeros(len(y),len(uniq)).scatter_add_(1,idx.expand_as(w),w); high=(votes.amax(1)-w.amax(1)>=.10); delta=gd+rd*high[:,None]
                        return torch.cat((v[:,:1],v[:,1:]+delta),1)
                    hook=head.mix.register_forward_hook(shift)
                    try:
                        if rd:
                            with obs: out=head(x,p,lm,st,y)[0]
                        else: out=head(x,p,lm,st,y)[0]
                    finally: hook.remove()
                seconds[arm]+=time.perf_counter()-before; session[arm]+=out.double().sum().item()
        assert np.max(np.abs(session-expected[i,6:]))<.0002; cost+=session
    print('target-only pointer-forward seconds (prepared states; native / global / conditional / nested)',seconds.tolist(),'NLL',cost.tolist(),'eval windows,args,bytes',nw,n,nb,'full-session NLL max tolerance 0.0002'); assert fp==fingerprint()
audit(); print('total',time.monotonic()-start)
