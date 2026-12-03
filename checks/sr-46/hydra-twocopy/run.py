"""Train-only short-window two-witness diagnostic. Requires -IB and a pinned CPU."""
import hashlib
from pathlib import Path

parent = Path('/workspace/hydra-conflictconfirm46')
source = (parent / 'run.py').read_bytes()
assert hashlib.sha256(source).hexdigest() == 'a7f18566b64387cbdd78e791177fc36b347191b8e8a13e357ba6f7f3a6a71941'
# Reuse the verified source through selection, deterministic scratch initialization,
# optimizer, schedule and denominators. Replace only its scoring and loop epilogue.
exec(compile(source.decode().split('@torch.inference_mode()')[0], str(parent/'run.py'), 'exec'))
prior_digest = {46211:'993dd95ddd908eb5e1dcb0a5815a8da6a874dc7e77ba81a63d80aa65fb5e3c14',
                46212:'c9357cd555e5f9264a2d790513c03cfe0120efb16635710e6266b9b8aa72009d'}[seed]
prior = json.loads(pinned(parent/f'{seed}.json', prior_digest))
for key in ('selection','denominators'):
    assert r[key] == prior[key]
r.pop('controls'); r.update(arms=['conflict_only','two_copy'], fresh_history_sha=prior_digest,
                             conflict_weights=[.8,.1,.1])

def witnesses(row, eos):
    """Most recent two observations of the selected suffix, even when equal."""
    from collections import deque
    seen={}; history=deque(maxlen=8)
    for x in map(int,row):
        if x==eos:
            history.clear(); seen.clear(); yield -1,-1,0; continue
        tail=tuple(history)
        for n in (2,4,8):
            if len(tail)>=n: seen.setdefault(tail[-n:],deque(maxlen=2)).append(x)
        history.append(x); tail=tuple(history)
        for n in (8,4,2):
            if len(tail)>=n and (obs:=seen.get(tail[-n:])):
                yield obs[-1],obs[-2] if len(obs)==2 else -1,n; break
        else: yield -1,-1,0

@torch.inference_mode()
def score(panel):
    sums={a:{k:[] for k in ('arg_bits','other_bits')} for a in r['arms']}; detail={}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None]; target=xi[0,1:]; am=torch.from_numpy(mask[1:]); om=(~am)&(target!=eos)
        nll=F.cross_entropy(logits(m,xi[:,:-1]).transpose(1,2),target[None],reduction='none')[0].double()
        last,older,order=torch.tensor(list(witnesses(seq[:-1],eos))).T
        conf=torch.where(last<0,0,torch.where(older<0,1,torch.where(last==older,2,3)))
        assert torch.equal(torch.stack((last,order,conf),1),torch.tensor(list(choices(seq[:-1],eos))))
        active=last>=0; conflict=conf==3; lh=last==target; oh=older==target
        # Same log-space evaluation and rounding as the historical baseline.
        def fixed(w):
            lb=-nll+math.log(1-w)
            return torch.where(active,-torch.where(lh,torch.logaddexp(lb,torch.full_like(lb,math.log(w))),lb),nll)
        baseline=torch.where(conflict,fixed(.2),fixed(.8))/math.log(2)
        lb=-nll+math.log(.8)
        split=-torch.where(lh|oh,torch.logaddexp(lb,torch.full_like(lb,math.log(.1))),lb)/math.log(2)
        both=torch.where(conflict,split,baseline); diff=both-baseline
        assert not (conflict&lh&oh).any() and (diff[~conflict]==0).all()
        for k,sel in [('arg_bits',am),('other_bits',om)]:
            for a,v in zip(r['arms'],(baseline,both)): sums[a][k].append(float(v[sel].sum()))
            for group,rows in [('older_only',oh),('latest_only',lh),('neither',~(oh|lh))]:
                d=diff[sel&conflict&rows]; cell=detail.setdefault(k,{}).setdefault(group,{'rows':0,'delta_bits':0.})
                if group=='neither': assert (d==0).all()
                elif group=='older_only': assert (d<0).all()
                else: assert ((d>0)&(d<=1+1e-12)).all()
                cell['rows']+=d.numel(); cell['delta_bits']+=float(d.sum())
    return sums,detail

# The inherited loop trains once per seed and continues at the intermediate age.
loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval(); age=str(step); sums,detail=score(s.fresh_panel)
    assert sums['conflict_only']==prior['runs'][age]['conflict_only']
    r['runs'][age]=sums; r['groups'][age]=detail; save()
    print(seed,age,'64 exact historical fresh conflict-only sums',flush=True)
''')
assert not s._DEV_EVENTS; r['seconds']=time.monotonic()-t0; save()
