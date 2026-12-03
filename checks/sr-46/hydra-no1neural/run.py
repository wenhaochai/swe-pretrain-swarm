"""Matched, train-only histogram readouts; invoke with pinned CPU and python -IB."""
import collections
import hashlib
import json
from pathlib import Path

ORDERS = (1, 2, 4, 8)

def hist_rows(inputs, targets, eos, orders):
    """Yield (neural coefficient, empirical target component, cap flag)."""
    seen = {}
    tail = ()
    for x, target in zip(map(int, inputs), map(int, targets), strict=True):
        if x == eos:
            seen.clear()
            tail = ()
            yield 1., 0., False
            continue
        for k in orders:
            if len(tail) >= k:
                key = tail[-k:]
                if key not in seen:
                    seen[key] = [0, collections.Counter()]
                entry = seen[key]
                entry[0] += 1
                entry[1][x] += 1
        tail = (tail + (x,))[-8:]
        empirical, denom_product = 0., 1
        for k in orders:
            entry = seen.get(tail[-k:]) if len(tail) >= k else None
            den, hit = (entry[0], entry[1][target]) if entry else (0, 0)
            empirical = (hit + 4 * empirical) / (den + 4)
            denom_product *= den + 4
        numerator = 4**len(orders)
        yield numerator / denom_product, empirical, denom_product > 5*numerator


def hist_probs(p, A, B, active):
    uncapped = A*p + B
    capped = uncapped.clone()
    capped[active] = .2*p[active] + (.8/(1-A[active]))*B[active]
    return uncapped, capped

prior = Path('/workspace/hydra-conflictconfirm46')
harness = (prior/'run.py').read_bytes()
assert hashlib.sha256(harness).hexdigest()=='a7f18566b64387cbdd78e791177fc36b347191b8e8a13e357ba6f7f3a6a71941'
# Reuse selection, tokenizer, fit data, RNG schedule, optimizer and thread guards verbatim.
exec(harness.decode().split(';arms=[\'raw\'')[0]); ref_path=Path('/workspace/hydra-histneural46')/f'{seed}.json'
ref=json.loads(pinned(ref_path,{46211:'371911f176acbc1392f51707d8c6729a8f0828165c2222e0bc8812b0f631accb',46212:'b1b8da0d1a8d2d9f08cc4aafcd065b66bf9996c538f1c37c0adeddedd737fcc8'}[seed]))
assert s.selection==ref['selection']
panel=s.fresh_panel
counts=dict(arg_bytes=[nb for _,_,nb in panel],arg_targets=[int(mask[1:].sum()) for _,mask,_ in panel],other_targets=[int(((~mask[1:])&(seq[1:]!=eos)).sum()) for seq,mask,_ in panel]);assert counts==ref['denominators']
for key in ('per_repo_bytes','per_repo_targets'):r.pop(key)
arms=('cap80','no1_cap80')
r.update(seed=seed,seeds=[seed],cpu=cpu,steps=256,arms=arms,history_sha=sha(ref_path),selection=s.selection,denominators=counts)
print(seed,'starting training',flush=True)
@torch.inference_mode()
def score():
    sums={a:{'arg_bits':[],'other_bits':[]} for a in arms}
    stats={k:{'arg_bits':[],'other_bits':[]} for k in ('changed_p','changed_p_gt_1em12','hist_full','hist_no1','cap_full','cap_no1','cap_full_only','cap_no1_only')}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None];target=xi[0,1:];am=torch.from_numpy(mask[1:]);om=(~am)&(target!=eos)
        nll=F.cross_entropy(logits(m,xi[:,:-1]).transpose(1,2),target[None],reduction='none')[0].double()
        p=(-nll).exp(); probs=[]; caps=[]; histories=[]
        for orders in (ORDERS,(2,4,8)):
            A,B,cap=zip(*hist_rows(seq[:-1],seq[1:],eos,orders))
            A=torch.tensor(A,dtype=torch.float64);B=torch.tensor(B,dtype=torch.float64);cap=torch.tensor(cap)
            _,c=hist_probs(p,A,B,cap); assert ((c>0)&(c<=1+1e-15)).all()
            probs.append(c);caps.append(cap);histories.append(A<1)
        f,n=probs; cf,cn=caps; assert not (cn&~cf).any()
        obs=(f!=n,(f-n).abs()>1e-12,*histories,cf,cn,cf&~cn,cn&~cf)
        for key,sel in [('arg_bits',am),('other_bits',om)]:
            for a,c in zip(arms,probs): sums[a][key].append(float((-c.log()/math.log(2))[sel].sum()))
            for name,flag in zip(stats,obs,strict=True):stats[name][key].append(int(flag[sel].sum()))
    return sums,stats
loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval();age=str(step);z,act=score()
    assert z['cap80']==ref['runs'][age]['cap80'] and act['cap_full']==ref['cap_activated']
    r.setdefault('stats',{})[age]=act
    r['runs'][age]=z;save();print(seed,age,'cap80 exact',flush=True)
''');assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
