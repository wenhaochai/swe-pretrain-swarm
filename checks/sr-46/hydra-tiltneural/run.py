"""Fixed cap80 odds tilt on the historical fresh-panel scratch trajectories."""
import collections
import hashlib
import math
import sys
from pathlib import Path

ORDERS = (1, 2, 4, 8)


def sparse_rows(inputs, eos):
    """Yield post-cap (A, B) for each visible input. No target argument or shared state."""
    seen, tail = {}, ()
    for x in map(int, inputs):
        if x == eos:
            seen.clear()
            tail = ()
            yield 1., {}
            continue
        for k in ORDERS:
            if k <= len(tail):
                key = tail[-k:]
                if key not in seen:
                    seen[key] = collections.Counter()
                seen[key][x] += 1
        tail = (tail + (x,))[-8:]
        B, product = {}, 1
        for k in ORDERS:
            if k > len(tail) or tail[-k:] not in seen:
                product *= 4
                continue
            h = seen[tail[-k:]]
            den = 4 + sum(h.values())
            product *= den
            B = {t: (h[t]+4*B.get(t, 0.))/den for t in B.keys() | h.keys()}
        A = 256 / product
        if product > 1280:
            B = {t: (.8/(1-A))*b for t,b in B.items()}
            A = .2
        yield A, B


def tilt_terms(p, target, rows):
    """Return log normalization cost and log target bonus, from full normalized rows."""
    cost, bonus = np.empty(len(p)), np.empty(len(p))
    for j,(pj,y,(A,B)) in enumerate(zip(p, target, rows, strict=True)):
        R = {t:b/A for t,b in B.items()}
        assert .2 <= A <= 1 and abs(math.fsum(B.values()) + A - 1) < 2e-14
        assert math.fsum(R.values()) <= 4+1e-13
        mass = math.fsum(pj[t]*v for t,v in R.items())
        cost[j], bonus[j] = math.log1p(mass), math.log1p(R.get(y,0.))
        # Validate the realized distribution as well, summing over the entire vocabulary.
        q = pj.copy()
        for t,v in R.items(): q[t] *= 1+v
        q /= 1+mass
        assert abs(q.sum()-1) < 2e-14 and np.all(q > 0)
    return cost, bonus


assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert not Path(sys.argv[1]).exists(), 'refusing to overwrite an existing trajectory'
histroot = Path('/workspace/hydra-histneural46')
histsource = (histroot/'run.py').read_bytes()
assert hashlib.sha256(histsource).hexdigest() == 'c9ff0074f8b126f42b33f71298d6f996779885b934602786822a6e6b9786ac45'
# Includes exact legacy histogram target arithmetic and the unchanged scratch setup.
exec(histsource.decode().split("arms=('raw','conflict_only'")[0])
histpath = histroot/f'{seed}.json'
historical = json.loads(pinned(histpath, {46211:'371911f176acbc1392f51707d8c6729a8f0828165c2222e0bc8812b0f631accb',46212:'b1b8da0d1a8d2d9f08cc4aafcd065b66bf9996c538f1c37c0adeddedd737fcc8'}[seed]))
assert counts == historical['denominators'] and s.selection == historical['selection']
arms = ('raw','cap80','tilt')
r.update(seed=seed,seeds=[seed],cpu=cpu,steps=256,arms=arms,history_sha=sha(histpath),selection=s.selection,denominators=counts,decomposition={})
print(seed,'starting training',flush=True)

@torch.inference_mode()
def score():
    components = ('cost','bonus','dense_roundoff')
    sums = {key:{'arg_bits':[],'other_bits':[]} for key in arms+components}
    for seq,mask,_ in panel:
        xi = torch.from_numpy(seq)[None]; target = xi[0,1:]; am = torch.from_numpy(mask[1:]); om = (~am)&(target!=eos)
        L = logits(m,xi[:,:-1]); nll = F.cross_entropy(L.transpose(1,2),target[None],reduction='none')[0].double()
        p = L[0].softmax(-1,dtype=torch.float64).numpy(); y = target.numpy()
        dense = -np.log(p[np.arange(len(y)),y]); rows = list(sparse_rows(seq[:-1],eos))
        cost,bonus = tilt_terms(p,y,rows)
        A,B,cap = zip(*hist_rows(seq[:-1],y,eos)); A = torch.tensor(A,dtype=torch.float64); B = torch.tensor(B,dtype=torch.float64); cap = torch.tensor(cap)
        _,c = hist_probs((-nll).exp(),A,B,cap)
        # Sparse vector must give the same additive arm as the legacy target-only kernel.
        assert np.allclose([a*base+b.get(t,0.) for (a,b),base,t in zip(rows,(-nll).exp().numpy(),y,strict=True)], c.numpy(), rtol=2e-14, atol=0.)
        losses = dict(raw=nll,cap80=-c.log(),tilt=torch.from_numpy(dense+cost-bonus),cost=torch.from_numpy(cost),bonus=torch.from_numpy(bonus),dense_roundoff=torch.from_numpy(dense)-nll)
        for key,sel in [('arg_bits',am),('other_bits',om)]:
            for a,v in losses.items(): sums[a][key].append(float((v/math.log(2))[sel].sum()))
    return {a:sums[a] for a in arms},{k:sums[k] for k in components}

loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop+'''    m.eval(); age=str(step); z,terms=score()
    assert all(z[a]==historical['runs'][age][a] for a in ('raw','cap80'))
    r['runs'][age]=z; r['decomposition'][age]=terms; save(); print(seed,age,'raw/cap80 exact',flush=True)
'''); assert not s._DEV_EVENTS; r['seconds']=time.monotonic()-t0; save()
