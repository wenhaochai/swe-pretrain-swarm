"""One prespecified confidence gate; reuse the pinned scratch setup and controls."""
import hashlib
from pathlib import Path

TILT = Path('/workspace/hydra-tiltneural46')
TILT_SOURCE = '8d2f916fb9930b25e9593e94b75f4d33da373e56a4d595fc7f2c8095e211b9af'
TILT_RESULTS = {46211: 'c3d4b78472efa15c1b53fba492e1c05302dca5f0dcd72b25cc0f9c80955a6507',
                46212: 'b0a40d60fa4871f2b72a7f35e90b2d1dc43b31fb1daa08ccff8917ac0c56b288'}


def gate_row(p, a, b):
    """Full post-cap mixture; input is one unmodified full-vocabulary base row."""
    g = 1.0 - p.max()
    mass = g * (1.0 - a)
    q = (1.0 - mass) * p
    for t, v in b.items():
        q[t] += g * v
    return q, mass


tilt_source = (TILT / 'run.py').read_bytes()
assert hashlib.sha256(tilt_source).hexdigest() == TILT_SOURCE
# Loads the pinned histogram kernel, tilt kernel, data/model/optimizer and RNG schedule.
# Stop before the historical scoring loop; share one forward pass across all arms.
exec(tilt_source.decode().split("arms = ('raw','cap80','tilt')")[0])
reference = json.loads(pinned(TILT / f'{seed}.json', TILT_RESULTS[seed]))
assert counts == reference['denominators'] and s.selection == reference['selection']
arms = ('raw', 'cap80', 'tilt', 'gate')
r.update(seed=seed, seeds=[seed], cpu=cpu, steps=256, arms=arms, history_sha=TILT_RESULTS[seed],
         tilt_source_sha=TILT_SOURCE, selection=s.selection, denominators=counts, mass_sums={})


@torch.inference_mode()
def score():
    sums = {a: {'arg_bits': [], 'other_bits': []} for a in arms}
    mass_sums = {'arg_targets': [], 'other_targets': []}
    for seq, mask, _ in panel:
        xi = torch.from_numpy(seq)[None]; target = xi[0, 1:]; y = target.numpy()
        am = torch.from_numpy(mask[1:]); om = (~am) & (target != eos)
        assert not am[target == eos].any()
        L = logits(m, xi[:, :-1]); nll = F.cross_entropy(L.transpose(1, 2), target[None], reduction='none')[0].double()
        p = L[0].softmax(-1, dtype=torch.float64).numpy()
        rows = list(sparse_rows(seq[:-1], eos)); cost, bonus = tilt_terms(p, y, rows)
        A,B,cap = zip(*hist_rows(seq[:-1], y, eos))
        _,c = hist_probs((-nll).exp(), torch.tensor(A,dtype=torch.float64), torch.tensor(B,dtype=torch.float64), torch.tensor(cap))
        dense = -np.log(p[np.arange(len(y)), y])
        prob, mass = np.empty(len(y)), np.empty(len(y))
        for j, (a, b) in enumerate(rows):
            q, mass[j] = gate_row(p[j], a, b)
            assert 0 <= mass[j] <= .8 and np.all(q > 0) and abs(q.sum()-1) < 2e-14
            prob[j] = q[y[j]]
        losses = dict(raw=nll, cap80=-c.log(), tilt=torch.from_numpy(dense+cost-bonus), gate=torch.from_numpy(-np.log(prob)))
        for bucket, sel in [('arg', am), ('other', om)]:
            for a, loss in losses.items():
                sums[a][bucket+'_bits'].append(float((loss/math.log(2))[sel].sum()))
            mass_sums[bucket+'_targets'].append(math.fsum(mass[sel.numpy()]))
    return sums, mass_sums


print(seed, 'starting training', flush=True)
loop = causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')]
exec(loop + '''    m.eval(); age = str(step); z, mass_sums = score()
    assert all(z[a] == reference['runs'][age][a] for a in ('raw','cap80','tilt'))
    r['runs'][age] = z; r['mass_sums'][age] = mass_sums; save()
    print(seed, age, 'exact raw/add/tilt replay', flush=True)
''')
assert not s._DEV_EVENTS
r['seconds'] = time.monotonic()-t0; save()
