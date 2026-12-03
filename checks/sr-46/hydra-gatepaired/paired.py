"""Retrospective sensitivity to repository composition; no token or corpus access."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def paired(bits, den, draws):
    # Average seed differences in bits first: the panel (and denominator) is shared.
    d = bits.mean(0)
    rate = d.sum() / den.sum()
    lo, hi = np.quantile(d[draws].sum(1)/den[draws].sum(1), [.025,.975])
    drop = (d.sum()-d)/(den.sum()-den)
    return [rate, lo, hi, drop.min(), drop.max()]


def read(path, digest):
    raw = path.read_bytes(); assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(raw)


def main(directory):
    refs = [read(directory/f'{seed}.json', sha) for seed,sha in [
        (46211,'326cdfe5a7f3389e562ba56d47baa7c47d0615f030093b90f9d256c1ca3cb5ad'),
        (46212,'1d09462f01ac260ba486edf3dcc53c1f56e6d79003d1f515f8794cfc296ee250')]]
    assert refs[0]['denominators'] == refs[1]['denominators']
    draws = np.random.default_rng(46601).integers(32,size=(50000,32))
    # Validate against the literal pooled ratio on one draw, not mean repo rates.
    toy = np.array([[1.,-2.,3.],[3.,-4.,5.]])
    example = paired(toy,np.array([4,9,6]),np.array([[0,0,2]]))
    assert np.allclose(example[:3], [3/19,8/14,8/14])
    print('bucket, age: mean-seed pooled delta, repo-bootstrap p2.5/p97.5, leave-one-repo-out min/max')
    for bucket,count in [('arg','arg_bytes'),('other','other_targets')]:
        den = np.array(refs[0]['denominators'][count]); assert den.shape == (32,) and min(den)>0
        ages = {}
        for age in ('96','256'):
            arms = [r['runs'][age] for r in refs]
            ages[age] = np.array([np.subtract(a['gate'][bucket+'_bits'],a['cap80'][bucket+'_bits']) for a in arms]); assert ages[age].shape == (2,32)
        for label, delta in [*ages.items(),('256 minus 96',ages['256']-ages['96'])]:
            print(bucket,label,*(f'{x:+.7f}' for x in paired(delta,den,draws)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('controls',type=Path);main(p.parse_args().controls)
