"""Verify the aggregate offline; --partial permits missing seeds or checkpoint suffixes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
AGE=Path('/workspace/hydra-rescal-age46')
PINS={
    'run.py':'01cc94adccde0022915b9c38de9eb5c71c4b437fb934e3a0b12c9c0cc0f2bac3',
    'check.py':'b195f67f683b873b4434dcc77cff6c71cd98f91ceaa6324f69c97c583839de65',
    'seed46211.json':'5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff',
    'seed46212.json':'e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08',
}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert not sys.flags.optimize, 'assertions must be enabled'
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('file',nargs='?',type=Path,default=ROOT/'aggregate.json'); p.add_argument('--partial',action='store_true'); args=p.parse_args()
    r=json.loads(args.file.read_bytes()); assert r['source_sha256']==sha(ROOT/'run.py')
    assert r['age_sha256']==PINS=={k:sha(AGE/k) for k in PINS}
    seeds={'46211','46212'}; steps=['240','248','252','256']
    assert set(r['seeds'])<=seeds if args.partial else set(r['seeds'])==seeds
    print('seed  step  condition   arg Δbits/byte  wins/14   other Δbits/token  wins/14')
    for seed,data in r['seeds'].items():
        archive=json.loads((AGE/f'seed{seed}.json').read_bytes()); base=archive['runs']['256']['raw']; c=data['checkpoints']; v=data['vs_archive_raw256']
        assert list(c)==(steps[:len(c)] if args.partial else steps) and set(v)==set(c)
        assert args.partial or (math.isfinite(data['seconds']) and data['seconds']>0)
        assert data['arg_bytes']==archive['per_repo_bytes'] and data['other_tokens']==archive['other_tokens']
        counts={'arg_bits':sum(data['arg_bytes']),'other_bits':sum(data['other_tokens'])}; assert tuple(counts.values())==(3924,12746)
        for step,cell in c.items():
            assert set(cell)==set(v[step])=={'raw','refit'}
            for mode,bits in cell.items():
                record=v[step][mode]; assert set(bits)==set(record)==set(counts); row=[]
                for k,n in counts.items():
                    x=bits[k]; assert len(x)==len(base[k])==14 and all(math.isfinite(a) and a>0 for a in x)
                    delta=[a-b for a,b in zip(x,base[k])]; wins=sum(d<0 for d in delta); rate=sum(delta)/n
                    assert record[k]=={'delta_bits':delta,'delta_rate':rate,'wins':wins}
                    assert math.isclose(sum(x)-sum(base[k]),sum(delta),rel_tol=0,abs_tol=1e-8)
                    row.extend([rate,wins])
                print(f'{seed} {step}   {mode:5s}      {row[0]:+11.7f}    {row[1]:2}          {row[2]:+11.7f}    {row[3]:2}')
        if '256' in c:
            for mode in ('raw','refit'): assert c['256'][mode]==archive['runs']['256'][mode],f'{seed}: {mode} replay failed'
            print(f'{seed}: exact archived raw and refit replay, both buckets, all 14 repository sums.')
    print('Verified available cells (partial mode).' if args.partial else 'Verified both complete trajectories.')

if __name__=='__main__': main()
