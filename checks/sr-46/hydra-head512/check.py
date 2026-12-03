"""Check the four anonymous runs without training. --prefix needs only prefix files."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent
SEEDS = (46211, 46212)
ARMS = ('aligned', 'half')
BUCKETS = ('arg_bits', 'other_bits')
DEN = {'transfer': (7962,3002,29702), 'original': (3924,1562,12746)}
N = {'transfer': 32, 'original': 14}
CONTROL = {
    (46211,'aligned'): '5a06e6dc8735cf797e33abd095e7bc4b7632d163429a4f5ee795ef97fc998b65',
    (46212,'aligned'): '6a9523b5ffdd0d205d88d8cb764ed012139cefeb0b29328ba56d4ba00e5db3db',
    (46211,'half'): '9775255c15aa427490a14e56ee27be2a3e89fa69357bfc46805eb7ba7e68e836',
    (46212,'half'): '526454bf3108f0ee70b2e26cfebe506586a7c0a3bdbd36db5b61dd961842cf58',
}
CPU = {(46211,'aligned'):25,(46212,'aligned'):29,(46211,'half'):34,(46212,'half'):35}
sha = lambda raw: hashlib.sha256(raw).hexdigest()
def pinned(path, digest):
    raw = path.read_bytes(); assert sha(raw)==digest,path
    return json.loads(raw)

def main():
    assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs='?',type=Path,default=HERE)
    parser.add_argument('--prefix',action='store_true'); args=parser.parse_args()
    runner='f25a83f0d3dd121dd07d8df28d7453e98654caed1b57391e16b529f7e78b7fc5'
    assert sha((HERE/'run.py').read_bytes())==runner
    other=pinned(WS/'hydra-rescal46/result.json','5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38')['other_tokens']
    scores={}; byte_counts={}
    for s in SEEDS:
        a=pinned(WS/'hydra-repotransfer46'/f'{s}-scaled.json', CONTROL[s,'aligned'])
        h=pinned(WS/'hydra-headhalf46'/f'{s}.json', CONTROL[s,'half'])
        assert a['seed']==h['seed']==s and a['arm']=='scaled'
        counts={'transfer':list(zip(a['transfer_bytes'],a['transfer_targets'],a['transfer_other'],strict=True)),
                'original':list(zip(a['per_repo_bytes'],a['per_repo_targets'],other,strict=True))}
        for p,rows in counts.items():
            assert len(rows)==N[p] and tuple(map(sum,zip(*rows)))==DEN[p]
            assert all(0<targets<=nb and ot>0 for nb,targets,ot in rows)
            nb=np.array([row[0] for row in rows]); assert np.array_equal(nb,byte_counts.setdefault(p,nb))
        sched=np.random.default_rng(s).integers(0,1469,(512,2)).astype('<i8')
        for arm,ref in zip(ARMS,(a,h)):
            prefix=json.loads((args.results/f'{s}-{arm}.prefix.json').read_bytes())
            final=prefix if args.prefix else json.loads((args.results/f'{s}-{arm}.json').read_bytes())
            for obj,age in [(prefix,256),(final,256 if args.prefix else 512)]:
                assert (obj['seed'],obj['arm'],obj['cpu'],obj['updates'])==(s,arm,CPU[s,arm],age)
                assert obj['control_sha']==CONTROL[s,arm] and obj['runner']==runner and obj['dev_events']==0 and obj['seconds']>0
                assert obj['schedule_sha']==[sha(part.tobytes()) for part in np.split(sched,2)]
                assert obj['counts']=={p:list(map(list,rows)) for p,rows in counts.items()}
                assert set(obj['runs'])==({'256'} if age==256 else {'256','512'})
                assert obj['runs']['256']==ref['runs']['256'],(s,arm,'256 mismatch')
            if not args.prefix: assert final['seconds']>prefix['seconds']
            for t,pp in final['runs'].items():
                assert set(pp)==set(DEN)
                for p,bb in pp.items():
                    assert set(bb)==set(BUCKETS)
                    for k,v in bb.items():
                        assert len(v)==N[p] and all(math.isfinite(b) and b>0 for b in v)
                        scores[s,arm,t,p,k]=np.array(v)
    print('Update 256: all 368 fresh per-repo bucket sums exactly match the pinned controls; denominators and schedules verified.')
    if args.prefix: return
    print('panel    age seed   bucket         aligned         half   half-aligned   change since 256    W/T/L')
    for p in DEN:
        for t in ('256','512'):
            for seeds in [(46211,), (46212,), SEEDS]:
                label='pooled' if len(seeds)>1 else str(seeds[0])
                for k,den in zip(BUCKETS,DEN[p][::2]):
                    def cells(arm,t): return np.stack([scores[s,arm,t,p,k] for s in seeds])
                    a,h=cells('aligned',t),cells('half',t)
                    d=(h-a).sum(axis=0); divisor=den*len(seeds)
                    rates=[v.sum()/divisor for v in (a,h,d)]
                    wtl='/'.join(str(int(v.sum())) for v in (d<0,d==0,d>0))
                    change='--' if t=='256' else f'{(d.sum()-(cells("half","256")-cells("aligned","256")).sum())/divisor:+.7f}'
                    print(f'{p:8} {t} {label:6} {k:10} {rates[0]:12.7f} {rates[1]:12.7f} {rates[2]:+13.7f} {change:>18}  {wtl:>7}')
                    if (p,t,k,seeds)==('transfer','512','arg_bits',SEEDS):
                        # Sample whole paired repositories; keep both seeds together and recompute ratio of sums.
                        ix=np.random.default_rng(51246).integers(0,N[p],(20000,N[p]))
                        draws=d[ix].sum(axis=1)/(len(seeds)*byte_counts[p][ix].sum(axis=1))
                        ci=np.quantile(draws,[.025,.975],method='linear')
                        print(f'  Primary paired-repo descriptive bootstrap 95% percentile interval: [{ci[0]:+.7f}, {ci[1]:+.7f}]')

if __name__=='__main__': main()
