"""Check rank counts, exact raw control replay, and one prespecified 2x readout."""
import hashlib,json,math,sys
from pathlib import Path
D=Path(__file__).resolve().parent
OLD=Path('/workspace/hydra-headradius46')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    assert sys.flags.isolated; rows={}
    for s,h in ((46211,'be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35'),(46212,'64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d')):
        path=OLD/f'{s}.json'; assert sha(path)==h
        old=json.loads(path.read_bytes()); r=json.loads((D/f'{s}.json').read_bytes()); rows[s]=r
        assert r['counts']==old['counts'] and r['runner']==sha(D/'run.py') and r['seed']==s and r['seconds']>0
        for arm,panels in r['data'].items():
            for panel,keys in panels.items():
                for b,i in (('arg',1),('other',2)):
                    assert keys[b+'_bits_x1']==old['arms'][arm]['256']['scores'][panel][b+'_bits']
                    for n,correct,rank in zip(r['counts'][panel],keys[b+'_correct'],keys[b+'_rank'],strict=True): assert 0<=correct<=n[i]<=rank<=2048*n[i]
                    if arm=='half': assert len(keys[b+'_bits_x2'])==len(r['counts'][panel]) and all(math.isfinite(v) and v>0 for v in keys[b+'_bits_x2'])
    print('panel bucket seed: full / half / doubled-half loss; doubled-half minus full; full / half top-1 and mean target rank')
    for panel in ('transfer','original'):
        for b,i in (('arg',1),('other',2)):
            for ss in ([46211],[46212],[46211,46212]):
                def rate(arm,k,j):return sum(sum(rows[s]['data'][arm][panel][b+'_'+k]) for s in ss)/sum(sum(n[j] for n in rows[s]['counts'][panel]) for s in ss)
                j=0 if b=='arg' else 2; full,half,doubled=(rate(a,k,j) for a,k in [('full','bits_x1'),('half','bits_x1'),('half','bits_x2')]); stats=[rate(a,k,i) for k in ('correct','rank') for a in ('full','half')]
                print(panel,b,'+'.join(map(str,ss)),*(f'{v:.7f}' for v in (full,half,doubled,doubled-full,*stats)))

if __name__=='__main__':verify()
