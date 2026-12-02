import sys, unittest
from itertools import combinations
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler import legal, unrank, plan, np

class Sampling(unittest.TestCase):
    def test_uniform_ranks(self):
        # Exhaust all masks, old starts and interval ranks on a short doc at nonzero offset.
        a,b,w=13,22,4
        for k in range(b-a+1):
            for pos in combinations(range(a,b), k):
                for old in range(a,b-w+1):
                    oracle=[s for s in range(a,b-w+1) if s!=old and (s==a)==(old==a)
                            and (s+w==b)==(old+w==b) and any(s<p<s+w for p in pos)]
                    spans=legal(a,b,old,pos,w); n=sum(h-l+1 for l,h in spans)
                    self.assertEqual([unrank(spans,i) for i in range(n)],oracle)
                    with self.assertRaises(ValueError): unrank(spans,n)

    def test_fit_only_and_fallback(self):
        # Two fit docs separated by a held-out doc (unusable gap). Exact labels
        # only at first doc's token 1 (context-only in an interior window) and second's 500.
        src=np.arange(650); off=np.array([[0,200],[400,650]]); eos=-2; bos=-1
        src[[199,649]]=eos; src[[0,400]]=bos
        pos=lambda d,a,b: np.array([[1],[500]][d]); starts=[401]*128
        starts[7],starts[15],starts[23],starts[31]=1,400,522,401
        for seed in (0,1):
            new,log,sha=plan(src,off,starts,pos,seed,eos,bos)
            self.assertEqual(sum(x['selected'] for x in log),16)
            self.assertEqual(sum(x['no_match'] for x in log),3)
            self.assertNotEqual(*sha)
            for i,(s,r) in enumerate(zip(new,log)):
                self.assertEqual(r['changed_start'], i%8==7 and i not in (7,15,23))
                self.assertEqual(r['new_args'],sum(s<p<s+128 for p in (1,500)))
                self.assertTrue((0<=s and s+128<=200) if starts[i]<200 else (400<=s and s+128<=650))
        for invalid in (-1,73,200,300,523):
            with self.assertRaises(AssertionError): plan(src,off,[invalid],pos,0,eos,bos)
        src[430]=eos
        with self.assertRaises(AssertionError): plan(src,off,[401],pos,0,eos,bos)

if __name__=='__main__': unittest.main()
