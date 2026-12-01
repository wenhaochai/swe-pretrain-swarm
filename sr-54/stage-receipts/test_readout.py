from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import readout


def example():
    line = "[done] steps=3 toks=0.003B clock=5.2s stages=[{'stage': 1, 'T': 1000, 'B': 1000, 'steps': 3}] ema={}"
    return dict(job=42,returned=dict(seeds={'0':{'steps':3}},log_tail='=== seed0/train.log (tail) ===\n'+line+'\n=== seed0/dev_score.log (tail) ===\n'+line))


class TestReceipts(unittest.TestCase):
    def test_sections(self):
        self.assertEqual(readout(example())['nominal_slots'],3000000)

    def test_inconsistent_or_truncated(self):
        for old,new in [('steps=3','steps=4'),('0.003B','0.004B'),("'stage': 1","'stage': 2"),('] ema=',']'),('seed0/train.log','seed1/train.log')]:
            x=example(); x['returned']['log_tail']=x['returned']['log_tail'].replace(old,new,1)
            with self.assertRaises(ValueError): readout(x)
        x=example(); x['returned']['seeds']['0']['steps']=2
        with self.assertRaises(ValueError): readout(x)

    def test_duplicate_done(self):
        x=example(); s=x['returned']['log_tail'].splitlines(); x['returned']['log_tail']='\n'.join([*s[:2],s[1],*s[2:]])
        with self.assertRaises(ValueError): readout(x)


if __name__=='__main__': unittest.main()
