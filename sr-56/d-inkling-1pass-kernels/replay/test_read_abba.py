"""Synthetic report checks only. These fixture timings are not hardware measurements."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from read_abba import analyze


def fixture(fused=False):
    arms = ['stock','fused','fused','stock'] if fused else [True,False,False,True]
    s = dict(order=arms,world=8,passes=1,batch=16,seq_len=32768)
    if fused:
        s.update(checkpoint_loop=True,op_error=[0.00003,0.4])
    rows = [dict(block=b,step=i+1,warmup=i<2,step_ms=9000 if i<2 else ms,
                 peak_allocated_gib=91 if i<2 else 12+b,loss=10-i,
                 **{'arm' if fused else 'checkpoint':arms[b]})
            for b,ms in enumerate([15,8,9,16]) for i in range(8)]
    return dict(summary=s,steps=rows,nvidia_smi=[[[[i,99,1000] for i in range(8)]] for _ in arms])


class Report(unittest.TestCase):
    def test_both_formats(self):
        for fused in (False,True):
            out=analyze(fixture(fused))
            self.assertEqual(out['block_median_ms'],[15,8,9,16])
            self.assertEqual(out['block_peak_allocated_gib'],[12,13,14,15])
            self.assertEqual(out['paired_B_over_A'],[8/15,9/16])
            self.assertEqual(out['direction_agreement'],'B faster')

    def test_conflicting_order(self):
        r=fixture()
        for row in r['steps'][18:24]:
            row['step_ms']=18
        self.assertEqual(analyze(r)['direction_agreement'],'inconclusive')

    def test_reject_bad_evidence(self):
        for alter in (lambda r:r['steps'].pop(),lambda r:r['steps'][0].update(loss=float('nan')),
                      lambda r:r['steps'][8].update(loss=8),lambda r:r['steps'][5].update(warmup=True),
                      lambda r:r['steps'][6].update(step_ms=float('inf')),lambda r:r['nvidia_smi'][1].clear(),
                      lambda r:r['nvidia_smi'][2][0][-1].__setitem__(0,0),lambda r:r['summary'].update(op_error=[0.1,1.2])):
            with self.subTest(alter=alter):
                r=fixture(True); alter(r)
                with self.assertRaises(ValueError):
                    analyze(r)


if __name__=='__main__':
    unittest.main()
