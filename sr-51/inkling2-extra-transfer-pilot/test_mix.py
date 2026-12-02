"""Synthetic multi-rank replay; use the control's real dense-target builder."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import E, T
from mix_window import WindowMixer

np = T.np


class MixerCheck(unittest.TestCase):
    def setUp(self):
        self.bos, self.eos, self.width = 31, 32, 8
        self.pool = tuple(E.ExtraSession('extra/example',i,'repo',str(i),
                    np.asarray([31]+[i]*n+[32],np.uint16),
                    np.asarray([0]+[7]*n+[0],np.uint8)) for i,n in [(1,7),(2,8),(3,13)])
        self.mix = WindowMixer(self.pool,32,31,51)

    def row(self, opening):
        ids = np.full(8, 12, dtype=np.int64); ids[0] = 31 if opening else 12
        return (ids, np.full(8, 5, dtype=np.uint8), np.arange(8)>=(0 if opening else 2))

    def test_rank_replay_and_masks(self):
        def render(lane,step):
            old = self.row(lane % 2 == 0)
            row, rec = self.mix.replace(old, epoch=2, step=step, lane=lane,batch=32)
            if rec is None:
                self.assertIs(row,old)
            else:
                s=self.pool[rec[1]-1]; at=rec[2]; self.assertLess(at+8, len(s.ids))
                self.assertEqual(at==0, old[0][0]==31)
                np.testing.assert_array_equal(row[0], s.ids[at:at+8]); np.testing.assert_array_equal(row[2],old[2]); self.assertIs(row[2],old[2])
                np.testing.assert_array_equal(row[1],np.where(old[2],s.cats[at:at+8],0))
                targets=lambda r:T.build_dense_targets(*(x[None,:] for x in r),32)
                np.testing.assert_array_equal(targets(row)[2],targets(old)[2]); self.assertTrue(7 in targets(row)[1][targets(row)[2]])
            return rec
        for step in range(6):
            expected=[render(lane,step) for lane in range(32)]; self.assertEqual(sum(v is not None for v in expected),4)
            split=[render(rank*4+j,step) for rank in reversed(range(8)) for j in range(4)]
            self.assertEqual(split,[expected[rank*4+j] for rank in reversed(range(8)) for j in range(4)])

    def test_ineligible_rows_and_empty_support(self):
        mix=WindowMixer(self.pool[:1],32,31,51,1)
        for kind in ['eos','hole','bos','padding','no-interior']:
            row=self.row(False)
            if kind=='eos': row[0][4]=32
            if kind=='hole': row[2][4]=False
            if kind=='bos': row[0][5]=31
            if kind=='padding': row[2][-1]=False
            got,rec=mix.replace(row,epoch=0,step=0,lane=0,batch=1)
            self.assertIsNone(rec);self.assertIs(row,got)
        with self.assertRaises(ValueError): WindowMixer((self.pool[0],self.pool[0]),32,31,51)


if __name__ == '__main__': unittest.main(verbosity=2)
