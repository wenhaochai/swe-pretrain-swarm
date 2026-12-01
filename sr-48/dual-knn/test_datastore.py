"""CPU-only unit tests; no model, dataset, GPU or training job required."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn.functional import normalize

from datastore import KNNDataStore


class TestDataStore(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(12345)
        self.h = torch.randn(7, 19, 10, generator=self.rng)
        self.y = torch.arange(133).reshape(7, 19) + 20
        self.mask = self.y % 3 != 0

    def build(self, **kwargs):
        return KNNDataStore.fit([(self.h, self.y, self.mask)], split='train', **kwargs)

    def test_exhaustive_quantized_cosine_oracle(self):
        store = self.build(projected_dim=7, nlist=3, page_size=5)
        self.assertEqual(store.codes.dtype, torch.int8)
        self.assertLessEqual(store.lengths.max().item(), 5)
        self.assertEqual(set(store.values.tolist()), set(self.y[self.mask].tolist()))
        h = torch.randn(11, 10, generator=self.rng)
        q = normalize((h - store.mean) @ store.projection, dim=-1)
        oracle = q @ normalize(store.codes.float(), dim=-1).T
        for probes in [1, 3, len(store.centers)]:
            # Independently construct true candidate set for the selected pages.
            pages = (q @ store.centers.T).argsort(descending=True, stable=True)[:, :probes]
            ids, sim = store.neighbors(h, k=11, nprobe=probes)
            for i in range(len(q)):
                rows = torch.cat([torch.arange(store.starts[c], store.starts[c] + store.lengths[c]) for c in pages[i]])
                ix = rows[oracle[i, rows].argsort(descending=True, stable=True)[:11]]
                torch.testing.assert_close(sim[i, :len(ix)], oracle[i, ix], atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(ids[i, :len(ix)], store.values[ix].long())
                self.assertTrue(sim[i, len(ix):].isneginf().all())
                self.assertTrue((ids[i, len(ix):] == 0).all())

    def test_target_shift_mask_and_repeated_ids(self):
        tokens = torch.tensor([[11, 7, 8, 11, 7]])
        arg = torch.tensor([[False, True, True, False, True]])
        h = torch.tensor([[[1.,0], [0.,1], [7.,7], [1.,0], [-7.,7]]])
        store = KNNDataStore.fit([(h[:,:-1], tokens[:,1:], arg[:,1:])])
        ids, w = store.search(h[:,:4], k=6, query_mask=arg[:,:4], temperature=.3)
        self.assertEqual(ids.shape, (1,4,6))
        torch.testing.assert_close(w.sum(-1), arg[:,:4].float())
        self.assertTrue((ids[~arg[:,:4]] == 0).all())
        idx, w = store.search(h[:,0], k=5)
        self.assertEqual(idx.tolist(), [[7,7,8,0,0]])
        self.assertTrue(torch.equal(w[:,0],w[:,1]))
        self.assertGreater(w[idx==7].sum().item(),.99)
        self.assertTrue(torch.isfinite(w).all())

    def test_ties_and_prefix_invariance(self):
        store = self.build(projected_dim=6, nlist=2, page_size=4)
        h = torch.randn(143,10,generator=self.rng)
        h[121:] = store.mean  # all page/neighbor cosines tie at zero
        ix, s = store.neighbors(h, k=5, nprobe=3)
        for cut in (1,125,129,141):
            ix2,s2 = store.neighbors(h[:cut], k=5, nprobe=3)
            self.assertTrue(torch.equal(ix[:cut],ix2))
            self.assertTrue(torch.equal(s[:cut],s2))
        ix2, s2 = store.neighbors(h[121:122], k=5, nprobe=3)
        self.assertTrue(torch.equal(ix[121:122],ix2))
        self.assertTrue(torch.equal(s[121:122],s2))

    def test_shard_sampling_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rank in range(3):
                y = self.y[rank][self.mask[rank]].int()
                h = self.h[rank][self.mask[rank]].bfloat16()
                (Path(tmp)/f'store.{rank}.bf16').write_bytes(h.view(torch.int16).numpy().tobytes())
                (Path(tmp)/f'store.{rank}.i32').write_bytes(y.numpy().tobytes())
            opts = dict(seed=5, max_entries=21, projected_dim=4)
            store = KNNDataStore.fit_shards(tmp,range(3),10,**opts)
            self.assertEqual(len(store.values.unique()),21)
            self.assertTrue(set(store.values.tolist()) <= set(self.y[:3][self.mask[:3]].tolist()))
            file = Path(tmp)/'knn.pt'; store.save(file)
            loaded = KNNDataStore.load(file)
            for a,b in zip(store.search(self.h),loaded.search(self.h)):
                self.assertTrue(torch.equal(a,b))
            (Path(tmp)/'store.1.i32').write_bytes(b'!')
            with self.assertRaisesRegex(ValueError,'shard sizes'):
                KNNDataStore.fit_shards(tmp,[1],10)

    def test_fit_contract(self):
        for split in ['test','val','validation','calibration']:
            with self.assertRaisesRegex(ValueError,'train'):
                KNNDataStore.fit([],split=split)
            with self.assertRaisesRegex(ValueError,'train'):
                KNNDataStore.fit_shards('/nonexistent',[0],10,split=split)
        with self.assertRaisesRegex(ValueError,'no train argument'):
            KNNDataStore.fit([(self.h,self.y,~torch.ones_like(self.mask))])
        with self.assertRaisesRegex(ValueError,'aligned'):
            KNNDataStore.fit([(self.h,self.y[:,1:],self.mask)])
        opts = dict(max_entries=7,seed=9)
        batch = list(zip(self.h,self.y,self.mask))
        a, b = (KNNDataStore.fit(iter(batch),**opts) for _ in range(2))
        self.assertEqual(a.values.numel(),7)
        self.assertTrue(torch.equal(a.values,b.values))
        ids, p = a.search(self.h[:0]); self.assertEqual(ids.shape,p.shape)
        self.assertEqual(ids.shape,(0,19,8))
        with self.assertRaisesRegex(ValueError,'temperature'):
            a.search(self.h,temperature=0)


if __name__ == '__main__':
    unittest.main()
