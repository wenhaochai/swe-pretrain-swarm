"""CPU checks for the stock one-pass optimizer, checkpoint replay and error consensus."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent/'job'))
import train as t
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def check_rank(rank, rendezvous):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        t.rank0(lambda: None)
        try:
            t.rank0(lambda: (_ for _ in ()).throw(OSError('injected root error')))
        except RuntimeError as exc:
            assert 'injected root error' in str(exc)
        else:
            raise AssertionError('rank did not receive root error')
    finally:
        dist.destroy_process_group()


class StockReplay(unittest.TestCase):
    def test_rank_error(self):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(check_rank, args=(str(Path(d)/'rdzv'),), nprocs=2)

    def test_stock_parity(self):
        torch.set_num_threads(1)
        cfg = dict(t.M.CONFIG, loop_num_passes=1, hidden=32, inter=48, vocab=64, heads=2, kv_heads=1,
                   head_dim=16, d_rel=4, rel_extent=8, sliding_window_size=8, seq_len=16)
        ids = torch.tensor([2, 4, 5, 3, 4, 8, 10, 12, 3, 14, 2, 5, 6, 11, 18, 2]); cu = torch.tensor([0, 4, 16], dtype=torch.int32)
        snapshots = []
        for enabled in (True, False):
            m = t.M.Inkling2Mini(dict(cfg, checkpoint_loop=enabled)); m.init_weights(123)
            t.freeze_unused(m); opt = t.MuonH(m)
            gW = torch.zeros_like(m.lm_head.weight); w = torch.ones_like(ids).float(); w[-1] = 0
            for step in range(2):
                with mock.patch.object(t.M, 'grad_ckpt', wraps=t.M.grad_ckpt) as ckpt, mock.patch.object(t.M, 'inkling_attn_ref', wraps=t.M.inkling_attn_ref) as attn:
                    h = m.hidden(ids, cu, 16)
                    loss = t.ChunkedCE.apply(h, m.lm_head.weight, ids.roll(-1), w, 8, gW)
                    loss.backward(); m.lm_head.weight.grad = gW
                    self.assertEqual(ckpt.call_count, 6 if enabled else 0)
                    self.assertEqual(attn.call_count, 18 if enabled else 12)
                grads = {k: p.grad.clone() for k, p in m.named_parameters() if p.requires_grad}
                opt.step(.01, .004); m.zero_grad(set_to_none=True)
                snap = (loss.detach(), grads, {k: v.clone() for k, v in m.state_dict().items()})
                if enabled:
                    snapshots.append(snap)
                else:
                    for check, ref in zip(snap, snapshots[step]):
                        torch.testing.assert_close(check, ref, rtol=0, atol=0)

    def test_plan_and_probe(self):
        self.assertEqual(t.ARMS, (True, False, False, True))
        rows = [[i, 99, 8192] for i in range(8)]
        self.assertTrue(t.all_busy(rows)); self.assertFalse(t.all_busy(rows[:-1]))
        rows[2][1] = 0; self.assertFalse(t.all_busy(rows))


if __name__ == '__main__':
    unittest.main()
