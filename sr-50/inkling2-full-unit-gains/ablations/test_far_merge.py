"""Compare packed far-band FP32 helpers with dense attention; no Triton or CUDA execution."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recipe'))
import inkling_split_band_attn as split
import model as M


def test_far_merge():
    torch.manual_seed(50)
    # Below, exactly at, one over, and many over the cutoff on a partial tile.
    lengths = [3, 8, 9, 51, 2]
    n, w, h, kv, d = sum(lengths), 8, 4, 2, 16
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    ds, de, *_ = M.build_doc_meta(cu, n, 8, 0.125)
    qi, ki, cf, mf = split._build_far_pack(ds, de, n, w)
    assert cf.tolist() == [0, 1, 44] and mf == 43
    assert split._build_far_pack(ds, de, n, max(lengths)) is None
    q, k, v = [torch.randn(n, heads, d) for heads in (h, kv, kv)]
    r, p, sink = torch.randn(n, h, 4), torch.randn(w, 4), torch.randn(n, h)
    near = M.inkling_attn_ref(q, k, v, r, p, sink, cu, True, w, w)
    full = M.inkling_attn_ref(q, k, v, r, p, sink, cu, False, w, w)
    # Independently assemble the full normalizer. Differentiate only far Q/K/V
    # in this oracle so the expected gradients exclude the near kernel's share.
    qf, kf, vf = [x.detach().requires_grad_() for x in (q, k, v)]
    dist = torch.arange(n)[:, None] - torch.arange(n)[None, :]
    same_doc = ds[:, None] == ds[None, :]
    rel = (r @ p.T).permute(1, 0, 2)[:, torch.arange(n)[:, None], dist.clamp(0, w - 1)]
    scale = d ** -0.5
    score = torch.einsum('ihd,jhd->hij', qf, kf.repeat_interleave(h // kv, dim=1)) * scale
    sn = (score.detach() + rel).masked_fill(~(same_doc & (dist >= 0) & (dist < w)), -torch.inf)
    sf = score.masked_fill(~(same_doc & (dist >= w)), -torch.inf)
    ln = torch.cat([sn, sink.T.unsqueeze(-1)], -1).logsumexp(-1).T
    logits = torch.cat([sn, sink.T.unsqueeze(-1), sf], -1)
    probs = logits.softmax(-1)
    oracle = torch.einsum('hij,jhd->ihd', probs[:, :, :n], v.repeat_interleave(h // kv, 1))
    oracle += torch.einsum('hij,jhd->ihd', probs[:, :, -n:], vf.repeat_interleave(h // kv, 1))
    torch.testing.assert_close(oracle, full, atol=3e-6, rtol=3e-5)
    far, lf = split._far_band_ref_fwd(q[qi], k[ki], v[ki], cf, scale)
    lt = torch.logaddexp(ln[qi], lf)
    merged = near.clone()
    merged[qi] = (ln[qi] - lt).exp().unsqueeze(-1) * near[qi] + (lf - lt).exp().unsqueeze(-1) * far
    torch.testing.assert_close(merged, full, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(lt, logits.logsumexp(-1).T[qi], atol=3e-6, rtol=3e-5)
    do = torch.randn_like(full)
    got = split._far_band_ref_bwd(do[qi], q[qi], k[ki], v[ki], merged[qi], lt,
                                  (do[qi] * merged[qi]).sum(-1), cf, scale)
    expected = torch.autograd.grad(oracle, (qf, kf, vf), do)
    for grad, ref, idx in zip(got, expected, (qi, ki, ki)):
        torch.testing.assert_close(torch.zeros_like(ref).index_copy_(0, idx, grad), ref, atol=5e-6, rtol=5e-5)


if __name__ == '__main__':
    test_far_merge()
    print('Packed FP32 far-band outputs, normalizers and Q/K/V gradients match the dense oracle.')
