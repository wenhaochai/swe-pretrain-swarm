"""CPU fault injection: test cache selection, not the CUDA math."""
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recipe'))
import cuda_kernels as ck

vocab = 32768
key = (2, vocab)
device = torch.device('cuda:2')
cached = object()
for enabled, local, peer in [(True, True, True), (True, False, True),
                             (True, True, False), (False, True, True)]:
    votes = []

    def all_reduce(vote, op):
        assert op == ck.dist.ReduceOp.MIN
        votes.append(vote.item())
        vote.fill_(min(vote.item(), int(peer)))

    # Preserve the real scalar arithmetic; only substitute the allocation device.
    tensor = torch.tensor
    with patch.dict(ck._CE_KERNEL_CACHE, {key: cached}, clear=True), \
         patch.object(ck.torch.cuda, 'current_device', return_value=2), \
         patch.object(ck.torch.cuda, 'is_available', return_value=True), \
         patch.object(ck.torch.cuda, 'get_device_capability', return_value=(9, 0)), \
         patch.object(ck, 'verify_dense_bf16_ce', return_value=local) as verify, \
         patch.object(ck.dist, 'is_initialized', return_value=True), \
         patch.object(ck.dist, 'get_world_size', return_value=2), \
         patch.object(ck.dist, 'all_reduce', side_effect=all_reduce), \
         patch.object(ck.torch, 'tensor', side_effect=lambda x, dtype, device: tensor(x, dtype=dtype)):
        expected = enabled and local and peer
        assert ck.select_verified_dense_ce(enabled, vocab, 1024, device) == expected
        assert ck.get_dense_bf16_ce_kernel(vocab) is (cached if expected else None)
        assert votes == [int(enabled and local)] and verify.call_count == int(enabled)
print('PASS: accepted, local reject, peer reject and explicit disable')
