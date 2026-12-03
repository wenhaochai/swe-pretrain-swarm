"""Replay identical synthetic training steps with different activation-checkpoint masks."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-unloop24-sysmacro-60m' / 'recipe'))
import model as M


def train(mode, batches):
    c = dict(M.CONFIG, hidden=32, inter=64, heads=4, kv_heads=2, head_dim=8, vocab=256,
             bos_id=254, eos_id=255, seq_len=96, d_rel=4, rel_extent=24, sliding_window_size=24,
             checkpoint_loop=mode != 'none', emb_drop=0.)
    torch.manual_seed(52)
    net = M.Inkling2Mini(c)
    net.init_weights(52)
    opt = torch.optim.SGD(net.parameters(), lr=.01)
    bypass = set(net.layers[i] for i in range(5,21,3)) if mode=='partial' else set()
    split = M.split_checkpoint_block
    def select(blk,*args):
        return blk(*args) if blk in bypass else split(blk,*args)
    params = {p.untyped_storage().data_ptr() for p in net.parameters()}
    records = []
    for step,ids in enumerate(batches,1):
        cu,mx = M.doc_boundaries(ids,eos_id=c['eos_id'])
        seen = {}
        def pack(t):
            st=t.untyped_storage()
            if st.data_ptr() not in params:
                seen[st.data_ptr()] = st.nbytes()
            return t
        opt.zero_grad(set_to_none=True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(M,'split_checkpoint_block',select))
            ck = stack.enter_context(patch.object(M,'grad_ckpt',wraps=M.grad_ckpt))
            with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
                h=net.hidden(ids.reshape(-1),cu,mx)
                logits=net.lm_head(h).reshape(*ids.shape,-1)
                mask=(ids[:,:-1]!=255)&(ids[:,1:]!=255)
                loss=F.cross_entropy(logits[:,:-1][mask],ids[:,1:][mask])
            saved=sum(seen.values()); loss.backward()
        grads={n:p.grad.detach().clone() for n,p in net.named_parameters() if p.grad is not None}
        assert grads and all(torch.isfinite(g).all() for g in grads.values())
        opt.step()
        assert ck.call_count == {'all':36,'partial':24,'none':0}[mode]
        print(f'{mode} step={step} loss={loss.item():.7f} ckpt_calls={ck.call_count} saved_storage_bytes={saved}',flush=True)
        records.append((logits.detach().clone(),loss.detach().clone(),grads,
                        {n:p.detach().clone() for n,p in net.named_parameters()},saved))
    return records


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(5204)
    batches=[torch.randint(1,254,(2,96),generator=rng) for _ in range(3)]
    for ids in batches:
        ids[:,32]=255
    ref=train('all', batches)
    for mode in ('partial','none'):
        for a,b in zip(ref,train(mode,batches)):
            for j in (0,1):
                torch.testing.assert_close(a[j],b[j],rtol=0,atol=0)
            for j in (2,3):
                assert a[j].keys()==b[j].keys()
                for k in a[j]:
                    torch.testing.assert_close(a[j][k],b[j][k],rtol=0,atol=0,msg=lambda m:k+': '+m)
            assert b[4]>a[4]
        print(f'{mode}: bitwise match to all-checkpoint training',flush=True)
