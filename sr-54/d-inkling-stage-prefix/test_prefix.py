"""Eight Gloo ranks, isolated scorer import, exact checkpoint-policy trajectory test."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def run(rank, world, job, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=world)
    try:
        spec = importlib.util.spec_from_file_location('scorer_test_54', str(Path(job)/'model.py'))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        c = dict(m.CONFIG, vocab=97, hidden=32, inter=48, kv_heads=2, heads=4, head_dim=8,
                 d_rel=4, rel_extent=16, sliding_window_size=16, loop_num_passes=1,
                 loop_gate_rank=4, seq_len=24, bos_id=95, eos_id=96)
        control = m.Inkling2Mini(c); control.init_weights(54)
        test = m.Inkling2Mini(c); test.load_state_dict(control.state_dict())
        opt = [torch.optim.AdamW(net.parameters(), lr=0.001) for net in (control,test)]
        gen = torch.Generator().manual_seed(12 + rank)
        for step, k in enumerate([0,2,6,2,0,6,0,2]):
            ids = torch.randint(0,95,(2,12),generator=gen); ids[:,5]=96
            cu, mx = m.doc_boundaries(ids,96); test.c['checkpoint_prefix']=k
            outs = []
            for net,optim in zip((control,test),opt):
                optim.zero_grad(set_to_none=True)
                h = net.hidden(ids.reshape(-1), cu, mx)
                logits = net.lm_head(h.float())
                loss = torch.nn.functional.cross_entropy(logits,ids.reshape(-1).roll(-1))
                loss.backward(); outs.append((h.detach(),loss.detach()))
            assert all(torch.equal(a,b) for a,b in zip(*outs)), (rank,step,k,'output')
            for (name,a),b in zip(control.named_parameters(),test.parameters()):
                assert (a.grad is None)==(b.grad is None)
                if a.grad is not None:
                    assert torch.equal(a.grad,b.grad), (rank,step,k,name,'local gradient')
                    # One shared communication; local bitwise equality proven above.
                    dist.all_reduce(a.grad); a.grad.div_(world); b.grad.copy_(a.grad)
            for o in opt: o.step()
            assert all(torch.equal(a,b) for a,b in zip(control.parameters(),test.parameters()))
        dist.barrier()
        if rank==0: print(json.dumps({'gloo_ranks':world,'steps':8,'prefixes':[0,2,6], 'loss_hidden_local_grad_params_exact':True,'isolated_scorer_import':True}),flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('job');ap.add_argument('rendezvous');ap.add_argument('--world',type=int,default=8);a=ap.parse_args()
    mp.start_processes(run,args=(a.world,a.job,a.rendezvous),nprocs=a.world,start_method='fork')
