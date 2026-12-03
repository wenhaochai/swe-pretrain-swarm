"""CPU Dynamo+AOT trajectory check, including non-reentrant split checkpoint replay."""
import importlib.util
from pathlib import Path
import torch
import torch.nn.functional as F
from torch._dynamo.backends.common import aot_autograd
from torch._functorch import config
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table


def load(name):
    s=importlib.util.spec_from_file_location(name, Path(__file__).parent/'job'/f'{name}.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


if __name__=='__main__':
    torch.manual_seed(54); torch.set_num_threads(1)
    m,cut=load('model'),load('inkling_mlp_cut')
    records=[]
    def partition(g,args,**kw):
        graphs=min_cut_rematerialization_partition(g,args,compiler='inductor',**kw)
        outs=next(n for n in graphs[0].graph.nodes if n.op=='output').args[0]
        records.append((config.activation_memory_budget,len(outs)-kw['num_fwd_outputs']))
        return graphs
    backend=aot_autograd(fw_compiler=lambda g,args:make_boxed_func(g.forward),partition_fn=partition,decompositions=select_decomp_table())
    arms=[torch.compile(m._mlp_and_sconv,backend=cut.scoped_backend(b,backend),dynamic=False) for b in (1.,.75)]
    cfg=dict(m.CONFIG,vocab=97,hidden=32,inter=96,kv_heads=2,heads=4,head_dim=8,d_rel=4,rel_extent=16,sliding_window_size=16,loop_num_passes=1,loop_gate_rank=4,seq_len=32,bos_id=95,eos_id=96)
    nets=[m.Inkling2Mini(cfg) for _ in arms]; nets[0].init_weights(54); nets[1].load_state_dict(nets[0].state_dict()); opts=[torch.optim.AdamW(net.parameters(),lr=.001) for net in nets]
    for step,prefix in enumerate([0,2,6,2,0,6,2,0]):
        ids=torch.randint(0,95,(2,12 if step%2==0 else 16)); ids[:,5]=96; cu,mx=m.doc_boundaries(ids,96)
        snap=torch.random.get_rng_state(); outputs=[]
        for arm,net,opt in zip(arms,nets,opts):
            m._MLP_POST=arm; net.c['checkpoint_prefix']=prefix; torch.random.set_rng_state(snap); opt.zero_grad(set_to_none=True)
            h=net.hidden(ids.flatten(),cu,mx); logits=net.lm_head(h.float()); loss=F.cross_entropy(logits[:-1],ids.flatten()[1:]); loss.backward(); outputs.append((h.detach(), loss.detach()))
        assert all(torch.equal(a,b) for a,b in zip(*outputs)), (step,'outputs')
        for (name,a),b in zip(nets[0].named_parameters(),nets[1].parameters()):
            assert (a.grad is None)==(b.grad is None) and (a.grad is None or torch.equal(a.grad,b.grad)), (step,prefix,name)
        for opt in opts: opt.step()
        assert all(torch.equal(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters())), (step,'weights')
    assert {b for b,k in records}=={1.,.75}, records
    print('eight matched CPU updates; outputs, all gradients and updated weights exact; (budget, saved outputs) per partition:',records)
