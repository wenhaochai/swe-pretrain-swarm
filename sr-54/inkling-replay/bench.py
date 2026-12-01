"""python -I bench.py OWNER_INKLING_DIR [T=128] [seed=5454] [cpu|cuda]"""
import copy
import math
from pathlib import Path
import statistics
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

here = Path(__file__).resolve().parent
owner = Path(sys.argv[1])
sys.path[:0] = [str(owner), str(here)]
import model as ref


def load_alt(transform=None):
    source = (owner/'model.py').read_text()
    if transform is not None:
        source = transform(source)
    patch = [('for _ in range(1, n_passes):', 'for pass_index in range(1, n_passes):'),
             ('if use_ckpt:\n                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i',
              'if checkpoint_visit(use_ckpt, pass_index, n_passes, blk, self.c.get("keep_final_layer", -1)):\n                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i')]
    for a,b in patch:
        assert source.count(a) == 1
        source = source.replace(a,b)
    import replay_policy
    # Use the same original filename so Triton can look up the unchanged kernels.
    mod = types.ModuleType('selective_model')
    sys.modules[mod.__name__] = mod
    mod.__file__ = ref.__file__
    mod.checkpoint_visit = replay_policy.checkpoint_visit
    exec(compile(source,mod.__file__,'exec'),mod.__dict__)
    return mod


def storage_bytes(m, tokens, cu, device):
    # Diagnostic forward only. Deduplicate underlying storages, ignore parameters and input tensors.
    def key(t):
        s = t.untyped_storage()
        return (s.data_ptr(), s.nbytes())
    exclude = {key(p) for p in m.parameters()} | {key(tokens), key(cu)}
    seen = set()
    def pack(x):
        seen.add(key(x))
        return x.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x), torch.autocast(device,dtype=torch.bfloat16):
        h = m.hidden(tokens[:-1],cu)
        loss = F.cross_entropy(m.lm_head(h).float(),tokens[1:])
    return sum(n for _,n in seen-exclude)


def main(t,seed,device,owner_width=False):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    c = dict(ref.CONFIG,vocab=512,hidden=64,inter=128,heads=4,kv_heads=2,head_dim=16,
             layers=7,loop_start=2,loop_end=6,loop_num_passes=3,n_layers_per_attn_res_block=2,
             d_rel=8,rel_extent=32,sliding_window_size=32,log_scaling_n_floor=8,loop_gate_rank=8,
             keep_final_layer=4)
    if owner_width:
        c = dict(ref.CONFIG, vocab=512, keep_final_layer=3)
    steps, warmup = (12, 2) if owner_width else (28, 4)
    alt = load_alt()
    models = [k.Inkling2Mini(c).to(device) for k in (ref,alt)]
    models[0].init_weights(seed)
    models[1].load_state_dict(models[0].state_dict())
    opts = [torch.optim.SGD(m.parameters(), lr=.01) for m in models]
    cu = torch.tensor([0,1,9,t//2,t],dtype=torch.int32,device=device)
    tokens = torch.randint(c['vocab'],(t+1,),device=device)
    sizes = [storage_bytes(m,tokens,cu,device) for m in models]
    print('saved non-parameter tensor storage bytes (forward)',sizes,'increment',sizes[1]-sizes[0],flush=True)
    latency = [[],[]]
    peaks = [[],[]]
    for i in range(steps):
        tokens = torch.randint(c['vocab'],(t+1,),device=device)
        pair = []
        for j in (i%2,1-i%2):
            m,opt = models[j],opts[j]
            opt.zero_grad(set_to_none=True)
            if device == 'cuda':
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.autocast(device,dtype=torch.bfloat16):
                h = m.hidden(tokens[:-1],cu)
                loss = F.cross_entropy(m.lm_head(h).float(),tokens[1:])
            loss.backward(); opt.step()
            if device == 'cuda':
                torch.cuda.synchronize(); peaks[j].append(torch.cuda.max_memory_allocated())
            dur = time.perf_counter()-start
            if i >= warmup: latency[j].append(dur)
            pair.append(loss.item())
        assert math.isfinite(pair[0]) and pair[0]==pair[1], (i,pair)
    assert all(torch.equal(a,b) for a,b in zip(*(m.parameters() for m in models)))
    a,b=map(statistics.median,latency)
    delta=np.array(latency[0])-np.array(latency[1]); rng=np.random.default_rng(5454)
    ci=np.quantile(np.median(rng.choice(delta,(4000,len(delta))),axis=1),[.025,.975])
    print('T seed device',t,seed,device,steps,'losses and end parameters exact; last CE',pair[0],flush=True)
    print('steps/s',1/a,1/b,'ratio',a/b,'paired median ms and bootstrap interval',np.median(delta)*1e3,ci*1e3,flush=True)
    if device=='cuda': print('process allocated peaks', [max(x) for x in peaks])


if __name__=='__main__': main(int(sys.argv[2]) if len(sys.argv)>2 else 128,int(sys.argv[3]) if len(sys.argv)>3 else 5454,sys.argv[4] if len(sys.argv)>4 else 'cpu',sys.argv[5:]==['owner-width'])
