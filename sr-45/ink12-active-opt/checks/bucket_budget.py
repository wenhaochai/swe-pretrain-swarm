"""Count production optimizer storage and collective inputs without allocating H100 tensors."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch


def measure(model, path, world):
    spec = importlib.util.spec_from_file_location('optimizer', path / 'optim_zero1.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Production uses BF16 gathered weights. Meta context avoids allocating real optimizer buffers.
    with torch.device('meta'), patch.dict('os.environ', NANOTB_CPU_BF16_TEST='1'):
        opt = module.ShardedInklingMuonH(model, rank=0, world=world)
    buffers = {}
    for name in ('P_sh', 'buf_sh', 'v_bufs', 'valid_mask_sh', 'w_act_tot', 'g_tot_buf', 'g_sh_buf'):
        buffers[name] = sum(v.numel() * v.element_size() for v in getattr(opt, name).values())
    adam_bytes = opt.adam_flat_numel * 4
    return dict(muon_matrices=len(opt.muon_params), muon_parameters=sum(p.numel() for p in opt.muon_params),
                muon_padded_matrices=sum(map(len,opt.padded_idx.values())), non2d=sum(p.numel() for p in opt.non_2d),
                muon_buffers_bytes=buffers, adam_gradient_and_two_moments_bytes=3*adam_bytes,
                selected_resident_bytes=sum(buffers.values())+3*adam_bytes,
                collective_tensor_bytes=dict(fp32_reduce_scatter_input=buffers['g_tot_buf'],
                                             bf16_all_gather_output=buffers['w_act_tot'], fp32_flat_allreduce=adam_bytes))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--world', type=int, default=8)
    args = p.parse_args()
    sys.path.insert(0, str(args.candidate.resolve()))
    from model import Inkling2Mini
    with torch.device('meta'):
        model = Inkling2Mini()
    print(json.dumps({name:measure(model,path,args.world) for name,path in
                      [('parent',args.parent),('candidate',args.candidate)]},indent=2))
