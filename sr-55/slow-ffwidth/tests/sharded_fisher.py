"""Compare three-rank padded ZeRO CPU/Gloo direct-gradient step vs unsharded ordinary-gradient reference. No GPU."""
import importlib.util, os, sys
from pathlib import Path
assert sys.flags.isolated; sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_CPU_BF16_TEST='1',NANOTB_TRITON_CPU='0')
import torch, torch.distributed as d, torch.multiprocessing as mp
torch.set_num_threads(1)
for n in ('rendercopy','triton_kernels','model','optim_zero1'):
    sp=importlib.util.spec_from_file_location(n,Path(sys.argv[1]).resolve()/(n+'.py')); mod=importlib.util.module_from_spec(sp); sys.modules[n]=mod; sp.loader.exec_module(mod)
import model as M, optim_zero1 as O

def worker(rank,url):
    w=3; d.init_process_group('gloo',rank=rank,world_size=w,init_method=url)
    c=dict(M.CONFIG,layers=20,hidden=32,heads=4,kv_heads=4,mlp_dim=64,vocab=79)
    m=M.MHGAU(c); opt=O.ShardedSplitMuonH(m,rank=rank,world=w)
    mr=M.MHGAU(c); ref=O.ShardedSplitMuonH(mr); assert any(opt.has_padding.values()) and opt.head_has_pad
    # Different per-rank integer-coded gradients have *exact* BF16 arithmetic;
    # use FP32, exact mean as the independent single-rank oracle.
    g=torch.Generator().manual_seed(551); vals={n:torch.randint(-8,9,p.shape,generator=g).float()/128 for n,p in m.named_parameters()}
    with torch.no_grad():
        for p,pr in zip(m.parameters(),mr.parameters()): assert torch.equal(p,pr)
        for i,b in enumerate(m.layers):
            a,o,gu,down=opt.bf16_layer_views[i]; s={k:vals[f'layers.{i}.w_{k}.weight']*(rank+1) for k in ('u','v','q','k','o','up','gate','down')}
            a.grad=torch.cat([s[k] for k in ('u','v','q','k')]).bfloat16(); o.grad=s['o'].bfloat16(); gu.grad=torch.cat([s['gate'],s['up']]).bfloat16(); down.grad=s['down'].bfloat16()
        opt.w_ve_all_leaf.grad=(torch.cat([vals[f'layers.{i}.w_ve.weight'] for i in range(20)])*(rank+1)).bfloat16()
        nmap={id(p):n for n,p in m.named_parameters()}; rmap={id(p):n for n,p in mr.named_parameters()}
        for p in opt.adam_params: p.grad.copy_(vals[nmap[id(p)]]*(rank+1))
        for p in ref.adam_params+ref.muon_params: p.grad=vals[rmap[id(p)]]*2
        gh=vals['lm_head.weight']*2
        h=opt.step(.009,.0007,gh,[]); hr=ref.step(.009,.0007,gh,[]); row = opt.sync_fp32_to_model(); expected = ref.sync_fp32_to_model()
        assert row.dtype == torch.float32 and row.shape == (c['vocab'],)
        assert torch.isfinite(row).all() and (row > 0).all()
        torch.testing.assert_close(row, expected, atol=0, rtol=0)
        sys.path[:0] = [str(Path(sys.argv[1]).resolve()), '/task']
        from train import build_head_fisher_precond
        prior = build_head_fisher_precond(row, opt.cum_b2_head)
        refprior = build_head_fisher_precond(expected, ref.cum_b2_head)
        assert torch.equal(prior, refprior) and torch.isfinite(prior).all()
        assert (prior > 0).all() and (prior <= 1).all()
        for k, v in hr.items(): torch.testing.assert_close(h[k],v,atol=1e-6,rtol=2e-6,msg=k)
        ms=m.state_dict(); rs=mr.state_dict(); worst=max((ms[k]-rs[k]).abs().max().item() for k in rs)
        for k in ms: torch.testing.assert_close(ms[k],rs[k],atol=2e-6,rtol=2e-6,msg=k)
        print('rank',rank,'padded groups',list(opt.has_padding.values()),'head rows',opt.head_valid_rows,'max abs parameter diff',worst,'PASS',flush=True)
    d.destroy_process_group()
if __name__=='__main__':
    path=f'/workspace/hybrid_grad_rdzv_{os.getpid()}'
    try: mp.start_processes(worker,args=('file://'+path,),nprocs=3,start_method='fork')
    finally: Path(path).unlink(missing_ok=True)
