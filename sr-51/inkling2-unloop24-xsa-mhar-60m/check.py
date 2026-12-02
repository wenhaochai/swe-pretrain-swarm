"""Offline control checks; --sm90 additionally compiles the production CE without a GPU."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

recipe = Path(__file__).resolve().parent / 'recipe'
sys.path.insert(0, str(recipe))
import train as T
from nanotb.judge import read_speedrun_budget


def check():
    sys.argv = ['train.py', '--data', 'unused', '--out', 'unused']
    a = T.parse()
    assert read_speedrun_budget(recipe) == (3600., True)
    assert json.loads((recipe / 'budget.json').read_text())['test_time_adaptation'] is False
    assert (a.target_train_wall, a.post_reserve_s, a.max_steps) == (3420., 60., 0)
    cfg = T._build_inkling_cfg(a, a.target_vocab, 32757, 32758, a.seq_len)
    with torch.device('meta'):
        m = T.M.Inkling2Mini(cfg)
    assert (len(m.layers), cfg['loop_num_passes'], cfg['hidden'], cfg['seq_len']) == (24,1,1024,32768)
    assert not any('message' in k for k, _ in m.named_parameters())
    assert [i for i, b in enumerate(m.layers) if not b.is_sliding] == [5,11,17,23]
    assert (cfg['sliding_window_size'],cfg['sconv_kernel_size'],cfg['d_rel'],cfg['n_layers_per_attn_res_block']) == (1024,4,16,3)
    n = sum(p.numel() for p in m.parameters()); print('production parameters', n)
    def lr(t): return T.clock_wsd_schedule(100,t,1.,wsd_decay=a.wsd_decay,min_lr_frac=a.min_lr_frac)[0]
    assert a.crit_batch_exp == 0
    assert T.clock_wsd_schedule(100,.83,1.,batch_mult=2,stage_steps=32,crit_batch_exp=a.crit_batch_exp)[0] == lr(.83)
    assert abs(lr(.61) - (lr(.22)+lr(1.))/2) < 1e-7
    tok = T.np.array([0,1,1,2,2,2,2]); offsets = T.np.array([[0,3],[3,7]])
    b = T.fit_bias(tok, offsets, 3, 0, {1}); counts = torch.tensor([0.,2.,0.]).log1p(); torch.testing.assert_close(b,counts-counts.mean())
    torch.manual_seed(630); V,D,N=37,12,17; device=torch.device('cpu'); bias=torch.randn(V)
    W = torch.randn(V,D,requires_grad=True); h = torch.randn(N,D,requires_grad=True)
    w = torch.rand(N); w[:2]=0; tgt = torch.arange(N)%V; conj = (tgt+1)%V; conj[::3]=-1; conj[1::7]=tgt[1::7]; mask=(w>.3).float()
    for beta in [0.,.1]:
        h.grad=W.grad=None
        ws=T.CK.DenseBF16CEWorkspace(5,V,D,device,marginal_bias=bias); stats=[None,None]
        loss=T.CK.FusedDenseBF16CE.apply(h,W.detach(),tgt,w,mask,w.sum(),None,1.,ws,None,None,stats,conj,beta,True)
        loss.backward(); got_h=h.grad.clone(); h.grad=None
        logits=T.M.head_logits(h@W.T,bias); logp=logits.log_softmax(-1)
        a1=F.nll_loss(logp,tgt,reduction='none'); a2=F.nll_loss(logp,conj.clamp(min=0),reduction='none'); ref=(w*torch.where((conj>=0)&(tgt!=conj),a1*(1-beta)+a2*beta,a1)).sum()/w.sum();ref.backward()
        for x,y in [(loss,ref),(stats[0],(mask*a1).sum()),(got_h,h.grad),(ws.gW_fp32,W.grad)]: torch.testing.assert_close(x,y,atol=3e-6,rtol=2e-5)
    print('config, WSD, marginal, weighted/conjugate CE loss, stats, dH and dW: PASS')


def offline_sm90():
    from cuda.bindings import nvrtc as n
    ck=T.CK
    src=b'constexpr int VOCAB_SIZE=32768,BLOCK_SIZE=256,SMEM_ELEMS=32768,MIN_BLOCKS=3;\n'+ck._DENSE_CE_ONLINE_BF16_INPLACE_SOURCE.encode()
    err,p=n.nvrtcCreateProgram(src,b'ce.cu',0,[],[]); assert not err,err
    opts=[b'--gpu-architecture=sm_90',b'--use_fast_math']+[b'-I'+i.encode() for i in ck._ensure_cuda_include_dirs()]
    err,=n.nvrtcCompileProgram(p,len(opts),opts)
    if err:
        _,sz=n.nvrtcGetProgramLogSize(p); log=b' '*sz; n.nvrtcGetProgramLog(p,log); raise RuntimeError(log.decode())
    err,size=n.nvrtcGetCUBINSize(p); assert not err and size>0; n.nvrtcDestroyProgram(p)
    print('SM90 CUDA CE offline CUBIN bytes:',size)


if __name__=='__main__':
    compile_sm90 = '--sm90' in sys.argv
    check()
    if compile_sm90: offline_sm90()
