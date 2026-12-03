"""Run with python -I -B check_factor.py VERIFIED_PARENT_DIR VERIFIED_CANDIDATE_DIR."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(parent, child):
    torch.set_num_threads(1)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert {p.name for p in parent.iterdir() if p.is_file()} == {p.name for p in child.iterdir() if p.is_file()}
    assert [p.name for p in parent.iterdir() if p.is_file() and p.read_bytes() != (child/p.name).read_bytes()] == ['model.py']
    assert hashlib.sha256((parent/'model.py').read_bytes()).hexdigest() == 'c9d2c261e9a794921739817e881f1df77304bfb301388028d0478638847f3344'
    par = load(parent/'model.py', 'parent439')
    cand = load(child/'model.py', 'candidate439')
    train = load(child/'train.py', 'candidate_train')
    sys.argv = ['train.py', '--data', '/unused', '--out', '/unused']
    a = train.parse(); cfg = train._build_inkling_cfg(a, a.target_vocab, 32757, 32758, a.seq_len)
    assert (cfg['layers'],cfg['hidden'],cfg['inter'],cfg['heads'],cfg['kv_heads'],cfg['head_dim'],cfg['loop_num_passes'],cfg['n_layers_per_attn_res_block'],cfg['checkpoint_loop'],cfg['use_canon_d']) == (12,1280,3840,20,5,64,1,6,False,True)
    assert train._inkling_layer_windows(a) == ([1024]*5+[-1])*2
    cfg.update(vocab=128,hidden=32,inter=96,mlp_dim=96,heads=4,kv_heads=1,head_dim=8,d_rel=4,rel_extent=12,sliding_window_size=12,bos_id=126,eos_id=127)
    ids = torch.tensor([[3,8,2,7,127,3,2,7,1,15,120,127,3,6,5,8,10,20,4,11,1,1,7,5,8,12,3]])
    cu,mx=par.doc_boundaries(ids,127)
    def fresh(m):
        torch.manual_seed(53); net=m.Inkling2Mini(dict(cfg)); r0=torch.get_rng_state().clone(); net.reset_parameters(37); return net, r0, torch.get_rng_state().clone()
    b,r0,r1=fresh(par); c,s0,s1=fresh(cand)
    assert torch.equal(r0,s0) and torch.equal(r1,s1)
    bs=b.state_dict(); cs=c.state_dict(); common=dict(b.named_parameters()); cp=dict(c.named_parameters())
    expected={f'layers.{i}.post_{j}_scale' for i in range(12) for j in ('attn','mlp')}
    assert set(cs)==set(bs)|expected and set(cp)-set(common)==expected and all(torch.equal(x,cs[n]) for n,x in bs.items())
    init=lambda n: 2.0 if n.endswith('attn_scale') else 0.5
    for n in expected:
        assert cp[n].dtype==torch.float32 and cp[n].shape==(32,) and cp[n].eq(init(n)).all()
    # Reinitialization must restore the factor without disturbing parent initialization.
    with torch.no_grad():
        for n in expected: cp[n].zero_()
    c.reset_parameters(37)
    assert all(cp[n].eq(init(n)).all() for n in expected)
    assert all(torch.equal(x,c.state_dict()[n]) for n,x in bs.items())
    def run(net,checkpoint):
        net.train(); net.c['checkpoint_loop']=checkpoint; net.zero_grad(set_to_none=True)
        h=net.hidden(ids.reshape(-1),cu,mx); logits=torch.nn.functional.linear(h, net.lm_head.weight,net.effective_bias()); loss=(logits*torch.linspace(-1,1,128)).square().mean(); loss.backward()
        return h.detach(),logits.detach(),{n:p.grad.detach().clone() for n,p in net.named_parameters() if p.grad is not None}
    for unit in (True,False):
        with torch.no_grad():
            for n in expected: cp[n].fill_(1 if unit else init(n))
        for net in (b,c):
            net.eval()
        with torch.no_grad():
            # Exercise the actual scorer's logits entrypoint, including no-grad trunk dispatch.
            bp=par._M(b,None,'cpu',64).logits(ids); cpred=cand._M(c,None,'cpu',64).logits(ids)
            assert torch.equal(bp,cpred)==unit
        direct=run(c,False); split=run(c,True)
        assert torch.equal(direct[0],split[0]) and torch.equal(direct[1],split[1]) and direct[2].keys()==split[2].keys() and all(torch.equal(g,split[2][n]) for n,g in direct[2].items())
        for trial in (direct,split):
            assert all(trial[2][n].isfinite().all() and trial[2][n].abs().sum()>0 for n in expected)
        if unit:
            for ck,trial in ((False,direct),(True,split)):
                ref=run(b,ck); assert torch.equal(ref[0],trial[0]) and torch.equal(ref[1],trial[1])
                assert ref[2].keys()==trial[2].keys()-expected and all(torch.equal(g,trial[2][n]) for n,g in ref[2].items())
    opt=train.OZ.ShardedInklingMuonH(c, rank=0,world=1,head_row_eq=a.head_row_eq,head_bias_wd=a.head_bias_wd,wd_emb=a.wd_emb,canon_d_lr_scale=a.canon_d_lr_scale)
    for n in expected:
        p=cp[n]; groups=[g for g in opt.adam.param_groups for q in g['params'] if q is p]
        assert len(groups)==1 and (groups[0]['lr_scale'],groups[0]['weight_decay'])==(1.,0.) and any(q is p for q in opt.non_2d)
        assert not any(q is p for q in opt.muon_params+opt.canon_d_params) and p.grad.untyped_storage().data_ptr()==opt.adam_flat_buf.untyped_storage().data_ptr()
    print(json.dumps(dict(shared_tensors=len(bs),shared_gradients=len(ref[2]),gain_vectors=len(expected),production_added=24*1280,unit_hidden_logits_and_shared_gradients='bitwise',direct_split_all_gradients='bitwise',scorer_unit_logits='bitwise',optimizer='flat non-2D AdamW, lr_scale=1 wd=0',initialization='same global RNG and shared state')))


if __name__=='__main__': main(*(Path(p).resolve() for p in sys.argv[1:]))
