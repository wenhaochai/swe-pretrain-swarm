"""Freeze one gain family only, after normal initialization and before optimizer construction."""
import hashlib
import torch
from verify import _VALUES, _names, _gains

KEY = {'freeze_attention':'post_attn_scale', 'freeze_ffn':'post_mlp_scale'}

def state_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b'\0'+str((v.dtype,tuple(v.shape))).encode()+b'\0'); h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()

def freeze(m,arm):
    params=dict(m.named_parameters()); names=_names(m); ref={}
    assert names==_gains(params) and not _gains(dict(m.named_buffers()))
    for k in sorted(names):
        path,key=k.rsplit('.',1); p=params[k]
        assert p.requires_grad and p.grad is None and p.dtype==torch.float32 and p.shape==(64,) and torch.equal(p,torch.full_like(p,_VALUES[key]))
        if key==KEY[arm]:
            layer=m.get_submodule(path); ref[k]=p.detach().clone(); delattr(layer,key); layer.register_buffer(key,p.detach(),persistent=True)
    assert len(ref)==12 and set(dict(m.named_parameters()))==set(params)-set(ref)
    return ref

def guard(m,opt,ref):
    p=dict(m.named_parameters()); b=dict(m.named_buffers()); active=_names(m)-set(ref)
    assert set(ref)==_gains(b) and active==_gains(p) and len(active)==12 and opt.model is m
    for k,v in ref.items():
        path,key=k.rsplit('.',1); assert key not in m.get_submodule(path)._non_persistent_buffers_set
        assert not b[k].requires_grad and b[k].grad is None and torch.equal(b[k],v)
    adam=[id(v) for v in opt.adam_params]; all_ids=adam+[id(v) for v in opt.muon_params]+[id(opt.head)]
    assert sorted(all_ids)==sorted(map(id,p.values())) and sorted(adam)==sorted(id(v) for g in opt.adam.param_groups for v in g['params'])
    assert set(map(id,opt.adam.state))<=set(adam) and all(id(p[k]) in adam and p[k].requires_grad for k in active)
    if opt.t: assert all('exp_avg' in opt.adam.state[p[k]] and opt.adam.state[p[k]]['step'].item()==opt.t for k in active)

def gradients(m,ref):
    p=dict(m.named_parameters()); v={k:float(p[k].grad.abs().max()) for k in sorted(_names(m)-set(ref))}
    assert all(0<x<float('inf') for x in v.values()) and all(m.get_buffer(k).grad is None for k in ref)
    return v

def movement(m,ref):
    p=dict(m.named_parameters()); v={k:float((p[k].detach()-_VALUES[k.rsplit('.',1)[1]]).abs().max()) for k in sorted(_names(m)-set(ref))}
    assert all(0<x<float('inf') for x in v.values()); return v

def backward_hash(m,*tensors):
    h=hashlib.sha256(); items=[(k,p.grad) for k,p in sorted(m.named_parameters()) if k not in _names(m)]
    for k,v in items+list(zip(('hidden','logits','loss','head_gradient'),tensors)):
        h.update(k.encode()+b'\0');h.update(b'None' if v is None else v.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()
