"""Prepare ONLY a dedicated immutable Inkling2Mini eval instance after load_state_dict."""
import torch
from torch import nn


@torch.no_grad()
def prepare_trunk(model):
    if model.training:
        raise ValueError('expected a dedicated static scorer in eval mode')
    targets = []
    for b in model.layers:
        targets.extend(getattr(b,k) for k in ('q_proj','k_proj','v_proj','sink_proj','rel_linear','o_gate_proj','o_proj','gate_proj','up_proj','down_proj'))
        if not b.is_sliding:
            targets.extend((b.k_sconv_proj,b.v_sconv_proj))
        if b.is_loop_layer:
            targets.extend(getattr(b,k).down_proj for k in ('q_msg_gate','k_msg_gate','v_msg_gate','mlp_msg_gate'))
    # Deliberate allow-list: rel_proj and the two message gate expansions use FP32.
    if not all(isinstance(m,nn.Linear) and m.bias is None and m.weight.dtype in (torch.float32,torch.bfloat16) for m in targets):
        raise ValueError('unsupported Inkling block layout or precision')
    for m in targets:
        if m.weight.dtype != torch.bfloat16:
            m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16),requires_grad=False)
    return model
