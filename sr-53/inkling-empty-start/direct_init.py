"""Direct-destination adaptation of owner inkling_2_mini/model.py init_weights."""
import math
import torch
from torch import nn

@torch.no_grad()
def init_weights(self, seed: int):
    if torch.get_default_dtype() != torch.float32 or any(p.dtype != torch.float32 or not p.is_contiguous() for p in self.parameters()):
        raise ValueError("expected contiguous FP32 Inkling parameters and FP32 default dtype")
    if self.embed.weight.data_ptr() == self.lm_head.weight.data_ptr():
        raise ValueError("expected untied embedding and head")
    g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

    def tn(t):
        return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

    D = self.c["hidden"]
    sconv_std = self.c.get("sconv_init_std", 0.02)
    z = tn(self.lm_head.weight)
    torch.div(z, D, out=self.embed.weight)
    z.div_(math.sqrt(D))

    self.embed_norm.fill_(1.0)
    self.norm.fill_(1.0)
    self.final_input_query.zero_()
    self.message_queries.zero_()

    for blk in self.layers:
        for m in blk.modules():
            if isinstance(m, nn.Linear):
                tn(m.weight).div_(math.sqrt(m.weight.shape[1]))
        if blk.attn_res_query is not None:
            blk.attn_res_query.zero_()
        blk.mlp_res_query.zero_()
        if blk.is_sliding:
            blk.input_layernorm.fill_(1.0)
            tn(blk.k_sconv).mul_(sconv_std)
            tn(blk.v_sconv).mul_(sconv_std)
        else:
            blk.q_input_layernorm.fill_(1.0)
            blk.k_input_layernorm.fill_(1.0)
            blk.v_input_layernorm.fill_(1.0)
            blk.k_sconv_static.zero_()
            blk.v_sconv_static.zero_()
        blk.post_attention_layernorm.fill_(1.0)
        blk.q_scale.fill_(1.0)
        blk.rel_scale.fill_(1.0)
        tn(blk.post_attn_sconv).mul_(sconv_std)
        tn(blk.post_mlp_sconv).mul_(sconv_std)
