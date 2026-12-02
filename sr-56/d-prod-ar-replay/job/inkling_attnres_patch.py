"""Reversible one-pass training path for sr-69/exp08 @ 89eb75f5.

Call install(model_module, compile_mlps=...) AFTER model_module.compile_blocks()
(if using compilation) and before GPU preflight. See WIRING.md.
"""
import torch
import torch.nn.functional as F

import inkling_attnres_v2 as ar


def _eligible(model, ids, n_passes):
    return model.training and torch.is_grad_enabled() and n_passes == 1 and ids.is_cuda


def install(mod, compile_mlps=True):
    """Select v2 only inside eligible hidden calls. Return an idempotent undo().

    Installs on the supplied model module's class (also covers preflight models).
    No parameter, state_dict, config, or stock compiled-function changes.
    """
    cls = mod.Inkling2Mini
    original = cls.hidden
    if getattr(original, '_inkling_onepass_v2', False):
        raise RuntimeError('AttnRes v2 already installed on this model class')

    slide_pre, full_pre, attn_post = mod._SLIDE_PRE, mod._FULL_PRE, mod._ATTN_POST
    attn = mod._block_attn  # production dispatcher, incl. precomputed bounds
    ckpt = mod.grad_ckpt
    softcap, sconv = mod.softcap, mod.static_sconv

    # Separate code object: never change the input contract of _MLP_POST.
    def mlp_tail(h, wg, wu, wd, sw, s1, s2, s3, gate_cap, up_cap):
        gate = F.linear(h, wg.to(torch.bfloat16)).float()
        up = F.linear(h, wu.to(torch.bfloat16)).float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
        out = F.linear(act, wd.to(torch.bfloat16))
        # Preserve the stock compile boundary before the FP32 residual addition.
        return sconv(out, sw, s1, s2, s3).float()

    mlp = torch.compile(mlp_tail) if compile_mlps else mlp_tail

    def pre(b, h, blocks, log_scale, s1, s2, s3):
        if b.is_sliding:
            x = ar.block_attn_res_rms_norm(blocks, h, b.attn_res_query, b.input_layernorm, b.eps, h.dtype)
            q, k, v, rel, sinks = slide_pre(
                x, x, x, b.q_proj.weight, b.q_scale, b.k_proj.weight, b.k_sconv,
                b.v_proj.weight, b.v_sconv, b.sink_proj.weight, b.rel_linear.weight, b.rel_scale,
                s1, s2, s3, b.H, b.KV, b.hd, b.d_rel, b.qk_clip, b.rel_clip, b.eps,
            )
        else:
            x, k_in, v_in = ar.block_attn_res_rms_norm_3way(
                blocks, h, b.attn_res_query, b.q_input_layernorm, b.k_input_layernorm,
                b.v_input_layernorm, b.eps, h.dtype,
            )
            q, k, v, rel, sinks = full_pre(
                x, k_in, v_in, b.q_proj.weight, b.q_scale, b.k_proj.weight,
                b.k_sconv_static, b.k_sconv_proj.weight, b.v_proj.weight, b.v_sconv_static,
                b.v_sconv_proj.weight, b.sink_proj.weight, b.rel_linear.weight, b.rel_scale,
                log_scale, s1, s2, s3, b.H, b.KV, b.hd, b.d_rel, b.qk_clip, b.rel_clip, b.eps,
            )
        return x, q, k, v, rel, sinks

    def post(b, out, x, h, blocks, s1, s2, s3):
        residual = attn_post(out, x, b.o_gate_proj.weight, b.o_proj.weight, b.post_attn_sconv, s1, s2, s3)
        if b.is_block_boundary:
            nbr = ar.unweighted_rms_norm_bf16(h, b.eps, h.dtype)
            blocks = (*blocks, nbr)
        else:
            nbr = None
            residual = h.float() + residual
        m = ar.block_attn_res_rms_norm(blocks, residual, b.mlp_res_query, b.post_attention_layernorm,
                                      b.eps, torch.bfloat16)
        m_f32 = mlp(m, b.gate_proj.weight, b.up_proj.weight, b.down_proj.weight,
                    b.post_mlp_sconv, s1, s2, s3, b.gate_cap, b.up_cap)
        return (residual + m_f32).to(h.dtype), nbr

    def block(b, h, blocks, meta, split=False):
        ds, de, scale, s1, s2, s3, cu, bsl, bfl = meta
        if split:
            x, q, k, v, rel, sinks = ckpt(pre, b, h, blocks, scale, s1, s2, s3, use_reentrant=False)
        else:
            x, q, k, v, rel, sinks = pre(b, h, blocks, scale, s1, s2, s3)
        out = attn(b, q, k, v, rel, sinks, ds, de, cu, bsl, bfl)
        if split:
            return ckpt(post, b, out, x, h, blocks, s1, s2, s3, use_reentrant=False)
        return post(b, out, x, h, blocks, s1, s2, s3)

    def hidden(self, ids, cu_seqlens, max_seqlen=0, num_passes=None):
        c = self.c
        n_passes = c['loop_num_passes'] if num_passes is None else int(num_passes)
        if not _eligible(self, ids, n_passes):
            return original(self, ids, cu_seqlens, max_seqlen, num_passes)
        eps, n = c['eps'], ids.numel()
        ds, de, scale, s1, s2, s3 = mod.build_doc_meta(cu_seqlens, n, c['log_scaling_n_floor'], c['log_scaling_alpha'])
        bsl = bfl = None
        if mod._use_triton_kernels(ids):
            bsl, bfl = mod.precompute_attn_bounds(ds, de, n, int(c['sliding_window_size']), True)
        meta = (ds, de, scale, s1, s2, s3, cu_seqlens, bsl, bfl)

        x = self.embed(ids)
        if self.emb_drop_p > 0:
            x = F.dropout(x, p=self.emb_drop_p, training=True)
        # Stock rms_norm casts back to the embedding dtype before .to(bfloat16).
        # For FP32 embeddings emit BF16 directly, with the same single rounding.
        od = torch.bfloat16 if x.dtype == torch.float32 else x.dtype
        h = ar.rms_norm_bf16(x, self.embed_norm, eps, od).to(torch.bfloat16)
        del x

        blocks = ()  # immutable snapshots, including for deferred checkpoint replay
        for i, b in enumerate(self.layers):
            checkpointed = c['loop_start'] <= i < c['loop_end'] and c.get('checkpoint_loop', True)
            if checkpointed and not c.get('split_checkpoint_loop', True):
                h, nbr = ckpt(block, b, h, blocks, meta, use_reentrant=False)
            else:
                h, nbr = block(b, h, blocks, meta, split=checkpointed)
            if nbr is not None:
                blocks = (*blocks, nbr)
        od = torch.bfloat16 if ids.is_cuda else torch.float32
        return ar.block_attn_res_rms_norm(blocks, h, self.final_input_query, self.norm, eps, od)

    hidden._inkling_onepass_v2 = True
    cls.hidden = hidden
    active = True

    def undo():
        nonlocal active
        if active:
            if cls.hidden is not hidden:
                raise RuntimeError('Inkling2Mini.hidden was replaced after install; refusing to overwrite it')
            cls.hidden = original
            active = False

    return undo
