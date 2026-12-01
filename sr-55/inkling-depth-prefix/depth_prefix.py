"""Inference-only for the supplied Inkling reference; return per-depth BF16 hidden states."""
import torch


@torch.no_grad()
def depth_hidden(M, net, ids, cu, depths=(3,5)):
    depths=tuple(depths)
    if not depths or any(type(d)!=int or d<1 for d in depths) or tuple(sorted(set(depths)))!=depths:
        raise ValueError('depths must be increasing positive integers')
    c=net.c;eps=c['eps'];start,end=c['loop_start'],c['loop_end']
    meta=(*M.build_doc_meta(cu,ids.numel(),c['log_scaling_n_floor'],c['log_scaling_alpha']),cu)
    h=M.rms_norm(net.embed(ids),net.embed_norm,eps).to(torch.bfloat16);blocks=[]
    def visit(blk,h,blocks,msg=None):
        h,new=blk(h,blocks,msg,meta)
        return h,blocks if new is None else [*blocks,new]
    for blk in net.layers[:start]:h,blocks=visit(blk,h,blocks)
    pre,base=h,blocks;out={}
    for d in range(1,depths[-1]+1):
        msgs=None if d==1 else M.message_attn_res_all(blocks[len(base)+1:],h,net.message_queries,eps)
        h,blocks=pre,base
        for i,blk in enumerate(net.layers[start:end]):h,blocks=visit(blk,h,blocks,None if msgs is None else msgs[i].unbind(0))
        if d in depths:
            hc,bc=h,blocks
            for blk in net.layers[end:]:hc,bc=visit(blk,hc,bc)
            out[d]=M.rms_norm_f32(M._BLOCK_AR(bc,hc,net.final_input_query,eps),net.norm,eps).to(torch.bfloat16)
    return out
