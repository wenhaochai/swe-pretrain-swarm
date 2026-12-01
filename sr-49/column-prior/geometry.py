"""A second rotary axis measuring column in rendered source rather than token count."""
import re
import numpy as np
import torch

_GUTTER = re.compile(rb'(?:\r?\n)?[ ]*\d+\t')
_ESC = re.compile(rb'\\{1,2}([nrt"\\])')
_UNESC = {b'n':b'\n', b'r':b'\r', b't':b'\t', b'"':b'"', b'\\':b'\\'}


def make_tables(tok):
    widths = np.zeros((tok.vocab_size,2),np.int32)
    for i, raw in enumerate(tok.pb):
        if _GUTTER.fullmatch(raw):
            decoded = b'\n'
        else:
            decoded = _ESC.sub(lambda m:_UNESC[m[1]],raw)
        if raw in {b'<tool_response>', b'<think>', b'<tool_call>', b'<|eot_id|>'}:
            decoded=b'\n'
        if b'\n' in decoded or b'\r' in decoded:
            widths[i] = len(decoded), len(decoded) - max(decoded.rfind(b'\n'),decoded.rfind(b'\r'))-1
        else:
            widths[i] = len(decoded), -1
    return torch.from_numpy(widths)


def source_columns(tables, ids, keep):
    v = tables[ids]
    advance, suffix = v.unbind(-1)
    total = advance.cumsum(0,dtype=torch.int32)
    # Since advance is nonnegative and >= suffix, the most recent reset is
    # also the maximum reset offset. For a new document reset before its first token.
    reset = torch.where(suffix>=0,total-suffix,torch.where(keep,0,total-advance))
    return total-reset.cummax(0).values


def tables_for_phase(device, d):
    slots = torch.arange(d,device=device)%(d//2)
    # Four high/mid-frequency pairs interleaved with unmodified ordinary RoPE.
    selected=(slots%4==1)
    freq=1./(4.**(slots//4).float())
    p=torch.arange(1025,device=device,dtype=torch.float32)[:,None]*freq
    return p.cos(),p.sin(),selected


def rotate(model,ids,keep,cos,sin):
    cols=source_columns(model.col_width,ids,keep).clamp_max(1024).long()
    cc=model.col_cos[cols]; cs=model.col_sin[cols]; mask=model.col_mask
    return torch.where(mask,cc,cos),torch.where(mask,cs,sin)
