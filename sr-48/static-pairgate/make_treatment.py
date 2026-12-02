"""Build treatment from the reviewed static control. Usage: python -I make_treatment.py NEW_DIR"""
from pathlib import Path
import shutil
import sys


def replace_once(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError(f"unexpected control source near {needle[:80]!r}")
    return text.replace(needle, replacement)


def change_model(text):
    anchor = '    _POST = torch.compile(gau_post, **kw)\n'
    text = replace_once(text, anchor, anchor + """

def _pair_gate(av, alpha):
    # One cosine per adjacent pair, independently for each token. Two scales
    # per pair (one per head); neither the attention mask nor V is altered.
    n, h, d = av.shape
    pairs = av.float().reshape(n, h // 2, 2, d)
    cosine = F.cosine_similarity(pairs[:, :, 0], pairs[:, :, 1], dim=-1, eps=1e-6)
    scale = 1 + cosine[:, :, None] * alpha.reshape(1, h // 2, 2)
    return (pairs * scale[..., None]).reshape_as(av).to(av.dtype)


# Fuse FP32 intermediates on CUDA instead of saving multiple FP32 copies
# of every head vector. Keep a directly testable reference for CPU.
_pair_gate_cuda = torch.compile(_pair_gate, fullgraph=True, dynamic=True)
""")
    anchor = '        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)\n'
    text = replace_once(text, anchor, """        if self.window < 0:
            if H % 2:
                raise ValueError("full-attention pair gate requires an even head count")
            self.pair_alpha = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("pair_alpha", None)

""" + anchor)
    anchor = '            self.register_parameter("post_mlp_layernorm", None)\n'
    text = replace_once(text, anchor, anchor + """
    def gate_attention_value(self, av):
        if self.pair_alpha is None:
            return av
        gate = _pair_gate_cuda if av.is_cuda else _pair_gate
        return gate(av, self.pair_alpha)
""")
    anchor = '        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)\n'
    text = replace_once(text, anchor, anchor + """        av = self.gate_attention_value(av)
""")
    anchor = '            blk.ve_gate.zero_()\n'
    text = replace_once(text, anchor, """            if blk.pair_alpha is not None:
                blk.pair_alpha.zero_()
""" + anchor)
    anchor = '                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)\n'
    text = replace_once(text, anchor, anchor + """                av = blk.gate_attention_value(av)
""")
    return text


def change_optim_zero1(text):
    anchor = '            fast_p.extend([blk.x0_scale, blk.ve_gate])\n'
    text = replace_once(text, anchor, """            if blk.pair_alpha is not None:
                base_1d.append(blk.pair_alpha)
""" + anchor)
    return text


def build(dest):
    control = Path(__file__).resolve().parent / 'control'
    edits = {'model.py': change_model, 'optim_zero1.py': change_optim_zero1}
    transformed = {name: change((control / name).read_text()) for name, change in edits.items()}
    shutil.copytree(control, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, text in transformed.items():
        (dest / name).write_text(text)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
