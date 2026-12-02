"""Build GlobAV treatment from the reviewed static control. Usage: python -I make_treatment.py NEW_DIR"""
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

def _layer_window(c: dict, idx: int) -> int:
    sched = c.get("window_schedule")
    if sched:
        w_raw = int(sched[idx % len(sched)])
        return -1 if (w_raw < 0 or idx == c["layers"] - 1) else w_raw
    pat = c.get("window_pattern", "SSSL").upper()
    is_long = (pat[idx % len(pat)] == "L") or (idx == c["layers"] - 1)
    return -1 if is_long else int(c.get("short_window", -1))
""")

    anchor = '        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)\n'
    text = replace_once(text, anchor, """        has_prior_glob = any(_layer_window(c, prev_i) < 0 for prev_i in range(layer_idx))
        if has_prior_glob:
            self.glob_av_mix = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("glob_av_mix", None)

""" + anchor)

    anchor = '            self.register_parameter("post_mlp_layernorm", None)\n'
    text = replace_once(text, anchor, anchor + """
    def mix_global_av(self, av, prev_glob_av):
        if self.glob_av_mix is not None and prev_glob_av is not None:
            av = av + self.glob_av_mix.view(1, self.H, 1).to(av.dtype) * prev_glob_av
        next_glob_av = av if self.window < 0 else prev_glob_av
        return av, next_glob_av
""")

    anchor = '    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):\n'
    text = replace_once(
        text,
        anchor,
        '    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int, prev_glob_av=None, return_glob_av: bool = False):\n',
    )

    anchor = '        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)\n'
    text = replace_once(text, anchor, anchor + '        av, next_glob_av = self.mix_global_av(av, prev_glob_av)\n')

    anchor = """            return x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
        return x_mid
"""
    text = replace_once(text, anchor, """            out_x = x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
            return (out_x, next_glob_av) if return_glob_av else out_x
        return (x_mid, next_glob_av) if return_glob_av else x_mid
""")

    anchor = '            blk.ve_gate.zero_()\n'
    text = replace_once(text, anchor, """            if blk.glob_av_mix is not None:
                blk.glob_av_mix.zero_()
""" + anchor)

    anchor = '            for i, blk in enumerate(self.layers):\n                sk_mask = sink_global if blk.window < 0 else sink_loc\n'
    text = replace_once(
        text,
        anchor,
        '            prev_glob_av = None\n' + anchor,
    )

    anchor = '                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)\n'
    text = replace_once(text, anchor, anchor + '                av, prev_glob_av = blk.mix_global_av(av, prev_glob_av)\n')

    anchor = """        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
"""
    text = replace_once(text, anchor, """        x = raw
        prev_glob_av = None
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x, prev_glob_av = blk(
                x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                prev_glob_av=prev_glob_av, return_glob_av=True,
            )
            if i < n_enc:
                skips.append(x)
""")
    return text


def change_optim_zero1(text):
    anchor = '            if blk.s_iso is not None:\n                fast_p.append(blk.s_iso)\n'
    text = replace_once(text, anchor, anchor + """            if getattr(blk, "glob_av_mix", None) is not None:
                fast_p.append(blk.glob_av_mix)
""")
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
