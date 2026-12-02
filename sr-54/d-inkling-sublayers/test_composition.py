"""Check dispatch ownership across real patch installers (not numerical equivalence)."""
import argparse
import importlib.util
import itertools
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, default=Path('/opt/start/arch/inkling_2_mini/model.py'))
    ap.add_argument('--stack-dir', type=Path, required=True, help='directory containing inkling_attnres.py and inkling_ckpt.py')
    ap.add_argument('--msg', type=Path, required=True, help='inkling_msg_gate.py')
    args = ap.parse_args()
    S = load('inkling_sublayers', Path(__file__).with_name('inkling_sublayers.py'))
    ar = load('inkling_attnres', args.stack_dir / 'inkling_attnres.py')
    msg = load('inkling_msg_gate', args.msg)
    hooks = dict(_SLIDE_PRE=S.fused_sliding_attn_pre, _FULL_PRE=S.fused_full_attn_pre,
                 _ATTN_POST=S.fused_attn_out_and_sconv, _MLP_POST=S.fused_mlp_and_sconv)
    for order in itertools.permutations(('dense', 'stack', 'compile')):
        M = load('model', args.model)
        ck = load('inkling_ckpt', args.stack_dir / 'inkling_ckpt.py')
        orig_ckpt = M.grad_ckpt
        orig_pre = ck._pre
        for op in order:
            if op == 'compile':
                M.compile_blocks(backend='eager')
            elif op == 'stack':
                M._BLOCK_AR = ar.block_attn_res
                ck.patch(M)
                msg.patch(M)
                msg.patch_ckpt(ck)
            else:
                # Install twice to exercise independent stages enabled later.
                S.patch(M, full_pre=False, mlp_post=False)
                S.patch(M, slide_pre=False, attn_post=False)
        M.compile_blocks(backend='eager')
        for name, fn in hooks.items():
            assert getattr(M, name) is fn, (order, name)
        assert M._BLOCK_AR is ar.block_attn_res and M._MSG_GATE is msg.msg_gate_fused
        assert M.grad_ckpt is not orig_ckpt and ck._pre is not orig_pre
        print('dispatch OK:', ' -> '.join(order), flush=True)


if __name__ == '__main__':
    main()
