"""Run the same stock-vs-candidate exact CPU training gate on packed forward alone."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_train_equiv as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, default=Path('/opt/start/arch/inkling_2_mini'))
    ap.add_argument('--steps', type=int, default=6)
    args = ap.parse_args()
    if args.steps < 2:
        ap.error('--steps must be >= 2')
    T.single_cpu()
    import torch
    import inkling_packed_mlp_control as C
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    class PackedOnly:
        @staticmethod
        def patch(M, **flags):
            assert flags['mlp_post'] and not any(flags[k] for k in ('slide_pre', 'full_pre', 'attn_post', 'recompute_gu'))
            C.patch(M)

    T.CASES = ('mlp_post',)
    return 0 if T.check(torch, args, PackedOnly) else 1


if __name__ == '__main__':
    sys.exit(main())
