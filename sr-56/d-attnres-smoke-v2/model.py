"""Judge entry point. Keep Triton kernels in a normally imported module."""


def load(out_dir, device, num_passes=None):
    from abba_inkling import load as load_stock
    return load_stock(out_dir, device, num_passes=num_passes)
