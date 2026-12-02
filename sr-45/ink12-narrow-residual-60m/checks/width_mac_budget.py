"""Selected forward multiply-accumulates per token (not elapsed time)."""

def selected_macs(width, length, inter=None):
    if inter is None:
        inter = 3 * width
    # 12 one-pass blocks: Q/O-gate/O, K/V, sink, relative state, three FFN matrices.
    block = width * (3 * 1024 + 2 * 256 + 16 + 16 * 16 + 3 * inter)
    # Two full layers also project both inputs into 4 taps per KV head.
    dense = 12 * block + 2 * 2 * width * (4 * 4) + 32768 * width
    window = min(1024, length)
    local = length * window - window * (window - 1) // 2
    full = length * (length + 1) // 2
    attention = (10 * local + 2 * full) * 2 * 1024 / length  # QK and PV
    return dense + attention


if __name__ == '__main__':
    for length in (1024, 4096, 16384, 32768):
        wide, narrow = (selected_macs(d, length) for d in (1024, 896))
        print(f'{length:5d} {wide:.0f} {narrow:.0f} {wide / narrow:.4f}')
