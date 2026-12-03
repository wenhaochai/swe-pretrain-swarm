"""Static Muon bucket census for the pinned /399 default configuration, no source imports."""
from collections import Counter
from math import prod


def counts():
    rows=Counter()
    def add(a,b,n):rows[tuple(sorted((a,b)))]+=n
    # 18 layers: q, output gate, output; k, v, relative linear; sink and relative basis.
    add(1024,1024,3*18);add(256,1024,3*18);add(16,1024,2*18)
    # Three full layers add K/V dynamic convolution; gate/up/down MLP in all layers.
    add(16,1024,2*3);add(3072,1024,3*18)
    # Hydra's one projection, no cross-pass gates or VE at these settings.
    add(256,1024,1)
    return rows


if __name__=='__main__':
    whole=tail=0
    for key,n in sorted(counts().items()):
        pad=(-n)%8;print(key,n,pad)
        if pad:whole+=4*prod(key)*(n+pad);tail+=4*prod(key)*pad
    print(f'whole_clear_bytes={whole} tail_bytes={tail} upper_bound={whole-tail}')
