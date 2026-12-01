"""Conservative alphabetic-seam exclusions induced by a tiktoken vocabulary."""
import re
import numpy as np


def _tree_children(piece, ranks):
    # Reconstruct tiktoken's greedy byte merges for this piece (leftmost ties).
    parts = [piece[i:i+1] for i in range(len(piece))]
    while len(parts) > 2:
        rank, i = min((ranks.get(a+b, 1 << 60), j) for j, (a,b) in enumerate(zip(parts, parts[1:])))
        if rank >= ranks[piece]:
            return None
        parts[i:i+2] = [parts[i]+parts[i+1]]
    return tuple(ranks[p] for p in parts)


def _left_letters(b):
    if not b or not b.lstrip(b' ').isalpha() or not b.isascii():
        return False
    # If this is the END of a regex pretoken for a contraction or escape,
    # adjacent letters may start a NEW pretoken. Exclude every possible suffix.
    word = b.strip(b' ').lower()
    if any(s.endswith(word) for s in (b're',b've',b'll',b's',b't',b'd',b'm',b'n',b'r')):
        return False
    if re.fullmatch(rb'(?:u[abcdef]{4}|[abcdef]{1,4})',word):
        return False
    return True


def build(tok):
    from collections import defaultdict
    ranks = tok.mergeable_ranks
    V = tok.vocab_size
    lefts, rights = defaultdict(list), defaultdict(list)
    children = {r: _tree_children(b,ranks) for b,r in ranks.items() if len(b)>1}
    for b, t in ranks.items():
        # Left token contributes its right-hand edge, and vice versa.
        for eligible, edge, side in ((_left_letters(b),lefts,1), (b.isascii() and b.isalpha(),rights,0)):
            if not eligible: continue
            node, until = t, 1 << 60
            while True:
                edge[node].append((t,until))
                pair = children.get(node)
                if not pair: break
                node, until = pair[side], node
    lefts={k:np.array(v,dtype=np.int64) for k,v in lefts.items()}
    rights={k:np.array(v,dtype=np.int64) for k,v in rights.items()}
    # A cross-seam merge fires before either edge can disappear into its
    # parent. Only accept strict inequalities to exclude leftmost tie cases.
    packed = np.zeros((V,(V+7)//8),dtype=np.uint8)
    for piece,r in ranks.items():
        if not piece.isascii() or not piece.isalpha(): continue
        for cut in range(1,len(piece)):
            a = ranks.get(piece[:cut]); b = ranks.get(piece[cut:]);
            if a not in lefts or b not in rights or max(a,b)>=r: continue
            l = lefts[a]; rr = rights[b]
            ix = l[l[:,1]>r,0]; jx = rr[rr[:,1]>r,0]
            if not len(jx) or not len(ix): continue
            flags=np.zeros(V,dtype=np.uint8); flags[jx]=1
            bits=np.packbits(flags,bitorder='little'); nonzero=np.flatnonzero(bits)
            for start in range(0,len(ix),256):
                sel=np.ix_(ix[start:start+256],nonzero)
                packed[sel] |= bits[nonzero]
    return packed


def transitions(packed, ids):
    x,y=ids[:-1],ids[1:]
    return ((packed[x,y>>3] >> (y&7)) & 1).astype(bool)
