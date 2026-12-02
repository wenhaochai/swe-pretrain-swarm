"""Build ordered ranks from a fitted byte-level tokenizer's merge list."""
import codecs


def merge_ranks(merges, n_bpe, u2b):
    table = {ord(c): b for c, b in u2b.items()}
    ranks = {bytes([b]): b for b in range(256)}
    for m in merges:
        if len(ranks) >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(' ')
        ab = codecs.charmap_encode(a + b, 'strict', table)[0]
        if ab not in ranks:
            ranks[ab] = len(ranks)
    return ranks
