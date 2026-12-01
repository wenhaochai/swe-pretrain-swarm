"""Populate source vocabulary byte pieces without per-character Python generators."""
from codecs import charmap_encode


def fill_vocab(pb, vocab, u2b):
    mapping = {ord(c): value for c, value in u2b.items()}
    for k, i in vocab.items():
        try:
            raw = charmap_encode(k, 'strict', mapping)[0]
        except UnicodeEncodeError:
            raw = k.encode('utf-8')
        pb[int(i)] = raw
