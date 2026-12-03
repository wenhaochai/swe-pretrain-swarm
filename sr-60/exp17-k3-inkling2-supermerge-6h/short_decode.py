"""Decode custom byte-BPE pieces without concatenation for zero or one ID."""


def decode(self, ids):
    pb = self.pb
    if isinstance(ids, (list, tuple)):
        n = len(ids)
        if n == 0:
            return ''
        if n == 1:
            return pb[int(ids[0])].decode('utf-8', errors='replace')
    return b''.join(pb[int(i)] for i in ids).decode('utf-8', errors='replace')
