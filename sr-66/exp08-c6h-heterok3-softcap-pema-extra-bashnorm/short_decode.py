"""Decode custom byte-BPE pieces with predecoded UTF-8 fast path for length 0, 1, or 2."""


def decode(self, ids):
    if type(ids) is list or type(ids) is tuple:
        n = len(ids)
        if n == 0:
            return ''
        ps = getattr(self, 'ps', None)
        vsz = int(getattr(self, 'vocab_size', 0))
        if n == 1:
            i0 = int(ids[0])
            if ps is not None and 0 <= i0 < vsz:
                s0 = ps[i0]
                if s0 is not None:
                    return s0
            return self.pb[i0].decode('utf-8', errors='replace')
        if n == 2:
            i0 = int(ids[0])
            i1 = int(ids[1])
            if ps is not None and 0 <= i0 < vsz and 0 <= i1 < vsz:
                s0 = ps[i0]
                if s0 is not None:
                    s1 = ps[i1]
                    if s1 is not None:
                        return s0 + s1
            return (self.pb[i0] + self.pb[i1]).decode('utf-8', errors='replace')
    pb = self.pb
    return b''.join(pb[int(i)] for i in ids).decode('utf-8', errors='replace')
