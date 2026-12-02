"""Decode custom byte-BPE pieces with cached UTF-8 piece strings (`sr-54/static-piece-decode@d4cd066b`)."""


def decode(self, ids):
    if type(ids) is list or type(ids) is tuple:
        n = len(ids)
        if n == 0:
            return ''
        ps = getattr(self, 'ps', None)
        if n == 1:
            i0 = int(ids[0])
            if ps is not None and 0 <= i0 < len(ps):
                s0 = ps[i0]
                if s0 is not None:
                    return s0
            return self.pb[i0].decode('utf-8', errors='replace')
        if n == 2:
            i0 = int(ids[0])
            i1 = int(ids[1])
            if ps is not None and 0 <= i0 < len(ps) and 0 <= i1 < len(ps):
                s0 = ps[i0]
                if s0 is not None:
                    s1 = ps[i1]
                    if s1 is not None:
                        return s0 + s1
            return (self.pb[i0] + self.pb[i1]).decode('utf-8', errors='replace')
    pb = self.pb
    return b''.join(pb[int(i)] for i in ids).decode('utf-8', errors='replace')

