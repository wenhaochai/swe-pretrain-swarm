"""Decode custom byte-BPE pieces with predecoded UTF-8 fast path for len <= 2."""


def decode(self, ids):
    if isinstance(ids, (list, tuple)):
        n = len(ids)
        if n == 0:
            return ""
        ps = self.ps
        if n == 1:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                return s0
        elif n == 2:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                s1 = ps[int(ids[1])]
                if s1 is not None:
                    return s0 + s1
    pb = self.pb
    return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
