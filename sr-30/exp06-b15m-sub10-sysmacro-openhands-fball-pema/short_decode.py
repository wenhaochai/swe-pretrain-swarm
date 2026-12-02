"""Decode custom byte-BPE pieces via cached UTF-8 piece strings for 0, 1, or 2 IDs (`static-piece-decode`)."""


def decode(self, ids):
    if type(ids) is list or type(ids) is tuple:
        n = len(ids)
        if n == 0:
            return ""
        ps = getattr(self, "ps", None)
        if ps is not None:
            if n == 1:
                i0 = int(ids[0])
                if 0 <= i0 < self.vocab_size:
                    s0 = ps[i0]
                    if s0 is not None:
                        return s0
            elif n == 2:
                i0 = int(ids[0])
                i1 = int(ids[1])
                if 0 <= i0 < self.vocab_size and 0 <= i1 < self.vocab_size:
                    s0 = ps[i0]
                    if s0 is not None:
                        s1 = ps[i1]
                        if s1 is not None:
                            return s0 + s1
    pb = self.pb
    return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
