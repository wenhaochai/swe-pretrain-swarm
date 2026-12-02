"""Decode custom byte-BPE pieces without concatenation for zero, one, or two valid UTF-8 IDs."""


def decode(self, ids):
    if isinstance(ids, (list, tuple)):
        n = len(ids)
        if n == 0:
            return ""
        ps = getattr(self, "ps", None)
        if ps is not None:
            if n == 1:
                s0 = ps[int(ids[0])]
                if s0 is not None:
                    return s0
            elif n == 2:
                s0 = ps[int(ids[0])]
                s1 = ps[int(ids[1])]
                if s0 is not None and s1 is not None:
                    return s0 + s1
        elif n == 1:
            return self.pb[int(ids[0])].decode("utf-8", errors="replace")
    pb = self.pb
    return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
