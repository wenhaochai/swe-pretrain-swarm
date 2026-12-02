"""Fast decode of custom byte-BPE pieces for 0, 1, or 2 IDs using cached valid UTF-8 strings."""


def decode(self, ids):
    pb = self.pb
    ps = getattr(self, "ps", None)
    if isinstance(ids, (list, tuple)):
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            i0 = int(ids[0])
            if ps is not None:
                s0 = ps[i0]
                if s0 is not None:
                    return s0
            return pb[i0].decode("utf-8", errors="replace")
        if n == 2 and ps is not None:
            i0, i1 = int(ids[0]), int(ids[1])
            s0, s1 = ps[i0], ps[i1]
            if s0 is not None and s1 is not None:
                return s0 + s1
    return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
