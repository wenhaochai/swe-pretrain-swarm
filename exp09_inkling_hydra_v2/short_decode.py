"""Predecoded UTF-8 piece fast-path for static `CopyTikTok.decode` (`sr-54/static-piece-decode`)."""


def decode(self, ids):
    if type(ids) is list or type(ids) is tuple:
        n = len(ids)
        if n == 0:
            return ""
        ps = getattr(self, "ps", None)
        if ps is not None:
            v = self.vocab_size
            if n == 1:
                i0 = int(ids[0])
                if 0 <= i0 < v:
                    s0 = ps[i0]
                    if s0 is not None:
                        return s0
                return self.pb[i0].decode("utf-8", errors="replace")
            if n == 2:
                i0 = int(ids[0])
                i1 = int(ids[1])
                if 0 <= i0 < v and 0 <= i1 < v:
                    s0 = ps[i0]
                    if s0 is not None:
                        s1 = ps[i1]
                        if s1 is not None:
                            return s0 + s1
                return (self.pb[i0] + self.pb[i1]).decode("utf-8", errors="replace")
        elif n == 1:
            return self.pb[int(ids[0])].decode("utf-8", errors="replace")
    pb = self.pb
    return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
