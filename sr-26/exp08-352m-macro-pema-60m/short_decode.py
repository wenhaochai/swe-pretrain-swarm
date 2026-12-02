"""Fast lossless custom byte-BPE detokenizer: O(1) singleton table + Rust multi-token decode."""


def decode(self, ids):
    single_str = getattr(self, "_single_str", None)
    has_macros = bool(getattr(self, "system_bodies", None))
    enc = None if has_macros else getattr(self, "_enc", None)
    if isinstance(ids, list):
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            if single_str is not None:
                return single_str[int(ids[0])]
            return self.pb[int(ids[0])].decode("utf-8", errors="replace")
        if enc is not None:
            try:
                return enc.decode(ids, errors="replace")
            except KeyError:
                pass
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
    if isinstance(ids, tuple):
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            if single_str is not None:
                return single_str[int(ids[0])]
            return self.pb[int(ids[0])].decode("utf-8", errors="replace")
        if enc is not None:
            try:
                return enc.decode(list(ids), errors="replace")
            except KeyError:
                pass
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")
    ids_l = [int(i) for i in ids]
    n = len(ids_l)
    if n == 0:
        return ""
    if n == 1:
        if single_str is not None:
            return single_str[ids_l[0]]
        return self.pb[ids_l[0]].decode("utf-8", errors="replace")
    if enc is not None:
        try:
            return enc.decode(ids_l, errors="replace")
        except KeyError:
            pass
    pb = self.pb
    return b"".join(pb[i] for i in ids_l).decode("utf-8", errors="replace")
