"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    split_sys = getattr(codec, '_split_system', None)
    if encode is None:
        return codec.encode

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        if split_sys is not None:
            pref, rest = split_sys(text)
            try:
                tail = encode(rest, allowed_special='all')
            except UnicodeEncodeError:
                return codec.encode(text)
            if not pref:
                return tail
            out = np.empty(len(pref) + len(tail), dtype=np.uint32)
            out[:len(pref)] = pref
            out[len(pref):] = tail
            return out
        try:
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
