"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""

import numpy as np


def worker_encoder(codec):
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    if encode is None:
        return codec.encode
    has_macros = bool(getattr(codec, 'system_bodies', None))

    if not has_macros:
        def encode_ids(text):
            # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
            try:
                return encode(text, allowed_special='all')
            except UnicodeEncodeError:
                return codec.encode(text)

        return encode_ids

    split_sys = codec._split_system

    def encode_ids_macro(text):
        prefix, rest = split_sys(text)
        try:
            tail = encode(rest, allowed_special='all') if rest else np.empty(0, dtype=np.uint32)
        except UnicodeEncodeError:
            return codec.encode(text)
        if not prefix:
            return tail
        p_arr = np.asarray(prefix, dtype=np.uint32)
        return np.concatenate((p_arr, tail)) if tail.shape[0] > 0 else p_arr

    return encode_ids_macro
