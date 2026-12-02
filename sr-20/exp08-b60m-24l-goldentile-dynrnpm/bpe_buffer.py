"""Bind an encoder for a training worker; preserves lossless system_bodies macro-token splits."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, "_enc", None)
    encode = getattr(core, "encode_to_numpy", None)
    if encode is None:
        return codec.encode
    has_sys = bool(getattr(codec, "system_bodies", None))
    if not has_sys:
        def encode_ids(text):
            # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
            try:
                return encode(text, allowed_special="all")
            except UnicodeEncodeError:
                return codec.encode(text)

        return encode_ids

    split_sys = codec._split_system

    def encode_ids_sys(text):
        try:
            prefix, rest = split_sys(text)
            tail = encode(rest, allowed_special="all")
            if not prefix:
                return tail
            out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
            out[:len(prefix)] = prefix
            out[len(prefix):] = tail
            return out
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids_sys
