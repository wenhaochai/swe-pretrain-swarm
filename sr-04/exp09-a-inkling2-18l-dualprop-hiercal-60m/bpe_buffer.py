"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""


def worker_encoder(codec):
    encode_self = getattr(codec, "encode_to_numpy", None)
    if encode_self is not None:
        return encode_self
    core = getattr(codec, "_enc", None)
    encode = getattr(core, "encode_to_numpy", None)
    if encode is None:
        return codec.encode

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        try:
            return encode(text, allowed_special="all")
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
