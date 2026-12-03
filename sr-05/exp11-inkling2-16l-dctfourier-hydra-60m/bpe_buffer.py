"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""

def worker_encoder(codec):
    enc_tok = getattr(codec, "encode_to_numpy", None) or getattr(codec, "_encode_ids_u32", None)
    if enc_tok is not None:
        return enc_tok
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    if encode is None:
        return codec.encode

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        try:
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
