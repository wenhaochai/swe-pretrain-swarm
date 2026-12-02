"""Zero-Python-list tiktoken worker encoder (`sr-54/bpe-buffer`)."""


def worker_encoder(codec):
    core = getattr(codec, "_enc", None)
    encode = getattr(core, "encode_to_numpy", None)
    if encode is None:
        return codec.encode

    def encode_ids(text):
        try:
            return encode(text, allowed_special="all")
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
