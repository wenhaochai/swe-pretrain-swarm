"""Ordered session-local fitted BPE; do not concatenate independent inputs."""
from itertools import islice


def encoded_bodies(bodies, codec):
    bodies = iter(bodies)
    while batch := list(islice(bodies, 4)):
        encoded = codec.encode_batch([s for s, _, _ in batch], num_threads=2)
        for (text, bos, eos), ids in zip(batch, encoded, strict=True):
            yield text, bos, eos, ids
