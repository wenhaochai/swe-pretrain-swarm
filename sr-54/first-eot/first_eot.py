"""Offset just after the first delimiter, or zero if absent."""


def first_end(head, token):
    # Limit the first comparison to 16 KiB on the uint32 source stream.
    split = 4096
    if not len(head):
        return 0
    hits = head[:split] == token
    i = int(hits.argmax())
    if hits[i]:
        return i + 1
    if len(head) <= split:
        return 0
    hits = head[split:] == token
    i = int(hits.argmax())
    return split + i + 1 if hits[i] else 0
