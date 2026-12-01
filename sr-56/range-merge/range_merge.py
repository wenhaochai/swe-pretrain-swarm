"""Positioned merge of trusted local runtime-created token/category shards."""
import errno
import os
from pathlib import Path


def copy_span(src, dst, offset, size, copy_range=getattr(os, 'copy_file_range', None)):
    if os.fstat(src).st_size != size or offset < 0 or os.fstat(dst).st_size < offset + size:
        raise ValueError('shard length or output extent mismatch')
    pos = 0
    while pos < size:
        count = min(16 << 20, size - pos)
        if copy_range is not None:
            try:
                n = copy_range(src, dst, count, pos, offset + pos)
            except OSError as e:
                if e.errno not in (errno.ENOSYS, errno.EXDEV, errno.EOPNOTSUPP, errno.EINVAL):
                    raise
            else:
                if n:
                    pos += n
                    continue
            copy_range = None
        data = memoryview(os.pread(src, count, pos))
        if not data:
            raise EOFError('unexpected end of shard')
        while data:
            n = os.pwrite(dst, data, offset + pos)
            if not n:
                raise OSError('short write without progress')
            pos += n
            data = data[n:]


def merge(task):
    worker, offset, length, directory = task
    root = Path(directory)
    pairs = [(root/f'tok_{worker}.u16',root/'merged.u16',2),
             (root/f'cat_{worker}.u8',root/'merged_cats.u8',1)]
    for src, dst, width in pairs:
        with src.open('rb', buffering=0) as fi, dst.open('r+b', buffering=0) as fo:
            copy_span(fi.fileno(),fo.fileno(),int(offset)*width,int(length)*width)
    for src, _, _ in pairs:
        src.unlink()
    return worker
