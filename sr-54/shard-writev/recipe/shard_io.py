"""Write contiguous shard arrays, in order, to a blocking unbuffered file."""
import os


_IOV_MAX = max(1, os.sysconf('SC_IOV_MAX'))


def write_arrays(file, arrays):
    fd = file.fileno()
    for first in range(0, len(arrays), _IOV_MAX):
        views = [memoryview(a).cast('B') for a in arrays[first:first + _IOV_MAX] if a.nbytes]
        while views:
            n = os.writev(fd, views)
            if n == 0:
                raise OSError('shard write made no progress')
            whole = 0
            while whole < len(views) and n >= len(views[whole]):
                n -= len(views[whole])
                whole += 1
            views = views[whole:]
            if n:
                views[0] = views[0][n:]
