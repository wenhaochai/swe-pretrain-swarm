"""Copy one complete shard to its assigned byte range without a shared seek cursor."""
import errno
import os


_CHUNK = 16 << 20
_UNSUPPORTED = {errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}


def _select_copy():
    if hasattr(os, 'copy_file_range'):
        return os.copy_file_range
    # Some Linux Python builds omit the wrapper even when glibc exposes it.
    import ctypes as c
    import sys
    if not sys.platform.startswith('linux'):
        return None
    fn = getattr(c.CDLL(None, use_errno=True), 'copy_file_range', None)
    if fn is None:
        return None
    offset_p = c.POINTER(c.c_int64)
    fn.argtypes = [c.c_int, offset_p, c.c_int, offset_p, c.c_size_t, c.c_uint]
    fn.restype = c.c_ssize_t

    def copy(src, dst, count, start, end):
        n = fn(src, c.byref(c.c_int64(start)), dst, c.byref(c.c_int64(end)), count, 0)
        if n < 0:
            err = c.get_errno()
            raise OSError(err, os.strerror(err))
        return n
    return copy


_COPY = _select_copy()


def merge_range(source, target, offset, size):
    with open(source, 'rb', buffering=0) as src, open(target, 'r+b', buffering=0) as dst:
        if os.fstat(src.fileno()).st_size != size:
            raise ValueError('shard byte count differs from worker metadata')
        done = 0
        copy = _COPY
        while copy is not None and done < size:
            try:
                n = copy(src.fileno(), dst.fileno(), min(size - done, _CHUNK), done, offset + done)
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED:
                    raise
                break
            if not n:
                break
            done += n
        while done < size:
            block = os.pread(src.fileno(), min(size - done, _CHUNK), done)
            if not block:
                raise EOFError('incomplete shard')
            view = memoryview(block)
            while view:
                n = os.pwrite(dst.fileno(), view, offset + done)
                if not n:
                    raise OSError('no progress writing merged shard')
                done += n
                view = view[n:]
