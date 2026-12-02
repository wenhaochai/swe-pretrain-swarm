"""Packed dictionary gather for sr-30 SourceDecoder; no fitted assets."""
import codecs


class PackedDecodeMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            import pyarrow as pa
            import pyarrow.compute as pc
            try:
                pa.set_cpu_count(1)
            except Exception:
                pass
        except ImportError:
            self._pieces = None
        else:
            self._pieces = pa.array(self.pb, pa.binary())
            self._array, self._take = pa.array, pc.take

    def decode_body(self, toks, slo, shi):
        if self._pieces is None:
            return super().decode_body(toks, slo, shi)
        bos = shi > slo and int(toks[slo]) == self.bos_id
        eos = shi > slo + int(bos) and int(toks[shi - 1]) == self.eos_id
        lo, hi = slo + int(bos), shi - int(eos)
        if hi <= lo:
            return '', bos, eos
        packed = self._take(self._pieces, self._array(toks[lo:hi]))
        # take returns a fresh, offset-zero binary array with tightly packed bytes.
        return codecs.decode(packed.buffers()[2], 'utf-8', 'replace'), bos, eos
