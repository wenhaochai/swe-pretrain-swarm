"""Matched native-window replacement, adapted from sr-51 extra-transfer-pilot@de79a43d."""
from dataclasses import dataclass
import hashlib

import numpy as np


def _draw(seed, stage, epoch, step, salt):
    data = f'sr51-native-v1:{seed}:{stage}:{epoch}:{step}:{salt}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little')


@dataclass
class WindowMixer:
    # All ranks must share the same *ordered*, validated session pool and sampler cursor.
    sessions: tuple
    eos: int
    bos: int
    seed: int
    every: int = 8

    def __post_init__(self):
        if self.every < 1 or not self.sessions:
            raise ValueError('positive replacement period and nonempty pool required')
        self.tables = {}
        if len({s.sha256 for s in self.sessions}) != len(self.sessions):
            raise ValueError('duplicate rendered sessions in extra pool')
        for s in self.sessions:
            if (len(s.ids) < 3 or s.ids.dtype != np.uint16 or s.cats.dtype != np.uint8
                    or s.ids.shape != s.cats.shape or s.ids[0] != self.bos or s.ids[-1] != self.eos
                    or np.any(s.ids[:-1] == self.eos) or np.any(s.ids[1:] == self.bos)):
                raise ValueError('extra pool must consist of intact native sessions')

    def replace(self, row, *, epoch, step, lane, batch):
        """Return (row, replacement provenance or None, candidate flag).

        Pure with respect to cursor. `lane` is the global row, not the local rank index.
        """
        ids, cats, elig = row
        T = len(ids)
        if not 0 <= lane < batch or min(epoch, step) < 0 or T < 2:
            raise ValueError('invalid global sampler cursor')
        # Rotate the selected lane each global step within complete groups of `every`.
        # For a final partial group, target the same expected fraction without rounding up.
        chosen = _draw(self.seed, T, epoch, step, lane // self.every) % self.every
        if lane % self.every != chosen:
            return row, None, False
        # Never change packed segmentation, padding, opening/interior status, or warmup.
        if np.any(ids == self.eos) or np.any(ids[1:] == self.bos) or not elig[-1]:
            return row, None, True
        if np.any(elig[:-1] & ~elig[1:]):
            return row, None, True
        opening = ids[0] == self.bos
        key = (T, bool(opening))
        if key not in self.tables:
            counts = [int(len(s.ids) > T) if opening else max(0, len(s.ids) - T - 1)
                      for s in self.sessions]
            self.tables[key] = np.cumsum(counts, dtype=np.int64)
        ends = self.tables[key]
        if not ends[-1]:
            return row, None, True
        offset = _draw(self.seed, T, epoch, step, ('w', lane)) % int(ends[-1])
        j = int(ends.searchsorted(offset, side='right'))
        at = 0 if opening else 1 + offset - (int(ends[j-1]) if j else 0)
        s = self.sessions[j]
        outcats = s.cats[at:at+T].copy()
        outcats[~elig] = 0
        return (s.ids[at:at+T].astype(np.int64), outcats, elig), (s.source, s.line, at), True
