"""Attach only to the consumer; emit one row per rank and production stage."""
from functools import partial
from ready_wait import ReadyWait


class StageWaits:
    def __init__(self, rank):
        self.rank = rank
        self.rows = []
        self.active = None

    def start(self, loader, stage):
        if self.active is not None:
            raise RuntimeError('previous stage still active')
        probe = ReadyWait()
        loader._ready_get = partial(probe.get, loader.q)
        self.active = (loader, stage, probe)

    def finish(self):
        loader, stage, probe = self.active
        loader._ready_get = loader.q.get
        self.rows.append(dict(rank=self.rank, stage=stage + 1, T=loader.T, B=loader.B,
                              **probe.report()))
        self.active = None
