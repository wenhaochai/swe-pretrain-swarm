"""Host-clock intervals for successful, measured StageLoader.next calls."""
class LoaderWall:
    def __init__(self):
        self.calls = self.recycles = 0
        self.total = self.ready = self.recycle = 0

    def add(self, total, ready, recycle):
        self.calls += 1
        self.total += total
        self.ready += ready
        if recycle is not None:
            self.recycles += 1
            self.recycle += recycle

    def row(self, rank, stage, loader):
        return dict(rank=rank, stage=stage + 1, T=loader.T, B=loader.B,
                    calls=self.calls, recycle_calls=self.recycles, total_ns=self.total,
                    ready_ns=self.ready, recycle_ns=self.recycle,
                    remaining_ns=self.total - self.ready - self.recycle)
