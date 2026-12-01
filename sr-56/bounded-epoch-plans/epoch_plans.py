"""Training-only plan store; requires a deterministic pack_fn(T,epoch)."""
from threading import RLock


class EpochPlans:
    def __init__(self, pack_fn):
        self.pack_fn = pack_fn
        self.recent = {}
        self.counts = {}
        self.lock = RLock()

    def plan(self, T, epoch):
        with self.lock:
            cached = self.recent.get(T)
            if cached is not None and cached[0] == epoch:
                return cached[1]
            plan = self.pack_fn(T, epoch)
            self.recent[T] = (epoch, plan)
            self.counts[T, epoch] = len(plan[0])
            return plan

    def count(self, T, epoch):
        with self.lock:
            key = (T, epoch)
            if key not in self.counts:
                self.plan(T, epoch)
            return self.counts[key]
