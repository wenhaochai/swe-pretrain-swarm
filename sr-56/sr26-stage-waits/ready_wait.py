"""Single-consumer, per-loader ready-queue measurement (no GPU synchronization)."""
from time import perf_counter_ns


class ReadyWait:
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = self.total_ns = self.max_ns = 0

    def get(self, ready_queue):
        start = perf_counter_ns()
        item = ready_queue.get()
        ns = perf_counter_ns() - start
        self.count += 1
        self.total_ns += ns
        self.max_ns = max(self.max_ns, ns)
        return item

    def report(self):
        return dict(calls=self.count, get_seconds=self.total_ns * 1e-9,
                    max_get_seconds=self.max_ns * 1e-9)
