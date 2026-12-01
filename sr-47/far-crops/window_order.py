"""Cover the grid of aligned crop starts before revisiting any one start."""
from functools import lru_cache
import heapq


@lru_cache(maxsize=512)
def circular_order(size):
    # Relative to the original first crop. Bisect the largest remaining arc;
    # select its lower midpoint on ties. Endpoints 0 and size coincide.
    order = [0]
    gaps = [(-size, 0)]
    while gaps:
        negspan, left = heapq.heappop(gaps)
        span = -negspan
        if span < 2:
            continue
        half = span // 2
        mid = left + half
        order.append(mid)
        if half > 1:
            heapq.heappush(gaps, (-half, left))
        if span - half > 1:
            heapq.heappush(gaps, (half - span, mid))
    return tuple(order)


def crop_index(size, epoch, offset):
    if epoch % size == 0:
        return offset % size
    return (offset + circular_order(size)[epoch % size]) % size
