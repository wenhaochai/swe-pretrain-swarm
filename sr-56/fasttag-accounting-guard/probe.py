"""Test driver only: observe real broadcasts and fail selected clock file writes."""
import builtins
import json
import os
from pathlib import Path
import runpy
import sys

import torch.distributed as dist

script = Path(sys.argv.pop(1)); sys.argv[0] = str(script)
case, rank = os.environ['CASE'], int(os.environ['RANK'])
real_open, real_bcast, real_reduce = builtins.open, dist.broadcast, dist.all_reduce


class ClockFile:
    def __init__(self, f): self.f = f

    def write(self, text):
        rec = json.loads(text)
        if case == 'end' and rec.get('event') == 'end':
            self.f.close()  # the real write below raises ValueError
        if ((case == 'init' and rec.get('event') == 'init') or
                (case == 'step' and rec.get('step') == 2)):
            raise OSError(f'injected clock file {case} write')
        return self.f.write(text)


def observed_open(path, mode='r', *args, **kwargs):
    f = real_open(path, mode, *args, **kwargs)
    if rank == 0 and mode == 'w' and os.fspath(path).endswith('/clock.jsonl'):
        return ClockFile(f)
    return f


def observed_bcast(tensor, *args, **kwargs):
    caller = sys._getframe(1)
    decision = caller.f_globals.get('__name__') == 'nanotb.clock' and caller.f_code.co_name == 'stop'
    status = caller.f_code.co_name == '_stop_write_status'
    if status and rank == 0:
        print('PROBE send', 'stop', tensor.item(), flush=True)
    if decision and case == 'decision_error' and rank == 0:
        raise OSError('injected decision transport error')
    result = real_bcast(tensor, *args, **kwargs)
    if decision or status:
        print('PROBE returned', 'decision' if decision else 'stop', tensor.item(), flush=True)
    return result


def observed_reduce(tensor, *args, **kwargs):
    init = sys._getframe(1).f_code.co_name == '_init_accounting'
    if init and rank == 0:
        print('PROBE send init', tensor.item(), flush=True)
    result = real_reduce(tensor, *args, **kwargs)
    if init:
        print('PROBE returned init', tensor.item(), flush=True)
    return result


builtins.open, dist.broadcast, dist.all_reduce = observed_open, observed_bcast, observed_reduce
runpy.run_path(str(script), run_name='__main__')
