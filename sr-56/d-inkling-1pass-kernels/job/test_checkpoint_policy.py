"""Check the core checkpoint policy, including an explicit per-call pass override."""
import itertools
from pathlib import Path
import runpy
import torch

checkpoint_core = runpy.run_path(str(Path(__file__).with_name('inkling_1pass_exec.py')))['checkpoint_core']
for grad, enabled, skip, passes in itertools.product((False, True), (False, True), (False, True), (1, 3)):
    config = dict(loop_num_passes=4-passes, checkpoint_loop=enabled, skip_checkpoint_1pass=skip)
    with torch.set_grad_enabled(grad):
        assert checkpoint_core(config, passes) == (grad and enabled and (passes != 1 or not skip))
with torch.enable_grad():
    assert checkpoint_core({}, 1)  # Existing recipes retain their default.
print('PASS: 16 policy combinations and stock default')
