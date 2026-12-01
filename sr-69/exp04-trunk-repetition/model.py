"""Judge entry point: the --out model is arm 0 of the proxy job (Inkling 2 Mini, arch/ink/model.py)."""
import importlib.util
import os
import sys

_INK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arch", "ink")


def load(out_dir, device):
    if _INK not in sys.path:
        sys.path.insert(0, _INK)
    spec = importlib.util.spec_from_file_location("sr69_ink_model", os.path.join(_INK, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load(out_dir, device)
