"""Research-only short-window return on top of the direct-copy projection baseline."""
import importlib.util
from pathlib import Path
import sys
from head_copy import build as direct


def build(tmp):
    s=Path(direct(tmp).__file__).read_text();old='            out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)';assert s.count(old)==1
    s=s.replace(old,'            if 0 < B * T <= 4096:\n                return F.linear(h[:4096], W).float().view(B, T, V)\n'+old)
    p=tmp/'model_head_return.py';p.write_text(s);spec=importlib.util.spec_from_file_location('model_head_return',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
