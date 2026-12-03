"""Research-only scorer: cast projection tiles directly into the final FP32 logits slice."""
import hashlib
import importlib.util
from pathlib import Path
import sys


def build(tmp):
    data=Path('/opt/start/data_ref/model.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd';s=data.decode();old='out[i : i + 4096] = F.linear(h[i : i + 4096], W).float()';assert s.count(old)==1
    p=tmp/'model_head_copy.py';p.write_text(s.replace(old,'out[i : i + 4096].copy_(F.linear(h[i : i + 4096], W))'));spec=importlib.util.spec_from_file_location('model_head_copy',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
