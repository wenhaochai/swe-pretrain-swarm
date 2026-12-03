"""Keep exact scorer boundaries but omit the unused host maximum in the single-model path."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys


def build(tmp):
    data=Path('/opt/start/data_ref/model.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd';s=data.decode();tree=ast.parse(s);net,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Inkling2Mini'];hidden,=[n for n in net.body if isinstance(n,ast.FunctionDef) and n.name=='hidden'];assert any(a.arg=='max_seqlen' for a in hidden.args.args) and not any(isinstance(n,ast.Name) and n.id=='max_seqlen' for n in ast.walk(hidden))
    a=s.index('def doc_boundaries(');b=s.index('def doc_boundaries_and_pos(',a);f=s[a:b].replace('def doc_boundaries(','def _score_cu(').replace('device=ids_2d.device), 0','device=ids_2d.device)').replace('    max_len = int((cu[1:] - cu[:-1]).max())\n    return cu, max_len','    return cu');assert 'max_len' not in f;s=s[:b]+f+s[b:];old='cu, mx = doc_boundaries(ids, eos_id=self.eos_id)\n            h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)';assert s.count(old)==1;s=s.replace(old,'cu = _score_cu(ids, eos_id=self.eos_id)\n            h = self.model.hidden(ids.reshape(-1), cu, num_passes=self.num_passes)')
    p=tmp/'model_score_cu.py';p.write_text(s);spec=importlib.util.spec_from_file_location('model_score_cu',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
