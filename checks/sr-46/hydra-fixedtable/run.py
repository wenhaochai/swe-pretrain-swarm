"""Projection-only H2a memory: scratch initialization, frozen hash-table entries."""
import hashlib,sys
from pathlib import Path
p0=Path('/workspace/hydra-memoryage46/run.py'); pin=hashlib.sha256(p0.read_bytes()).hexdigest(); assert pin=='1f6ee4ae92cc01c894c6aaacab6fb8939ac544558928bcbb1d2ae5281a9e482e' and len(sys.argv)==3
sys.argv.append('fixed'); src=p0.read_text()
changes={"arm in ('learned','zero','absent')":"arm=='fixed'", "elif arm=='zero': m.memory.requires_grad_(False)":"""elif arm=='fixed':
    m.memory.tables.requires_grad_(False)
    assert m.memory.ngram_proj.weight.requires_grad and all(not v.requires_grad for v in m.memory.tables.parameters())
    def hashes(): return [hashlib.sha256(t.weight.detach().cpu().numpy().tobytes()).hexdigest() for t in m.memory.tables]
    initial=hashes(); assert len(set(initial))==4
    r.update(table_init_sha=initial, table_params=sum(t.weight.numel() for t in m.memory.tables),projection_params=m.memory.ngram_proj.weight.numel(),setup_sha=pin)
""", "assert bool(proj.count_nonzero())==(arm=='learned')":"assert proj.count_nonzero() and hashes()==initial and all(t.weight.grad is None for t in m.memory.tables)"}
for old_s,new_s in changes.items(): assert src.count(old_s)==1; src=src.replace(old_s,new_s)
exec(compile(src,str(p0),'exec'))
