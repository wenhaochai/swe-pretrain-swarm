"""Stage a diagnostic-only recipe from pinned trainer and both evaluator revisions."""
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
def blob(ref,name):
    return subprocess.check_output(['git','-C',str(here),'show',f'{ref}:sr-53/macro-static-trunk/recipe/{name}'])
for f in ('model.py','cuda_kernels.py','triton_kernels.py','optim_zero1.py','trunk_eval.py'):
    (out/f).write_bytes(blob('e8590f06a',f))
(out/'full_eval.py').write_bytes(blob('b16c18d19','trunk_eval.py'))
(out/'ema_gate.py').write_bytes((here/'ema_gate.py').read_bytes())
s=blob('e8590f06a','train.py').decode()
for a,b in [
    ('from trunk_eval import eval_trunk_bpb','import ema_gate'),
    ('    ap.add_argument("--ema_enable",','    ap.add_argument("--gate_reverse", action="store_true")\n    ap.add_argument("--ema_enable",'),
    ('bpb_raw, val_b = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)',
     'raw_gate = ema_gate.measure(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, args.gate_reverse)'),
    ('bpb_ema, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)',
     'ema_gate_rows = ema_gate.measure(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, not args.gate_reverse)\n                    bpb_raw, bpb_ema, val_b, gate = ema_gate.compare(raw_gate, ema_gate_rows, args.gate_reverse)'),
    ('"raw_bpb": round(bpb_raw, 6),','"raw_bpb": round(bpb_raw, 6),\n                        "prefix_gate": gate,')]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
(out/'train.py').write_text(s)
