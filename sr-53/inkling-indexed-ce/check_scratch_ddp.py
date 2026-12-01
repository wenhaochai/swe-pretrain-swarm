"""Run the pinned multi-chunk crossover with indexed and scratch inner kernels."""
import shutil,subprocess,sys,tempfile
from pathlib import Path

here=Path(__file__).resolve().parent;src=Path(sys.argv[1]);s=(src/'paired_ce.py').read_text()
anchor='for f in (reference,ce_chunk)';assert s.count(anchor)==1
s=s.replace(anchor,'for f in (ce_chunk,ce_chunk_scratch)')
# The pinned harness copies indexed_ce.py already; include both definitions there.
assert (src/'indexed_ce.py').read_bytes()==(here/'indexed_ce.py').read_bytes()
with tempfile.TemporaryDirectory(prefix='scratch-cross-') as tmp:
    root=Path(tmp)
    for name in ('train.py','model.py','optim.py','check_multichunk.py','check_replay.py'):shutil.copyfile(src/name,root/name)
    (root/'indexed_ce.py').write_bytes((here/'indexed_ce.py').read_bytes()+b'\n'+(here/'scratch_ce.py').read_bytes())
    (root/'paired_ce.py').write_text(s.replace('from indexed_ce import ce_chunk\n','from indexed_ce import ce_chunk,ce_chunk_scratch\n'))
    print('Pilot label reference = indexed CE; pilot label indexed = scratch CE. Control uses indexed CE throughout.',flush=True)
    subprocess.run([sys.executable,'-I','-B',str(root/'check_multichunk.py')],check=True)
