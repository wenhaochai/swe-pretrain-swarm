"""Use the same frozen late-gated weights for intact and unit-gain scoring."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    for k in ('ckpt','panel','out'):p.add_argument(k,type=Path)
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]; recipe=root/'qwen15-late-gate/recipe'
    refs=json.loads((root/'late-gate-horizon/results.json').read_text())
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        t=Path(tmp); bypass=t/'bypass';bypass.mkdir(); weights=t/'weights';weights.mkdir()
        for name in ('model.py','data.py','codec.py'):
            s=(recipe/name).read_text()
            if name=='model.py':
                # Retain all seven parameters so both scorers load the identical state dict strictly.
                start=s.index('        if hasattr(self,"head_gate"):');end=s.index('        x = x + self.o(a)',start)
                assert 'a = a*gain.to(a.dtype)' in s[start:end];s=s[:start]+s[end:]
            (bypass/name).write_text(s)
        for seed in (0,1):
            for arm in (0,1): (weights/f'{seed}-{arm}').symlink_to((a.ckpt/f'{seed}-1').resolve(),target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(root/'qwen15-parallel/pair.py'),recipe,bypass,a.ckpt,a.panel,a.out,'--steps','384','--frozen',weights],check=True)
    rows=json.loads((a.out/'results.json').read_text());assert len(rows)==len(refs)==2
    for r,ref in zip(rows,refs):
        assert r['bpb'][0]==ref['bpb'][1]
        assert all(r[k]==ref[k] for k in ('steps','input_tokens','repos','bytes','draws','seed'))
        r['ungated_trained_bpb']=ref['bpb'][0]
        r['bypass_minus_ungated_trained']=r['bpb'][1]-ref['bpb'][0]
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
