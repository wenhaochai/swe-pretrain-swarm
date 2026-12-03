"""Exercise both staged v2 recipes at reference depth but reduced width/context."""
import sys
from pathlib import Path
base=Path(__file__).resolve().parents[1];sys.path[:0]=[str(base/'dataref-v2-window15'),str(base/'dataref-window-context512')];import screen as V,context as C
S=V.S;assert C.S is S and S.sha(Path(V.__file__))=='71754ccad179f3e65c4eb01c62d26548280f7a146a6f65a525ad51f342614bde';S.seeds=(10,11)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve();V.verify()
    if cmd=='prepare':S.prepare(out)
    elif cmd=='work':
        s=int(sys.argv[3]);assert s in S.seeds;S.sources.update(V.arms);fit=C.variant(S.fit,[('--layers 6 ',''),('--loop_end 3 ','')])
        for a in S.arms:
            fit(out,s,a);m=S.load(out/f'{s}-{a}'/'config.json')['model'];assert (m['layers'],m['loop_end'],m['loop_num_passes'],m['hidden'],m['full_attn_every'],m['full_attn_offset'])==(12,12,1,64,6,3)
        S.pair(out,s);(out/f'checked{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'checked{s}').is_file() for s in S.seeds);S.report(out)
    else:raise ValueError(cmd)
