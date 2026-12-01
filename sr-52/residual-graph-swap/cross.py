"""Run pair.py with all four graph/weight pairings, preserving its target draws."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def replace(src, old, new):
    assert src.count(old)==1, old
    return src.replace(old,new)


def main():
    ap=argparse.ArgumentParser()
    for name in ('control','treatment','fit','panel','out','frozen'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    src=(Path(__file__).resolve().parents[1]/'qwen15-parallel/pair.py').read_text()
    src=replace(src,'for code in (a.control,a.treatment):','for weights,code in ((0,a.control),(0,a.treatment),(1,a.control),(1,a.treatment)):')
    src=replace(src,"f'{seed}-{len(nets)}'","f'{seed}-{weights}'")
    src=replace(src,'codecs[0]==codecs[1]','len(set(codecs))==1')
    src=replace(src,'sums=np.zeros(2)','sums=np.zeros(4)')
    begin=src.index('; results.append(dict(all_targets=')
    end=src.index('\n',begin)
    src=src[:begin]+'''
        contrasts={}
        for name,i,j in [('parallel_graph_on_serial',0,1),('serial_graph_on_parallel',3,2),('native_parallel_minus_serial',0,3)]:
            contrasts[name]=dict(delta=float(scores[j]-scores[i]),repo_wins=int((p[:,1+j]<p[:,1+i]).sum()),interval=np.quantile((boot[:,1+j]-boot[:,1+i])/boot[:,0],[.025,.975]).tolist())
        results.append(dict(seed=seed,bytes=int(total[0]),draws=draws,repos=len(p),order='SS,SP,PS,PP (train then score graph)',scores=scores.tolist(),contrasts=contrasts));print(results[-1],flush=True)'''+src[end:]
    with tempfile.TemporaryDirectory() as td:
        script=Path(td)/'pair_cross.py';script.write_text(src)
        subprocess.run([sys.executable,'-IB',str(script),*map(str,(a.control,a.treatment,a.fit,a.panel,a.out)),'--steps','1536','--frozen',str(a.frozen)],check=True)


if __name__=='__main__': main()
