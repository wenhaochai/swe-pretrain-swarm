"""Offline specificity control, not a submission. Run with python -I -B."""
import argparse
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / 'sr-45/online-temp'


def child(code, argv):
    # The diagnostic expands only the fixed comparator's candidate grid.
    sys.path[:0] = [str(code), '/task']
    import temp_fit as tf
    identity, _, _, adaptive = tf.ARMS
    grid = tuple((f'fixed_{i/40:.3f}', i/40, False) for i in range(32,49) if i != 40)
    tf.ARMS = (identity, *grid, adaptive)
    sys.argv = [str(code/'train.py'), *argv]
    runpy.run_path(sys.argv[0], run_name='__main__')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='child':
        return child(Path(sys.argv[2]), sys.argv[3:])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('/data'))
    p.add_argument('--code', type=Path, default=CODE)
    p.add_argument('--report', type=Path, required=True)
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location('preflight', HERE/'preflight_exp07.py')
    pf=importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)
    with tempfile.TemporaryDirectory(prefix='temp-grid-',dir='/tmp') as td:
        root=Path(td); data=root/'data'; pf.train_slice(a.data.resolve(),data)
        def fit(pair):
            seed,steps=pair
            d=root/f'run-{seed}-{steps}'; d.mkdir(); out=d/'out'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',
                     OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',
                     NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1',TMPDIR=str(d))
            flags=list(pf.FLAGS); flags[flags.index('--seed')+1]=str(seed)
            cmd=[sys.executable,'-I','-B',__file__,'child',str(a.code.resolve()),'--data',str(data),'--out',str(out),*flags,'--max_steps',str(steps)]
            proc=subprocess.run(cmd,capture_output=True,text=True,env=env,cwd=d,timeout=600)
            if proc.returncode: raise RuntimeError(proc.stdout[-3000:]+proc.stderr[-3000:])
            summary=json.loads((out/'config.json').read_text())['train_summary']; assert summary['steps']==steps
            info=summary['temperature_calibration']; f=info['fit']; c=info['confirmation']; fixed=info['fit_best_fixed']
            assert len(set(f['source_ids'])&set(c['source_ids']))==0 and c['scored_docs']>0 and f['scored_docs']>0
            b=c['bpb']; delta=b['adaptive_1.00']-b[fixed]
            row=dict(seed=seed,steps=steps,fixed=fixed,identity_bpb=b['identity'],fixed_bpb=b[fixed],adaptive_bpb=b['adaptive_1.00'],adaptive_minus_fixed=delta,confirmation_bytes=c['args_bytes'],docs=c['scored_docs'])
            print(json.dumps(row),flush=True);return dict(result=row, diagnostic=info)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            result=list(ex.map(fit, [(19,128),(43,128),(19,512),(43,512)]))
        with a.report.open('x') as f: json.dump(result,f,indent=1,allow_nan=False)


if __name__=='__main__': main()
