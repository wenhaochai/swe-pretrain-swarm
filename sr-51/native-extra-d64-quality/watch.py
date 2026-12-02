"""One-shot Linux gate. No NumPy/Torch/corpus work until BOTH predecessors finish."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import sys

HERE=Path(__file__).resolve().parent
ORIGINAL=Path('/tmp/sr51-inkling2-unloop-nextt-ablation-out')
FIXTURE=Path('/workspace/q51-vocab-transfer/fixture')
PANEL=Path('/workspace/q51-panel')
OUT=ORIGINAL.with_name(ORIGINAL.name+'-native-quality')


def guard(pid,script,argv,done):
    if done.is_file() and pid is None: return None
    if not pid or pid<=1: raise ValueError('need live predecessor PID or completed artifact: '+str(done))
    ident=identity(pid)
    if ident is None:
        if done.is_file(): return None
        raise ValueError('predecessor missing before completion')
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]
    if len(cmd)<len(argv)+2 or not cmd[-len(argv)-1].endswith(b'/inkling2-unloop-nextt-ablation/'+script.encode()) or cmd[-len(argv):]!=[os.fsencode(p) for p in argv]:
        raise ValueError('wrong predecessor identity: '+str(pid))
    return pid,ident


def identity(pid):
    try: fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    except (FileNotFoundError,ProcessLookupError):return None
    return None if fields[0]=='Z' else fields[19]  # Linux stat field 22: start time


def wait(processes,interval=10):
    while any(identity(pid)==start for item in processes if item is not None for pid,start in [item]):
        time.sleep(interval)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study-pid',type=int);ap.add_argument('--u8-pid',type=int);a=ap.parse_args()
    if not __debug__ or not sys.flags.isolated: ap.error('use python -IBu')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_WAIT_POLICY='PASSIVE')
    os.nice(max(0,19-os.getpriority(os.PRIO_PROCESS,0)))
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    done=ORIGINAL.with_name(ORIGINAL.name+'-followup')/'U8-report.json'
    fds=[guard(a.study_pid,'reproduce.py',[FIXTURE,PANEL,ORIGINAL],ORIGINAL/'1.json'),guard(a.u8_pid,'followup.py',[ORIGINAL,FIXTURE,PANEL],done)]
    OUT.mkdir()  # permanent one-shot reservation, no clobber or auto-retry
    try:
        print('ARMED',os.getpid(),a.study_pid,a.u8_pid,OUT,flush=True);wait(fds)
        if not done.is_file():raise ValueError('U8 did not complete')
        with (ORIGINAL/'.lock').open('rb') as lock:
            # Only after both exits: never queue an exclusive lock ahead of U8.
            fcntl.flock(lock,fcntl.LOCK_SH)
            print('CLEARED; validating inputs',flush=True)
            sys.path.insert(0,str(HERE));from screen import run
            run(ORIGINAL,FIXTURE,PANEL,OUT)
    except BaseException as e:
        with (OUT/'failed.json').open('x') as f:json.dump(dict(error=repr(e),quality_claim=False),f)
        raise

if __name__=='__main__':main()
