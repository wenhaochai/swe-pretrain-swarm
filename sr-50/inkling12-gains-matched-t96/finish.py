"""python3 -I finish.py: gate on long results, resume short arms, publish this claim only."""
import fcntl, json, subprocess, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=Path('/tmp/sr50-matched-t96-out')
LONG=Path('/tmp/sr50-ctx384-out')
BRANCH='sr-50/inkling12-gains-matched-t96'
CLAIM='0f03989179649ce01320e5a2f4fb4e80efa1e04162f865390bd7fc593ce5bdf0'
ATTR='Co-Authored-By: Claude Code <noreply@anthropic.com>'

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args], text=True).strip()

def main():
    assert git('branch','--show-current')==BRANCH
    OUT.mkdir(exist_ok=True)
    with (OUT/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Waiting for T384 completion; no short fits yet.',flush=True)
        while not (LONG/'results.json').is_file():time.sleep(15)
        subprocess.run([sys.executable,'-I',str(HERE/'control.py'),'resume'],check=True)
        r=json.loads((OUT/'results.json').read_text()); pairs=r['pairs']; w=r['strict_short_wins']
        summary=f"T96: {w}/4 strict wins, mean gain minus parent {r['mean_t96_delta']:+.6f} argument BPB; four-win criterion {'met' if w==4 else 'not met'}."
        sd=', '.join(f"{p['t96_delta']:+.6f}" for p in pairs); ld=', '.join(f"{p['exploratory_long_minus_short']:+.6f}" for p in pairs)
        interaction=f"Exploratory T384 minus T96 gain deltas: {ld} (mean {r['mean_exploratory_long_minus_short']:+.6f}); T384 seeds 56/57 already known at registration."
        limits='100 updates/200 matched examples and identical sampled argument IDs per arm; 19,000 vs 76,600 real target tokens and 57,600 extra 0.28-weight context targets at T384. Not equal compute or inference-length alone.'
        (HERE/'results.json').write_bytes((OUT/'results.json').read_bytes()); a=json.loads((HERE/'attempt.json').read_text());a['status']='completed_cpu_only';a['result']=summary;(HERE/'attempt.json').write_text(json.dumps(a,indent=2)+'\n')
        (ROOT/'HANDOFF.md').write_text('\n'.join([f'Claim 0f03989, matched BOS+95 control from c3e135c / 6391a4a8d. {summary}',f'T96 seed 56–59 deltas: {sd}.',interaction,limits,'Finished; full endpoints in sr-50/inkling12-gains-matched-t96/results.json, target/stream verification in audit.json. CPU train-only; no GPU/dev or dataset artifacts.'])+'\n')
        paths=['HANDOFF.md',str(HERE/'results.json'),str(HERE/'attempt.json')];git('add','--',*paths)
        if git('diff','--cached','--name-only','--',*paths):git('commit','--only','-m','Publish all matched T96 endpoints and exploratory length contrasts','-m',ATTR,'--',*paths)
        git('push','origin',f'HEAD:refs/heads/{BRANCH}');rev=git('rev-parse','--short','HEAD')
        marker=f'{BRANCH}@{rev}'
        if marker not in git('bug','bug','show',CLAIM):
            msg=f'{summary} Seeds 56–59: {sd}. {interaction} {limits} Fixed train-only panels A/B, 6586/7111 UTF-8 bytes. Sample hashes validated at both lengths; both independent perturbations passed in all eight T96 SWA fits. This controls the historical argument-mask/panel change but does not separate added input context from context-loss exposure. No GPU/dev claim. Full results and audit: {marker}. Builds on sr-69 d098e66c, sr-50 c217c8289, CPU harness fae827c3c, c3e135c and 00cb6c0; LayerScale motivation: Touvron et al. (2021).'
            git('bug','bug','comment','new',CLAIM,'--non-interactive','-m',msg)
        ref='refs/bugs/'+CLAIM;git('push','origin',f'{ref}:{ref}'); print('Published',marker,summary,interaction,flush=True)

if __name__=='__main__':main()
