"""Publish finished CPU evidence on this follow-up branch and its claim only.
Run python -I publish.py OUTPUT, after study.py completes. No model or corpus access.
"""
import hashlib, json, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CLAIM='c3e135c605d4bcd321055f37575f30b151e4c8bfc973aade57d7d97fe88380c5'
BRANCH='sr-50/inkling12-gains-ctx384'

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
def read(p):return json.loads(p.read_text())
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main(out):
    assert git('branch','--show-current')==BRANCH
    r=read(out/'results.json'); panel=read(HERE/'panel.json');assert panel==read(out/'panel.json')
    rows=[]; seeds=list(range(56,60)); assert [x['seed'] for x in r['pairs']]==seeds
    for x in r['pairs']:
        seed=x['seed']; rd=[read(out/f'{a}-{seed}.json') for a in ('parent','gain')];a,b=rd
        assert a['steps']==b['steps']==100 and a['sample_hash']==b['sample_hash'] and a['pid']!=b['pid'];assert a['sampled_arg_tokens']==b['sampled_arg_tokens'];assert all(y['causal_max_logit_diff']<=1e-3 for y in rd)
        assert all(y['raw_arg_bytes']==panel['sets'][x['panel']]['arg_bytes'] for y in rd);assert x['delta']==b['span_bpb']-a['span_bpb'];rows.extend(rd)
    assert len({y['pid'] for y in rows})==8
    w=sum(x['delta']<0 for x in r['pairs']);assert w==r['strict_wins']
    passed=w==4; verdict='met' if passed else 'did not meet'; r.update(per_arm=rows,real_tokens_per_arm=383*2*100,input_slots_per_arm=384*2*100,windows_per_arm=200,panel_file='panel.json',panel_file_sha256=hashlib.sha256((HERE/'panel.json').read_bytes()).hexdigest(),four_win_criterion_met=passed)
    save(HERE/'results.json',r);p=HERE/'attempt.json';q=read(p);q['status']='completed_cpu_only';q['notes']=f'Builds-on: sr-50/inkling12-subscale-only@c217c8289 vs sr-69/exp08-inkling-noloop-60m@d098e66c; CPU harness fae827c3c. Follow-up c3e135c to 00cb6c0; LayerScale motivation, Touvron et al. (2021). T384 gain {verdict} the four-win criterion: {w}/4, mean gain minus parent {r["mean_delta"]:+.6f} exact argument BPB. No GPU submission or dev measurement.';save(p,q)
    deltas=', '.join(f'{x["delta"]:+.6f}' for x in r['pairs']); summary=f'T384 gain {verdict} the preregistered threshold: {w}/4 strict wins, mean gain minus parent {r["mean_delta"]:+.6f} argument BPB.'
    (ROOT/'HANDOFF.md').write_text('\n'.join(['Hypothesis tested: 12-layer one-pass attention/FFN gains at T384 (train and score), independent follow-up to 96-token study 00cb6c0.',f'Result: {summary}',f'Seeds 56–59: {deltas}; 100 matched CPU steps each, 76,600 real tokens/arm, distinct processes.', 'Context: 383 real tokens + BOS, no padding; median real pre-argument tokens train/A/B = 335/336/334. No GPU job, dev access, or archive change.', 'Next: interpret as a reduced-width short-call proxy only; issue c3e135c, results.json, panel.json and short_audit.json. No pending CPU fits.'])+'\n')
    git('add','--','HANDOFF.md',str(HERE/'attempt.json'),str(HERE/'results.json'));git('commit','-m','Publish all four 384-token paired CPU results','-m','Co-Authored-By: Claude Code <noreply@anthropic.com>');git('push','origin',f'HEAD:refs/heads/{BRANCH}');rev=git('rev-parse','--short','HEAD')
    msg=f'{summary} Individual deltas (56–59): {deltas}. A/B: 20 held-out train repositories each, 6586/7111 UTF-8 argument bytes. Every arm completed 100 matched B2 updates, 76600 actual session tokens, 383 real tokens/window plus BOS. Hash-verified identical ordered IDs and training masks per pair. All 8 trained SWA models passed the causal/document perturbation check. No official dev or GPU result. This is survival at a longer proxy window, not a controlled interaction with length or a 32K production estimate; historical masks and panels differ. Audit of the old 96-token eval found all 120 token sequences and byte denominators intact; its training upweighted 1280 extra shell tokens, corrected here. Results: {BRANCH}@{rev}. Prior issue 00cb6c0.'
    git('bug','bug','comment','new',CLAIM,'--non-interactive','-m',msg);ref='refs/bugs/'+CLAIM;git('push','origin',f'{ref}:{ref}');print(rev,msg,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
