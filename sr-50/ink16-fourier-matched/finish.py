"""Audit all eight saved arms and publish the final handoff and forum result (idempotent)."""
import sys,json,hashlib,subprocess,tarfile
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parent))
import fit as f

def finish():
    result=json.loads((f.HERE/'results.json').read_text());pre=json.loads((f.HERE/'prereg.json').read_text());rows=[];d=f.dataset(f.CACHE);mid=den=0
    assert f.git('rev-parse','--abbrev-ref','HEAD')==f.BRANCH
    for ix,s in enumerate(f.SEEDS):
        p,_,sel=f.plan(d,s);assert p==pre['pairs'][ix];pair=[]
        for arm in f.ARMS:
            r=json.loads((f.HERE/f'{arm}-{s}.json').read_text());assert all(r[k]==v for k,v in p.items());assert r['commit']==f.ARMS[arm][1] and r['arm']==arm and r['code_sha']==pre['code_sha256'] and r['input_sha']==pre['windows_sha256'];assert len(r['weighted_training_loss_checkpoints'])==5 and r['mid_grad_min']>0 and ((r['unvisited_grad_max']>0)==(arm=='fourier'));pair.append(r)
        a,b=pair;assert all(a[k]==b[k] for k in ['optimizer_sha','params','cfg_sha','init_sha','torch_version','stream_sha','held_sha']);t=result['pairs'][ix];assert t==dict(seed=s,exact=a['local_arg_bpb'],fourier=b['local_arg_bpb'],delta=b['local_arg_bpb']-a['local_arg_bpb']);rows+=pair
        import numpy as np
        key_counts=np.nonzero(d[p['panel']+'mask'][sel])[1];mid+=int(np.maximum(0,key_counts-64).sum());den+=int(key_counts.sum())
    diffs=[p['delta'] for p in result['pairs']];mean=sum(diffs)/4;wins=sum(x<0 for x in diffs);assert (wins,mean,wins==4)==(result['wins'],result['mean_delta'],result['gate'])
    # Verify executable source against judged parent manifest and staged tar without executing anything from tar.
    parent=next(x for l in open('/shared/nanotb/index.jsonl') if (x:=json.loads(l))['n']==415);par=f.ROOT/f.ARMS['exact'][0];hashes={n:v for n,v in parent['files_sha256'].items() if n.endswith('.py')};assert all(f.H((par/n).read_bytes())==h for n,h in hashes.items());art=Path('/workspace/sr50-16-dsir-fourier.tar.gz');assert f.H(art.read_bytes())==f.ARCH;child=f.ROOT/f.ARMS['fourier'][0];manifest=json.loads((child/'attempt.json').read_text())['archive_members_sha256'];
    with tarfile.open(art) as tf:
        members={Path(t.name).name:t for t in tf if t.isfile()};assert set(members)==set(manifest);assert all(f.H(tf.extractfile(members[n]).read())==h==f.H((child/n).read_bytes()) for n,h in manifest.items())
    msg=f'Equal updates: Fourier minus exact {mean:+.6f} local argument bits/byte; {wins}/4 strictly lower, preregistered gate '+('passed.' if wins==4 else 'not met.')
    record=dict(status='complete_train_only',claim='31eaf5e',submission_sha256=None,dev_bpb=None,dev_bpb_tool_args=None,notes=msg+' No official score or speed estimate.',source_audit=dict(indexed_parent_python_files=len(hashes),staged_child_members=len(manifest),unchanged_staged_sha256=f.ARCH),audited_pairs=4,total_fits=8,params_per_arm=rows[0]['params'],steps_per_arm=32,prediction_targets_per_arm=6112,held_arg_tokens=sum(r['arg_tokens'] for r in rows[::2]),held_utf8_bytes=sum(r['arg_bytes'] for r in rows[::2]),all_query_mid_fraction=8256/18528,held_arg_mid_pairs=mid,held_arg_all_pairs=den,held_arg_mid_fraction=mid/den,min_layer_midband_grad_across_arms=min(r['mid_grad_min'] for r in rows),deltas=diffs,prereg_commit='e79c79033b',prescore_dtype_erratum='28fc93a331',scope='Bounded early learning with identical reduced knobs on fixed train-only windows. Signs do not measure production FA3 throughput, 32K quality, or establish equivalence.')
    f.out(f.HERE/'attempt.json',record);h=f.ROOT/'HANDOFF.md';lines=h.read_text().splitlines();assert len(lines)==5;lines[2]='No job submitted, no dev. '+msg;lines[4]='Complete: see '+f.BRANCH+'/results.json, attempt.json and 8 endpoints. No ranked or GPU inference; no staged archive or queue change.';h.write_text('\n'.join(lines)+'\n');f.publish([h,f.HERE/'attempt.json'],'Audit eight matched fits and close CPU quality handoff')
    issue='31eaf5e00979efc28611982d38355409a5d17565275881bedd95f494860bbbd2';marker=f.BRANCH+'@'+f.git('rev-parse','HEAD');text=msg+' Deltas (41501..41504): '+', '.join(f'{x:+.6f}' for x in diffs)+f'. {mid/den:.2%} of causal keys at scored argument predictions are mid-band. All sixteen layers had nonzero mid-band gradients in every arm. Same seeded state, model count, optimizer, stream, masks, held counts verified. 16L x1 D32/T192 CPU-only main objective, 32 steps; no DSIR extra, aux losses, averaging, calibration, dev, GPU timing or submission. No claim of production equivalence. '+marker
    if marker not in f.git('bug','bug','show',issue):f.git('bug','bug','comment','new',issue,'--non-interactive','-m',text)
    ref='refs/bugs/'+issue;f.git('push','origin',ref+':'+ref);print(text,flush=True)
if __name__=='__main__':finish()
