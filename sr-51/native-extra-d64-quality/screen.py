"""Internal paired runner; invoke watch.py, which owns the resource/one-shot gate."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
UP = HERE.parent / 'inkling2-unloop-nextt-ablation'
sys.path[:0] = [str(HERE),str(UP)]
import discovery as d
from identity import Audit, sha
import numpy as np
from report import BATCH, PANEL, EVAL, CONFIG_SHA, check, load_pair, publish, paired


def pool_for(root, audit, tok, bos, eos, vocab):
    _, profile = d._training_profile(audit.profile)
    check(profile[0] and profile[1], 'no fit-only native tool/system profile')
    pool, seen = [], set()
    for path in d._paths(d._checked(root/'extra')):
        with ExitStack() as stack:
            texts = [r[1] for _,r in d._rows(stack,path,audit.accepts,48)]
        if not texts or not d._native(texts,profile):
            continue
        with ExitStack() as stack:
            emitted = 0
            for line,(repo,text,raw,_) in d._rows(stack,path,audit.accepts,96):
                sig = sha(raw)
                if sig in seen or not text.startswith(d._BOS) or not text.endswith(d._EOT) or not d._native([text],profile):
                    continue
                ids = tok.encode(text,add_special_tokens=False).ids
                check(ids and ids[0] == bos and ids.count(bos)==1 and eos not in ids and min(ids)>=0 and max(ids)<vocab and tok.decode(ids,skip_special_tokens=False)==text, 'donor codec mismatch')
                if not 128 <= len(ids)+1 <= 131072:
                    continue
                pool.append((dict(source=path.relative_to(root).as_posix(),line=line,repo=repo,sha256=sig),np.array([*ids,eos],np.int64)))
                seen.add(sig); emitted+=1
                if emitted==4: break
    check(pool,'no exclusion-safe native sessions')
    return pool


def plan(seed, starts, src, pool, bos, eos):
    rng = np.random.Generator(np.random.PCG64(seed+47821))
    lane = int(rng.integers(8)); rows={}; provenance=[]; h=hashlib.sha256()
    check(len(starts)==128,'expected 128 original steps')
    for i,start in enumerate(starts):
        row = src[start:start+128].astype(np.int64)
        if i%8==lane:
            # Match primary opening/interior and terminal EOS exactly. For interior
            # nonterminal windows, one unit of sampling mass per legal start.
            opening,terminal = bool(row[0]==bos), bool(row[-1]==eos)
            spans=[]
            for meta,ids in pool:
                last=len(ids)-128
                lo,hi=(0,0) if opening else (1,last)
                if terminal: lo=max(lo,last)
                else: hi=min(hi,last-1)
                if lo<=hi: spans.append((meta,ids,lo,hi-lo+1))
            mass=sum(n for _,_,_,n in spans); check(mass,'no legal matching native window')
            k=int(rng.integers(mass))
            for meta,ids,lo,n in spans:
                if k<n:break
                k-=n
            at=lo+k; donor=ids[at:at+128]
            check(len(donor)==128 and eos not in donor[:-1] and not np.array_equal(row,donor), 'invalid or identical donor')
            rows[i]=row=donor; provenance.append(dict(step=i,start=at,opening=opening,terminal=terminal,**meta))
        h.update(row.tobytes())
    check(len(rows)==16, 'incorrect exposure')
    return rows,provenance,h.hexdigest()


def run(original,fixture,panel,out):
    import reproduce as r
    for name,digest in [('model.py','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),('train.py','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5')]:
        check(sha((r.INKLING_DIR/name).read_bytes())==digest,'changed upstream '+name)
    seeds, refs, hashes = load_pair(original)
    check(sha(json.dumps(r.INKLING_D64_CFG,sort_keys=True).encode())==CONFIG_SHA,'U0 model drift')
    manifest=json.loads((UP/'panel.json').read_text()); audit=Audit(manifest)
    starts,windows,p,e,_,_,src,off=r.prepare(fixture,panel,out,inspect=audit.inspect,need_args_prior=False)
    audit.freeze()
    check((p,e)==(PANEL,EVAL) and np.array_equal([x[0] for x in windows],refs[0,:,0]),'panel/eval mismatch')
    tok=r.Tokenizer.from_file(str(fixture/'tokenizer/tokenizer.json'))
    # Independently tie all held/fit session identities and issue signatures to the packed rows.
    alloff=np.load(r.ROOT/'offsets.npy',allow_pickle=False)
    for i,(_,keys) in (*audit.held.items(),*audit.fit.items()):
        lo,hi=alloff[i];check(src[hi-1]==r.IM.EOS_ID and ('text',sha(tok.decode(src[lo:hi-1].tolist(),skip_special_tokens=False).encode())) in keys,'metadata/packed row mismatch')
    pool=pool_for(r.ROOT,audit,tok,r.IM.BOS_ID,r.IM.EOS_ID,r.INKLING_D64_CFG['vocab'])
    tasks=[]; plans=[]
    for seed,s in enumerate(seeds):
        bias,countsha=r.baseline_prior(src,off,seed); check(countsha==s['baseline_counts_sha256'],'U0 prior mismatch')
        repl,trace,mixsha=plan(seed,starts[seed],src,pool,r.IM.BOS_ID,r.IM.EOS_ID)
        tasks.append(((seed,'U0_ctrl',starts[seed],bias,windows),repl,mixsha))
        plans.append(dict(seed=seed,baseline_prior_counts_sha256=countsha,original_batch_sha256=BATCH[seed],mixed_batch_sha256=mixsha,draws=trace))
    publish(out/'inputs.json',dict(panel_sha256=p,eval_sha256=e,original_seed_files_sha256=hashes,blocked_repos=sorted(audit.blocked),held_keys_by_kind={k:sum(t==k for t,_ in audit.deny) for k in sorted({t for t,_ in audit.deny})},pool=[dict(tokens=len(ids),**m) for m,ids in pool],plans=plans))
    bits=[]
    for seed,(task,repl,mixsha) in enumerate(tasks):
        arm,v,st=r._train_arm_worker(task,replacement_rows=repl)
        check(arm=='U0_ctrl' and st['batch_sha256']==mixsha,'consumed batches mismatch')
        ref=seeds[seed]['fit'][arm];check(all(st[k]==ref[k] for k in ('init_o0_fro','init_d0_fro','init_head_fro','param_counts')),'U0 init mismatch')
        b=refs[seed,:,0]; v=np.array(v);check(v.shape==(48,) and np.isfinite(v).all() and (v>=0).all() and not v[b==0].any(),'invalid bits')
        publish(out/f'mixed-{seed}.json',dict(seed=seed,fit=st,per_repo_bytes_control_mixed_bits=np.column_stack((b,refs[seed,:,1],v)).tolist(),extra_rows=len(repl),extra_inputs=128*len(repl),extra_targets=127*len(repl)));bits.append(v)
    result=paired(np.concatenate((refs[:,:,:2],np.asarray(bits)[:,:,None]),axis=2),['U0','U0_native_1of8'],[('U0_native_1of8','U0')])
    result.update(two_seed_win=result['contrasts'][0]['strict_seed_wins']==2,reference='original U0',eval_sha256=e,panel_sha256=p,original_seed_files_sha256=hashes)
    publish(out/'quality.json',result); print('COMPLETE',result['bpb'],result['two_seed_win'],flush=True)
