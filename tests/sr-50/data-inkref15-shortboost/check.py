"""CPU-only synthetic verification. From a neutral cwd: python -IB /absolute/path/check.py"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_ROOT='/task')
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CONTROL = ROOT / 'sr-50/data-inkref15-control'
CANDIDATE = ROOT / 'sr-50/data-inkref15-shortboost'
PROXY = '403a44a0c20a6234db996771cd15faf9bcd9add5'
SCREEN = 'tests/sr-50/data-shortboost-proxy/screen.py'
RESULTS = 'tests/sr-50/data-shortboost-proxy/results.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def published(path, pin):
    data = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{PROXY}:{path}'])
    assert digest(data) == pin
    return data


def proxy():
    # Execute the published function verbatim, without importing its dataset/training harness.
    src = published(SCREEN, 'e88870728aa12728a194688955b1faa3823a633f7e9780dc7d463a1c41775280')
    results = published(RESULTS, '3486a505b66a538c629177e07abe489f0f8751bac7b3ee257fc983386cee9311')
    node, = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'boost']
    ns = {'torch': torch}
    exec(compile(ast.Module([node], []), f'{PROXY}:{SCREEN}', 'exec'), ns)
    return ns['boost'], torch.tensor(json.loads(results)['control_lut']), dict(
        commit=PROXY, source=SCREEN, function='boost', source_sha256=digest(src),
        base_lut_source=RESULTS, results_sha256=digest(results))


def oracle(base, targets, roles, valid, lengths):
    # Scalar float64 count formula: short gets +Nlong/(4N), long gets -Nshort/(4N).
    out = base.double().clone()
    for role in (6, 7):
        idx = [i for i, (r, v) in enumerate(zip(roles.tolist(), valid.tolist())) if v and r == role]
        small = {i for i in idx if lengths[int(targets[i])] <= 2}
        for i in idx:
            delta = len(idx) - len(small) if i in small else -len(small)
            out[i] *= 1 + delta / (4 * len(idx))
    return out


def exact_equal(a, b):
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def verify(tr, base, t, c, v, lengths):
    short = torch.tensor(lengths) <= 2
    out = tr.redistribute_arg_weight(base, t, c, v, short)
    ref = oracle(base, t, c, v, lengths)
    torch.testing.assert_close(out.double(), ref, rtol=2e-7, atol=0)
    expected_change = ref != base.double()
    assert torch.equal(out != base, expected_change)
    exact_equal(out[~expected_change], base[~expected_change])
    for r in (6, 7):
        group = (c == r) & v
        torch.testing.assert_close(base[group].double().sum(), out[group].double().sum(), rtol=2e-7, atol=0)
    return out


def comparison(tr, proxy_boost, proxy_lut, args):
    # Both groups mixed but deliberately not balanced: catches centering across roles.
    # Target IDs are permuted wrt length. Include exact 2/3 boundary and invalid roles 6/7.
    lengths = [3, 1, 4, 2]
    c = torch.tensor([0,1,2,3,4,5,8, 6,6,6,6, 7,7,7, 6,7,8], dtype=torch.uint8)
    t = torch.tensor([1,0,2,3,2,1,0, 3,0,1,3, 1,0,2, 0,3,1])
    v = torch.arange(len(c)) < 14
    short = torch.tensor(lengths) <= 2
    pw = proxy_lut[c.long()] * v
    audit = dict(checked_batches=0, min_coefficient=1., max_relative_mass_error=0., short_mass_gain={'6':0., '7':0.})
    po = proxy_boost(pw, t, c, v, short, audit)
    torch.testing.assert_close(po.double(), oracle(pw,t,c,v,lengths), rtol=2e-7, atol=0)
    early = [args.w_tool,args.w_sys,args.w_user,args.w_think,args.w_reply,args.w_tc_shell,
             args.w_args_synth,args.w_args_copy,args.w_copy_src]
    rows = {}
    # Isolate argument calibration (other base weights held fixed, not a clock replay).
    for name, p in [('early',0.), ('mid',.5), ('late',1.)]:
        lut = torch.tensor(early)
        lut[6:8] = torch.tensor([(1-p)*w+p*args.w_args for w in early[6:8]])
        w = lut[c.long()] * v
        o = verify(tr, w, t, c, v, lengths)
        assert ((o != w).sum().item(), audit['checked_batches']) == (7, 1)
        diff = (o[v].double()/w[v] - po[v].double()/pw[v]).abs().max().item()
        adjusted = torch.zeros_like(w, dtype=torch.float64)
        adjusted[v] = po[v].double()/pw[v]*w[v]
        # Check actual per-example CE coefficients after the global loss divisor too.
        torch.testing.assert_close(o.double()/o.double().sum(), adjusted/adjusted.sum(), rtol=3e-7, atol=0)
        assert diff < 2e-7
        if name == 'early': exact_equal(o, po)
        else: assert not torch.equal(o, po)
        rows[name] = dict(candidate_lut=lut.tolist(), candidate_weights=o.tolist(),
                          raw_max_abs_difference=float((o-po).abs().max()),
                          max_abs_multiplier_difference=diff,
                          max_abs_oracle_error=float((o.double()-oracle(w,t,c,v,lengths)).abs().max()),
                          max_abs_adjusted_normalized_ce_difference=float((o.double()/o.double().sum()-adjusted/adjusted.sum()).abs().max()))
    cases = {'all_invalid': torch.zeros_like(v), 'only_nonargs': v & (c!=6) & (c!=7),
             'all_short': v & short[t], 'all_long': v & ~short[t],
             'empty_synth': v & (c!=6), 'empty_copy': v & (c!=7),
             'pure_synth_mixed_copy': v & ((c!=6)|short[t]), 'mixed_synth_pure_copy': v & ((c!=7)|~short[t])}
    for mask in cases.values():
        # Nonzero invalid sentinels make accidental invalid writes observable.
        verify(tr, proxy_lut[c.long()], t, c, mask, lengths)
    verify(tr, pw[:0], t[:0], c[:0], v[:0], lengths)
    return dict(piece_byte_lengths=lengths, target_ids=t.tolist(), roles=c.tolist(), valid=v.tolist(),
                proxy_lut=proxy_lut.tolist(), proxy_weights=po.tolist(), proxy_audit=audit,
                argument_calibration=rows, edge_cases=['zero_length', *cases])


def smoke(tr, out, args):
    # Reuse argweight's synthetic decoder, tokenizer/tagger, patched model and optimizer fixture.
    text=''.join('<|start_header_id|>assistant<|end_header_id|>\n<tool_call>{"name":"editor","arguments":'+p+'}</tool_call><|eot_id|>' for p in ['{}','{"command":"q é z a longer payload x y z"}','{"command":"q é z a longer payload x y z"}'])
    source_vocab={c:n for c,n in tr._bytes_to_unicode().items()}; tok_path=out/'synthetic.json'; tok_path.write_text(json.dumps({'model':{'vocab':source_vocab},'added_tokens':[]}))
    chunk=np.array(list(text.encode()),np.uint32); offs=np.arange(9)*len(chunk)
    tok=tr.fit_copy_tokenizer(np.tile(chunk,8),np.stack([offs[:-1],offs[1:]],1),tr.SourceDecoder(tok_path),384,8,0); tok.save(str(out/'custom_tok.json'))
    x=np.array([tok.bos_id,*tok.encode(text),tok.eos_id]); cats=tr.ToolArgsTokenTagger(tok).tag_session_slice(x[:-1],0,len(x))
    ti,ci,va=tr.build_dense_targets(x[None],cats[None],np.ones((1,len(x)),bool),tok.eos_id); t,c,v=map(torch.from_numpy,(ti,ci,va))
    lengths = list(map(len,tok.pb))
    assert np.array_equal(tok.pb_lens, lengths)
    base = torch.tensor([args.w_tool,args.w_sys,args.w_user,args.w_think,args.w_reply,args.w_tc_shell,
                         args.w_args_synth,args.w_args_copy,args.w_copy_src])[c.long()] * v
    new = verify(tr, base, t, c, v, lengths)
    tok_short = torch.tensor(lengths)[t] <= 2
    counts = {str(role):dict(short=int(((c==role)&v&tok_short).sum()),
                             long=int(((c==role)&v&~tok_short).sum())) for role in (6,7)}
    assert all(min(group.values()) > 0 for group in counts.values())
    M=tr.M; tr.inkling_sconv.patch(M); tr.inkling_static_sconv.patch(M); tr.inkling_ckpt.patch(M)
    cfg=dict(M.CONFIG,hidden=64,inter=128,layers=4,heads=4,kv_heads=2,head_dim=16,loop_start=0,loop_end=4,seq_len=512,sliding_window_size=8,rel_extent=8,vocab=tok.vocab_size,bos_id=tok.bos_id,eos_id=tok.eos_id,eot_id=tok.token_to_id('<|eot_id|>'))
    model=M.Inkling2Mini(cfg); model.init_weights(381); opt=tr.OZ.ShardedInklingMuonH(model,rank=0,world=1,head_row_eq=.15)
    ids=torch.from_numpy(x); cu,mx=M.doc_boundaries(ids[None],eos_id=tok.eos_id); ws=tr.CK.DenseBF16CEWorkspace(len(x),tok.vocab_size,cfg['hidden'],torch.device('cpu'))
    before={n:p.detach().clone() for n,p in model.named_parameters()}; opt.zero_grads(); h=model.hidden(ids,cu,mx); h.retain_grad(); works=[]
    args_mask=((c==6)|(c==7)).float()*v; z=0.
    loss=tr.CK.FusedDenseBF16CE.apply(h,opt.head_act,t,new,args_mask,new.sum(),None,1.,ws,opt.g_head_sh,works,[torch.zeros(()),torch.zeros(())],None,0.,True,z)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert [n for n,p in model.named_parameters() if p.grad is None] == ['lm_head.weight']
    assert grads and all(g.isfinite().all() for g in [h.grad, ws.gW_fp32_pad, opt.g_head_sh, *grads])
    hidden_norm, head_norm = (float(g.float().norm()) for g in (h.grad, ws.gW_fp32))
    assert hidden_norm > 0 and head_norm > 0
    opt.step(.001,.001,ws.gW_fp32_pad,works)
    state = [*opt.P_sh.values(), *opt.buf_sh.values(), *opt.v_bufs.values(), opt.head_sh, opt.h_mu_sh, opt.h_nu_sh,
             *(a for d in opt.adam.state.values() for a in d.values() if torch.is_tensor(a))]
    assert opt.t == 1 and all(a.isfinite().all() for a in state)
    assert all(p.isfinite().all() for p in model.parameters())
    changes = {n:float((p.detach()-before[n]).abs().max()) for n,p in model.named_parameters()}
    assert changes['lm_head.weight'] > 0 and any(d>0 for n,d in changes.items() if n.startswith('layers.'))
    torch.save(model.state_dict(),out/'model.pt'); (out/'config.json').write_text(json.dumps({'model':cfg}))
    api=M.load(str(out),'cpu').eval(); live=M._M(model,tok,'cpu',cfg['seq_len']).eval(); ids=ids[None]
    with torch.inference_mode():
        y=api.logits(ids)
        assert y.device.type=='cpu' and tuple(y.shape)==(1,len(x),tok.vocab_size) and torch.isfinite(y).all()
        assert torch.equal(y,api.logits(ids)) and torch.equal(y,live.logits(ids))
        ids2=ids.clone(); ids2[0,-2:]=(ids2[0,-2:]+1)%tok.vocab_size
        torch.testing.assert_close(y[:,:-2],api.logits(ids2)[:,:-2],atol=1e-6,rtol=0)
        assert api.detokenize(api.tokenize(text))==text
    return dict(tagged_valid_counts=counts, changed_targets=int((base!=new).sum()), weighted_main_loss=float(loss.detach()),
                finite_parameter_grad_tensors=len(grads), hidden_grad_norm=hidden_norm, fused_head_grad_norm=head_norm,
                finite_optimizer_state_tensors=len(state), finite_parameters_after_step=len(changes), updated_parameter_tensors=sum(v>0 for v in changes.values()),
                head_max_abs_update=changes['lm_head.weight'], strict_reload=True, live_logits_exact=True, repeated_logits_exact=True,
                causal_prefix=True, roundtrip=True, logits_shape=list(y.shape), logits_sha256=digest(y.float().numpy().tobytes()))


def main():
    assert __debug__, 'checks require Python assertions enabled'
    torch.set_num_threads(1); torch.manual_seed(381)
    ctl = json.loads((CONTROL/'attempt.json').read_bytes()); live=Path('/opt/start/data_ref')
    assert digest((live/'DATA_TRACK.md').read_bytes()) == ctl['reference']['track_sha256']
    rec=json.loads((ROOT/'auto/381.json').read_bytes())
    assert all(digest((live/n).read_bytes())==v for n,v in rec['files_sha256'].items())
    archive=CONTROL/'submission.tar.gz'; control_hash=digest(archive.read_bytes()); assert control_hash==ctl['submission_sha256']
    candidate=CANDIDATE/'submission.tar.gz'; candidate_hash=digest(candidate.read_bytes())
    boost,lut,pin = proxy()
    with tarfile.open(candidate) as tar, tarfile.open(archive) as parent:
        names=tar.getnames()
        assert len(names)==len(set(names))==15 and sorted(names)==sorted(parent.getnames())
        unchanged={}; changed=[]
        for m in tar:
            assert m.isfile() and m.name==Path(m.name).name
            data=tar.extractfile(m).read(); assert data==(CANDIDATE/m.name).read_bytes()
            if data==parent.extractfile(m.name).read(): unchanged[m.name]=digest(data)
            else: changed.append(m.name)
        assert changed==['train.py'] and len(unchanged)==14
    # Bind the helper-only assertions to the real main CE path. Strip exactly its three
    # additions and require the remaining syntax (including denominator and aux losses) to be control.
    source = (CANDIDATE/'train.py').read_text(); tree = ast.parse(source)
    helper, = [n for n in tree.body if getattr(n,'name',None)=='redistribute_arg_weight']
    lines = source.splitlines(keepends=True); del lines[helper.lineno-1:helper.end_lineno]; stripped = ''.join(lines)
    base_line = '                w_tot = w_lut_cur.index_select(0, cat_idx) * vf\n'
    hook = '                w_tot = redistribute_arg_weight(w_tot, tgt, cat_tgt, valid, short_piece_lut)\n'
    lut_line = '        short_piece_lut = torch.as_tensor(ctok.pb_lens <= 2, device=device)\n'
    assert stripped.count(base_line+hook)==stripped.count(lut_line)==1
    assert ast.dump(ast.parse(stripped.replace(hook,'').replace(lut_line,'')))==ast.dump(ast.parse((CONTROL/'train.py').read_bytes()))
    sys.path.insert(0,str(CANDIDATE))  # Only import tracked runtime bytes checked against the archive.
    import train as tr
    assert Path(tr.__file__).resolve()==CANDIDATE/'train.py'
    sys.argv=['train.py','--data','/unused','--out','/unused','--seed','381']
    args=tr.parse()
    with tempfile.TemporaryDirectory() as tmp:
        return dict(device='cpu', torch=str(torch.__version__), seed=381, control_sha256=control_hash,
                    archive_sha256=candidate_hash, member_count=len(names), main_ce_wiring_checked=True, changed_members=changed, unchanged_sha256=unchanged,
                    proxy=pin, comparison=comparison(tr,boost,lut,args), smoke=smoke(tr,Path(tmp),args))


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
