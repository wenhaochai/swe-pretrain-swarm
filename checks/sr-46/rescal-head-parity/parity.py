"""CPU functional test; run with python -I -B. JSON on stdout only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.dont_write_bytecode = True
import numpy as np
import torch

SEED, L, CHUNKS = 4605, 48, (1, 3, 8, 1024)
# Absolute per-entry error budgets (no relative allowance).
TOL = dict(logits=4e-6, probability=5e-7, expected=3e-6, bias=6e-7,
           judge_bits=4e-6, frozen_logits=4e-6)
BOS, EOS = '<|begin_of_text|>', '<|end_of_text|>'
SH, EH, EOT = '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'
OPEN, CLOSE = '<tool_call>', '</tool_call>'


def fixture(score, appl, m):
    """Literal byte ranges below are independent of the judge's regex and offsets."""
    def turn(role, body):
        return SH + role + EH + '\n' + body + EOT

    def call(arg):
        return OPEN + '\n{"name": "f", "arguments": ' + arg + '}\n' + CLOSE

    a, b = '{"x":"é12"}', '{"xy":45678}'
    docs = [(BOS + turn('user', call('{"ignore":1}')) + turn('assistant', call(a)) + EOS
             + BOS + turn('assistant', call(b)) + EOS, [a, b]),
            (turn('assistant', call(b)) + EOS, [b]),
            (BOS + turn('user', call(a)) + turn('assistant', 'no call') + EOS, [])]
    for text, args in docs:
        ids = m.tokenize(text)
        assert m.detokenize(ids) == text
        off = appl.decode_offsets(m, ids, text)
        assert np.array_equal(off, m.token_offsets(text))
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        assert [text[i:j] for i, j in spans] == args
        mask = score.model_output_mask(text, off, spans)
        data = text.encode(); ranges = []
        for arg in args:
            raw = arg.encode(); assert data.count(raw) == 1
            i = data.index(raw); ranges.append((i, i + len(raw)))
        byte_end = np.cumsum([len(m.tok.pb[i]) for i in ids]); last = byte_end - 1
        expected = [any(i <= p < j for i, j in ranges) for p in last]
        assert expected == mask.tolist() and byte_end[-1] == len(data)
        if args:  # Merges crossing each edge: last character decides, not overlap.
            for i, j in ranges:
                enter, leave = int(np.searchsorted(last, i)), int(np.searchsorted(last, j-1))
                assert m.tok.pb[ids[enter]] == b' {' and mask[enter]
                assert m.tok.pb[ids[leave]] == b'}}' and not mask[leave]
        yield torch.tensor(ids), torch.tensor(mask)


def selected(m, job, x, select, chunk, audit=None):
    """Only hidden and the mask are window-sized. Never project an unselected row."""
    observed = torch.zeros(m.model.c['vocab'], dtype=torch.long)
    expected = torch.zeros_like(observed, dtype=torch.float64)
    pos = select[1:].nonzero().flatten()  # target at local k+1, predictor k
    if not pos.numel():
        return observed, expected
    cu, mx = job.doc_boundaries(x[None], eos_id=m.eos_id)
    h = m.model.hidden(x, cu, mx)
    w = m._get_head_t(h.dtype)
    assert h.device.type == 'cpu' and h.dtype == w.dtype == torch.float32
    for ix in pos.split(chunk):
        z = (h.index_select(0, ix) @ w).float()  # exact CPU projection in _M.logits
        p = z.double().softmax(-1)
        observed += torch.bincount(x[ix+1], minlength=w.shape[1])
        expected += p.sum(0)
        if audit is not None:
            audit(ix, z, p)
    return observed, expected


def residual(o, e):
    return (0.5 * ((o.double()+1)/(e+1)).log()).float()


@torch.no_grad()
def run(src, judge):
    sys.path[:0] = [str(src), str(judge)]
    import model as job
    from nanotb import appl, bpb, score
    assert Path(job.__file__).resolve() == src/'model.py'
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.manual_seed(SEED); torch.use_deterministic_algorithms(True)
    ranks = {bytes([i]): i for i in range(256)}
    ranks.update({b' {':256, b'}}':257})
    specs = {s:258+i for i,s in enumerate((BOS,EOS,SH,EH,EOT,OPEN,CLOSE))}
    v = len(ranks)+len(specs)
    tok = job.CopyTikTok(r'(?s:.+)', ranks, specs, v, specs[BOS], specs[EOS])
    cfg = dict(vocab=v, bos_id=tok.bos_id, eos_id=tok.eos_id, layers=2, hidden=32, inter=64,
               heads=2, kv_heads=1, head_dim=16, d_rel=8, rel_extent=32, ngram_rows=31,
               ngram_dim=16, sliding_window_size=32, seq_len=L)
    net = job.Inkling2Mini(cfg); net.init_weights(SEED); net.memory.ngram_proj.weight.fill_(0.03)
    m = job._M(net,tok,'cpu',L).eval()
    assert m.bos_id is None and net.lm_head.bias is None
    maxima = {k:0. for k in TOL}

    def compare(key, a, b):
        torch.testing.assert_close(a,b,rtol=0,atol=TOL[key])
        err = (a-b).abs().max().item()
        maxima[key] = max(maxima[key], err)
        return err

    zero_o = torch.zeros(v, dtype=torch.long); zero_e = zero_o.double()
    ref_o,ref_e = zero_o.clone(),zero_e.clone()
    fits = {c:(zero_o.clone(),zero_e.clone()) for c in CHUNKS}
    peak = dict.fromkeys(CHUNKS,0); totals = []
    for ids,mask in fixture(score,appl,m):
        judge_bits = bpb.token_bits(m,ids.tolist(),'cpu',max_window=L)
        assert np.isnan(judge_bits[0]) and np.isfinite(judge_bits[1:]).all()
        seen = torch.zeros_like(ids); windows = empty = 0
        for lo,hi,s,prepend in bpb.plan(len(ids), L, m.bos_id, int(ids[0])):
            assert not prepend
            windows += 1; x = ids[lo:hi]
            # Dense oracle: public full logits and probabilities at every position,
            # indexed by absolute target indices from the judge's newly scored range.
            full = m.logits(x[None])[0]; probs = full.double().softmax(-1)
            # Independent dense linear map: native [V,D] weights, no cached head.
            cu, mx = job.doc_boundaries(x[None], eos_id=m.eos_id)
            dense = torch.nn.functional.linear(net.hidden(x, cu, mx), net.lm_head.weight)
            compare('logits',dense,full)
            compare('probability',dense.double().softmax(-1),probs)
            glob = torch.arange(max(s,lo+1),hi); glob = glob[mask[glob]]
            rows = glob-lo-1; seen[glob] += 1
            o = torch.bincount(ids[glob], minlength=v); e = probs[rows].sum(0)
            ref_o += o; ref_e += e
            if len(rows):
                bits = -probs[rows,ids[glob]].log2()
                compare('judge_bits',bits,torch.from_numpy(judge_bits[glob.numpy()]))
            else:
                empty += 1
            local = mask[lo:hi].clone(); local[:s-lo] = False
            for c in CHUNKS:
                visited = []
                def audit(ix,z,p):
                    visited.extend(ix.tolist()); peak[c] = max(peak[c],len(ix))
                    compare('logits',z,full[ix]); compare('probability',p,probs[ix])
                so,se = selected(m,job,x,local,c,audit)
                assert visited == rows.tolist() and torch.equal(so,o)
                compare('expected',se,e); compare('bias',residual(so,se),residual(o,e))
                if not visited:
                    assert not se.any() and not residual(so,se).any()
                fits[c][0].add_(so); fits[c][1].add_(se)
        assert torch.equal(seen, mask.long())  # first token isn't a labeled target
        totals.append(dict(tokens=len(ids), selected=int(seen.sum()), windows=windows,
                           empty_windows=empty, literal_bos=int(ids[0])==tok.bos_id))
    assert maxima['judge_bits'] < TOL['judge_bits'] and m._mm_fp32_out is False
    assert totals[-1]['selected']==0 and totals[0]['selected']>0 and not totals[1]['literal_bos']
    assert 0 < ref_o.sum() and abs((ref_e.sum()-ref_o.sum()).item())<1e-10
    for so,se in fits.values():
        assert torch.equal(so,ref_o); compare('expected',se,ref_e)
        compare('bias',residual(so,se),residual(ref_o,ref_e))
    bias = residual(*fits[3]); assert bias.max() > 0 and bias.min() < 0

    def calibrated(x):
        return m.logits(x) + bias  # fixed at every position, no access to masks or targets

    probe = torch.tensor([[tok.bos_id,61,79,35,tok.eos_id,78,52,99,64]])
    before = calibrated(probe); saved = bias.clone()
    mut = probe.clone(); mut[:,3:] = torch.tensor([23,17,91,88,86,19])
    changed = calibrated(mut)
    checks = {'suffix':compare('frozen_logits',before[:,:3],changed[:,:3])}
    assert (before[:,3:]-changed[:,3:]).abs().max() > .01
    checks['post_eos_vs_fresh'] = compare('frozen_logits',before[:,5:],calibrated(probe[:,5:]))
    checks['batch_isolation'] = compare('frozen_logits',before,calibrated(torch.cat((mut,probe)))[1:])
    checks['replay_after_interleaving'] = compare('frozen_logits',before,calibrated(probe))
    assert torch.equal(saved,bias)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    paths = [src/f for f in ('model.py','inkling_attn_fused.py','inkling_attnres.py','inkling_sconv.py')]
    paths += [Path(mod.__file__) for mod in (score,appl,bpb)] + [Path(__file__)]
    return dict(status='pass',seed=SEED,device='cpu',torch=torch.__version__,source_sha256={p.name:sha(p) for p in paths},
                model_overrides=cfg, head_dtype=str(m._w_t_cache.dtype), cuda_mm_fp32_out=m._mm_fp32_out,
                sessions=totals, chunk_sizes=CHUNKS, max_projected_rows_per_chunk=peak,
                observed_mass=int(ref_o.sum()), expected_mass=float(ref_e.sum()), bias_range=[float(bias.min()),float(bias.max())],
                max_abs_error=maxima, absolute_tolerances=TOL, calibrated_checks_max_abs=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job5',type=Path,default=Path('/workspace/inkling2-hydra-sysmacro46'))
    parser.add_argument('--judge',type=Path,default=Path('/task'))
    args = parser.parse_args()
    if not sys.flags.isolated or not __debug__:
        parser.error('run with python -I (assertions enabled)')
    print(json.dumps(run(args.job5.resolve(),args.judge.resolve()),indent=2,allow_nan=False))
