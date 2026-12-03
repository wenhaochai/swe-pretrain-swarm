"""Synthetic only; run with python -IB. No training, fitting, or retained checkpoint."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
BASE = WS / 'inkling2-hydra-sysmacro46'
CAND = WS / 'inkling2-sysmacro-conflict46'
sys.path[:0] = [str(CAND), '/task']
from nanotb import score
from nanotb.appl import decode_offsets


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Search backward over already visible tokens; no grouping, sorting or source helper.
def oracle(row, eos):
    start = 0
    choices, orders = [], []
    for i, t in enumerate(row):
        choice, order = -1, 0
        if t == eos:
            start = i + 1
        else:
            for k in (8, 4, 2):
                for prev in range(i-1, start+k-2, -1):
                    if row[prev-k+1:prev+1] == row[i-k+1:i+1]:
                        choice, order = row[prev+1], k
                        break
                if order:
                    break
        choices.append(choice)
        orders.append(order)
    return choices, orders


def conflict_flags(row,eos):
    flags=[]; start=0
    for i,t in enumerate(row):
        flag=False
        if t==eos:start=i+1
        for k in (8,4,2):
            if i-k+1<start:continue
            prev=[j+1 for j in range(start+k-1,i) if row[j-k+1:j+1]==row[i-k+1:i+1]]
            if prev:
                flag=len(prev)>=2 and row[prev[-2]]!=row[prev[-1]];break
        flags.append(flag)
    return flags


def main(tmp):
    torch.set_num_threads(1)
    torch.manual_seed(46)
    base = module('base_model', BASE / 'model.py')
    cand = module('candidate_model', CAND / 'model.py')
    ref = module('copy_reference', WS / 'hydra-causalcopy46/vector.py')
    specials = {s: 256+i for i, s in enumerate([base.BOS_TEXT, '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>', base.EOT_TEXT])}
    body = '\n\nSynthetic system body.'
    tok = base.CopyTikTok(base.COPY_BPE_PAT, {bytes([i]): i for i in range(256)}, specials, 272, 256, 257, {body: 261})
    eos = tok.eos_id
    cfg = dict(vocab=tok.vocab_size, eos_id=eos, bos_id=tok.bos_id, seq_len=384, hidden=32, inter=64, layers=6,
               heads=2, kv_heads=1, head_dim=16, ngram_rows=31, ngram_dim=16, rel_extent=32, d_rel=8, sliding_window_size=32)
    net = base.Inkling2Mini(cfg)
    net.init_weights(46)
    with torch.no_grad():
        net.memory.ngram_proj.weight.normal_(std=.03)  # exercise a non-silent Hydra memory, no training
    torch.save(net.state_dict(), tmp / 'model.pt')
    (tmp / 'config.json').write_text(json.dumps({'model':cfg}))
    tok.save(str(tmp / 'custom_tok.json'))
    def load(src):
        return score.load_model(str(src), str(tmp), torch.device('cpu')).eval()
    a, b = load(BASE), load(CAND)
    snapshots = {k: v.clone() for k,v in net.state_dict().items()}
    def check_state(w):
        sd = w.model.state_dict()
        assert sd.keys() == snapshots.keys() and all(torch.equal(sd[k], v) for k,v in snapshots.items())
        assert not any(m.training for m in w.model.modules())
    check_state(a); check_state(b)
    rng = np.random.default_rng(46)
    for n in (0, 1, 2, 7, 8, 9, 32, 99):
        for _ in range(16):
            row = rng.choice([1, 2, 3, eos], size=n).tolist()
            picks, orders = oracle(row, eos)
            found,flags=cand._copy_candidates(row,eos); np.testing.assert_array_equal(found,picks); np.testing.assert_array_equal(flags,conflict_flags(row,eos))
            rc, ro = ref.candidates(row, eos)
            np.testing.assert_array_equal(rc, picks); np.testing.assert_array_equal(ro, orders)
    err = 0.
    def evaluate(x):
        nonlocal err
        saved = x.clone()
        z, y = a.logits(x), b.logits(x)
        assert x.equal(saved) and y.shape == (*x.shape, cfg['vocab']) and y.dtype == torch.float32
        assert y.isfinite().all() and not y.requires_grad
        expected = z.double().softmax(-1)
        sparse = torch.zeros_like(z, dtype=torch.bool)
        for bi, row in enumerate(x.tolist()):
            picks, orders = oracle(row, eos)
            found,flags=cand._copy_candidates(row,eos); np.testing.assert_array_equal(found,picks); np.testing.assert_array_equal(flags,conflict_flags(row,eos))
            for i, p in enumerate(picks):
                if p >= 0:
                    sparse[bi,i,p] = True
                    weight=.2 if flags[i] else .8
                    expected[bi,i] *= 1-weight
                    expected[bi,i,p] += weight
        assert torch.equal(z[~sparse], y[~sparse]) and (y[sparse] > z[sparse]).all()
        actual = y.double().softmax(-1)
        err = max(err, (actual-expected).abs().max().item() if x.numel() else 0.)
        torch.testing.assert_close(actual, expected, atol=6e-7, rtol=2e-6)
        return y
    # End in a suffix where the latest 8-, 4- and 2-token hits predict different successors.
    seq = [1,2,3,4,5,6,7,8,21, 5,6,7,8,22, 7,8,23, 1,2,3,4,5,6,7,8]
    picks, orders = oracle(seq, eos)
    assert (picks[12],orders[12],picks[15],orders[15],picks[-1],orders[-1]) == (21,4,22,2,21,8)
    # Latest of two equally long matches, with overlapping occurrences also exercised.
    alt = [7,8,44,7,8,45,7,8,9,9,9,9]
    assert oracle(alt,eos)[0][7] == 45 and conflict_flags(alt,eos)[7]
    row = seq + [eos,eos] + alt + [eos] + seq
    x = torch.tensor([row, list(reversed(row))])
    y = evaluate(x)
    # The only inherited lazy state is static head cache/capability initialization.
    warmed = vars(b).copy(); cache = b._w_t_cache.clone(); ver = {k:v._version for k,v in b.model.named_parameters()}
    # Genuine new suffix, plus a physically truncated prefix. Exclude accidental identity.
    cut = 20
    future = x.clone(); future[:,cut:] = 70
    yf = evaluate(future)
    assert x[:,:cut].equal(future[:,:cut]) and not x[:,cut:].equal(future[:,cut:])
    assert not yf[:,cut:].equal(y[:,cut:])
    torch.testing.assert_close(y[:,:cut], yf[:,:cut], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y[:,:cut], evaluate(x[:,:cut]), atol=1e-5, rtol=1e-5)
    # Same query, genuinely changed observed successor. The dense oracle checks both outputs.
    pre = x.clone(); pre[0,8] = 33
    assert pre[0,9:].equal(x[0,9:]) and oracle(pre[0].tolist(),eos)[0][24] == 33
    yp = evaluate(pre)
    assert not yp[0,24].equal(y[0,24])
    assert yp[0,len(seq)+1:].equal(y[0,len(seq)+1:]) and yp[1].equal(y[1])
    # Multiple real document resets (including consecutive EOS); score each segment alone.
    for k in range(2):
        torch.testing.assert_close(evaluate(x[k:k+1])[0], y[k], atol=1e-5, rtol=1e-5)
        starts = [0] + [i+1 for i,t in enumerate(x[k].tolist()) if t == eos]
        for s,e in zip(starts, starts[1:]+[x.shape[1]]):
            if s < e:
                torch.testing.assert_close(evaluate(x[k:k+1,s:e])[0], y[k,s:e], atol=1e-5, rtol=1e-5)
    assert evaluate(x.flip(0)).equal(y.flip(0))
    evaluate(torch.ones(1,180,dtype=torch.long))  # hit count spans the 128-row chunk boundary
    for shape in ((0,0),(0,7),(2,0)):
        evaluate(torch.empty(shape,dtype=torch.long))
    assert evaluate(x).equal(y)
    check_state(a); check_state(b)
    assert vars(b).keys() == warmed.keys() and all(v is vars(b)[k] for k,v in warmed.items())
    assert cache.equal(b._w_t_cache) and ver == {k:v._version for k,v in b.model.named_parameters()}
    header = base.BOS_TEXT + base.SYSTEM_HEADER + body + base.EOT_TEXT
    texts = ['', 'café 中🙂é', header, header + '<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "fixture", "arguments": {"key": "café café café"}}\n</tool_call>' + base.EOT_TEXT]
    for text in texts:
        ids = b.tokenize(text)
        assert a.tokenize(text) == ids and a.detokenize(ids) == b.detokenize(ids) == text
        if text.startswith(header): assert ids.count(261) == 1
        np.testing.assert_array_equal(np.asarray(b.token_offsets(text)).reshape(-1,2), decode_offsets(b,ids,text))
    sessions = tmp / 'sessions.jsonl'
    sessions.write_text(''.join(json.dumps(dict(id=str(i),text=t))+'\n' for i,t in enumerate([texts[-1],texts[-1].replace('café','abc')*2])))
    result = score.run(str(CAND), str(tmp), str(sessions), None, gpus=0, stateless=True, causal=True, max_window=64)
    assert result['sessions'] == 2 and result['bytes_tool_args'] > 0 and np.isfinite(result['bpb_tool_args'])
    assert all(result[k] for k in ('roundtrip_check','offsets_check','causal_check','stateless_check','test_time_adaptation'))
    assert result['causal']['checks'] and not result['stateless']['skipped'] and result['tta_mode'] == 'within_window'
    print(f'PASS: 128 oracle cases, real wrappers, conflict decisions and noncandidate logits checked, max dense probability error {err:.3g}.')
    print('PASS local CPU scorer:', {k:result[k] for k in ('sessions','bytes_tool_args','tta_mode')}, 'causal/stateless max diffs', result['causal']['max_diff'], result['stateless']['max_diff'])


if __name__ == '__main__':
    assert not sys.flags.optimize
    with TemporaryDirectory() as d:
        main(Path(d))
