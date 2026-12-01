"""Synthetic CPU regression test. Run: python -I -B scorer_causality.py SOURCE_DIR"""
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", NANOTB_TRITON_CPU="0", NANOTB_CPU_BF16_TEST="0")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import torch
import model as M
import pointer as P
import rendercopy as R


def toy_tokenizer():
    names = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
             "<think>", "</think>", "<|eot_id|>", "<bos>", "<eos>"]
    special = {name: 256 + i for i, name in enumerate(names)}
    return M.CopyTikTok(r"(?s:.)", {bytes([i]): i for i in range(256)}, special,
                        256 + len(names), special['<bos>'], special['<eos>'])


def fit_toy_bonus(tok, wrap):
    # Fit on a separate synthetic call and feed the serialized weights through _M.
    seq = tok.encode('<tool_response>lamp\nmap</tool_response><tool_call>lamp lamp lamp</tool_call>')
    with torch.no_grad():
        logits = wrap.logits(torch.tensor([seq]))[0]
        pos, cand, feat = map(torch.as_tensor, R.candidates(seq, tok))
        feat, _, _ = R.enrich(logits[pos], cand, feat)
        hit = (cand == torch.tensor(seq)[pos + 1, None]) & feat[:, :, 0].bool()
        assert hit.any()
    bonus = R.Bonus()
    opt = torch.optim.AdamW(bonus.parameters(), lr=0.007)
    for _ in range(5):
        b = bonus(feat)
        target_lp = logits[pos].log_softmax(-1).gather(1, torch.tensor(seq)[pos+1, None])
        loss = (b.exp().sum(1).log1p() - ((b-target_lp).exp()*hit).sum(1).log1p()).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.tolist() for k, v in bonus.state_dict().items()}


def main():
    # Force multi-block pooling on these short toy sequences; keep training path unchanged.
    original_pool = M._pool_rows
    def small_blocks(*args, chunk=0, real=None):
        got = original_pool(*args, chunk=min(chunk, 8), real=real)
        assert torch.equal(got, original_pool(*args))
        return got
    M._pool_rows = small_blocks
    torch.set_num_threads(1)
    torch.manual_seed(45)
    tok = toy_tokenizer()
    cfg = dict(M.CONFIG, layers=20, mlp_dim=64, hidden=32, heads=4, kv_heads=4, head_dim=64, rope_dim=32,
               vocab=tok.vocab_size, bos_id=tok.bos_id, eos_id=tok.eos_id,
               eot_id=tok.token_to_id('<|eot_id|>'), call_open_id=tok.token_to_id('<tool_call>'),
               call_close_id=tok.token_to_id('</tool_call>'), seq_len=128)
    net = M.MHGAU(cfg).eval()
    device = torch.device('cpu')
    bare = M._M(net, tok, device, 128)
    ptr_only = M._M(net, tok, device, 128)
    _, _, canon, _ = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
    ptr_only.pointer = P.SessionPointer(cfg['hidden'], *P.tables(tok, canon)).eval()
    full = M._M(net, tok, device, 128, dyn_cfg={'enabled': False, 'bonus': fit_toy_bonus(tok, ptr_only)})
    full.pointer = ptr_only.pointer

    # The edit begins within a call, after escaped response and raw-history matches.
    prefix = '<tool_response>ab\ncd ab</tool_response><tool_call>ab\\ncd ab'
    row = tok.encode(prefix + ' abcd</tool_call>')
    cut = len(tok.encode(prefix))
    altered = tok.encode(prefix + ' xyzw</tool_call>')
    cut += 1  # the space is also unchanged
    assert row[:cut] == altered[:cut] and row[cut] != altered[cut]
    ids = torch.tensor([row, altered]); B,T = ids.shape
    ix = P.call_positions(ids[0], tok.token_to_id('<tool_call>'), tok.token_to_id('</tool_call>'), cfg['eot_id'])
    p,c,f = R.candidates(row,tok)
    assert cut-1 in ix and cut in ix and (f[p<cut,:,2] > 0).any()
    def delta(a,b): return (a-b).abs().max().item()
    def hidden(batch):
        cu,ml,pos,dk = M.doc_boundaries_and_pos(batch,tok.eos_id)
        flat = batch.flatten()
        return net.hidden(flat, bare._rope[0][pos], bare._rope[1][pos], dk, cu, ml,
                          log_pos=torch.log1p(pos.float()/16), sink_local=(~dk)|(flat==cfg['eot_id']))
    with torch.no_grad():
        h = hidden(ids)
        assert h.shape == (B*T,cfg['hidden']) and h.isfinite().all()
        base, ptr, out = [w.logits(ids) for w in (bare,ptr_only,full)]
        assert all(a.shape == (B,T,tok.vocab_size) and a.isfinite().all() for a in (base,ptr,out))
        q=ix[ix<cut]
        # Compare log probabilities here; additive row offsets are not a scorer effect.
        ptr_effect = delta(base[0,q].log_softmax(-1),ptr[0,q].log_softmax(-1))
        bonus_effect = delta(ptr[0,q].log_softmax(-1),out[0,q].log_softmax(-1))
        assert min(ptr_effect,bonus_effect)>1e-3
        prefix_err = delta(out[0,:cut],out[1,:cut]); suffix_effect = delta(out[0,cut:],out[1,cut:])
        # Repeat at an identical row offset and tensor shape, so batch-position
        # roundoff is not mistaken for a response to the suffix perturbation.
        single = [full.logits(seq[None])[0] for seq in ids]
        single_err = delta(single[0][:cut],single[1][:cut])
        assert single_err < 2e-5
        print(f'hidden={tuple(h.shape)} logits={tuple(out.shape)} prefix_tokens={cut} single_prefix_err={single_err:.9g} '
              f'call_prefix_queries={len(q)} pointer_effect={ptr_effect:.9g} bonus_effect={bonus_effect:.9g} '
              f'prefix_err={prefix_err:.9g} suffix_effect={suffix_effect:.9g}',flush=True)
        assert prefix_err < 2e-5 and suffix_effect > 1e-3

        # Vary prior doc length across all four stride phases, always preserving EOS.
        # Standalone comparison additionally catches a patch grid anchored to the batch.
        doc = tok.encode('second ab ab')
        solo = hidden(torch.tensor([doc]))
        same_err = solo_err = before_effect = 0.
        for n in (4,5,6,7):
            x = torch.tensor([tok.encode('a'*n)+[tok.eos_id]+doc]); y=x.clone(); y[0,:n]=ord('z')
            hx,hy=hidden(x),hidden(y)
            same_err=max(same_err,delta(hx[n+1:],hy[n+1:]))
            solo_err=max(solo_err,delta(hx[n+1:],solo))
            before_effect=max(before_effect,delta(hx[:n],hy[:n]))
        print(f'doc_prior_edit_err={same_err:.9g} doc_standalone_err={solo_err:.9g} prior_doc_effect={before_effect:.9g}',flush=True)
        assert max(same_err,solo_err) < 2e-5 and before_effect > 1e-3

        # Short documents and suffixes that change the number of emissions in this same batch.
        g = torch.Generator().manual_seed(2701)
        seq = torch.randint(4, 240, (2, 67), generator=g)
        seq[:, :3] = tok.eos_id
        seq[0, [12, 14, 40]] = tok.eos_id
        ref = hidden(seq).reshape(2, 67, -1)
        err = 0.
        for cut2 in (1, 2, 3, 4, 5, 6, 7, 8, 13, 15, 27, 64, 66):
            changed = seq.clone(); changed[:, cut2:] = tok.eos_id
            alt = hidden(changed).reshape(2, 67, -1)
            err = max(err, delta(ref[:, :cut2], alt[:, :cut2]))
        print(f'variable_emission_count_prefix_err={err:.9g}', flush=True)
        assert err < 4e-5

        sys.path.insert(0, '/task')
        from nanotb.bpb import causal_check
        text = (prefix + ' abcd</tool_call><|eot_id|>')*9
        stream = tok.encode(text)
        for seed in (0, 1, 2):
            res = causal_check(full, stream, device, n_pos=4, tol=1e-3, seed=seed)
            print('judge causality', seed, res['max_diff'], flush=True)
            assert res['ok']
        # Check statelessness on the SAME wrapper after scoring intervening inputs.
        again = full.logits(ids)
        assert torch.equal(again, out)
        assert full.detokenize(full.tokenize(text)) == text
        print('stateless replay and roundtrip passed')

if __name__ == '__main__':
    main()
