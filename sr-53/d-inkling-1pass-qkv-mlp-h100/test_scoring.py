"""Probe a fresh saved one-pass checkpoint using judge helpers on synthetic text only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, '/task')
sys.path.insert(0, str(ROOT / 'job'))
from nanotb.bpb import causal_check, stateless_probe_check, stateless_probe_init
from nanotb.score import valid_offsets
import model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default='/task/tokenizer/tokenizer.json')
    ap.add_argument('--fused', action='store_true', help='exercise Triton under TRITON_INTERPRET=1 on CPU')
    args = ap.parse_args()
    if args.fused:
        assert os.environ.get('TRITON_INTERPRET') == '1'
        import inkling_mlp_fused, inkling_qkv_fused
        inkling_mlp_fused.patch(M)
        inkling_qkv_fused.patch(M)
    torch.set_num_threads(1)
    vocab = Tokenizer.from_file(args.tokenizer).get_vocab_size()
    cfg = dict(M.CONFIG, vocab=vocab, hidden=32, inter=64, layers=6, heads=2,
               kv_heads=1, head_dim=16, d_rel=8, rel_extent=16, sliding_window_size=8,
               loop_start=3, loop_end=6, loop_num_passes=1, checkpoint_loop=False, seq_len=32)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        m = M.Inkling2Mini(cfg)
        m.init_weights(53)
        torch.save(m.state_dict(), path / 'model.pt')
        (path / 'config.json').write_text(json.dumps({'model': cfg}))
        shutil.copyfile(args.tokenizer, path / 'tokenizer.json')
        api = M.load(tmp, 'cpu').eval()
        text = 'The input contains a square, two circles, and a triangle. Which shapes have corners?'
        ids = api.tokenize(text)
        assert api.detokenize(ids) == text
        assert valid_offsets(api.token_offsets(text), ids, text, api)
        probe = stateless_probe_init(api, ids, 'cpu')
        causal = causal_check(api, ids, 'cpu', n_pos=2, tol=0.)
        state = stateless_probe_check(api, probe, 'cpu', tol=0.)
        assert causal['ok'] and state['ok'], (causal, state)
        # A document after EOS may not read the prefix. Keep its length and the launch shape fixed.
        x = torch.tensor([ids[:4] + [M.EOS_ID] + ids[:6]])
        y = x.clone()
        y[0, :4] = torch.tensor(ids[-4:])
        doc_diff = float((api.logits(x)[:, 5:] - api.logits(y)[:, 5:]).abs().max())
        assert doc_diff == 0., doc_diff
        print(json.dumps(dict(fused=args.fused, roundtrip=True, offsets=True, causal=causal['max_diff'], stateless=state['max_diff'], doc_diff=doc_diff)))


if __name__ == '__main__':
    main()
