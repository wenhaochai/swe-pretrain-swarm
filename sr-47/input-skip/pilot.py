"""Paired CPU screen on an existing train-only miniature fixture; not a submission."""
import argparse
from collections import deque
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, '/opt/start/arch/qwen3')
from model import CONFIG, Qwen3, rms_norm, rope_tables
sys.path.append('/task')
from nanotb import bpb, score


def main():
    p = argparse.ArgumentParser()
    for key in ('fixture', 'codec', 'codec_source'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--panel', choices=['eval', 'full-eval'], default='eval')
    p.add_argument('--updates', type=int, default=80)
    p.add_argument('--layers', type=int, choices=(4, 8), default=4)
    p.add_argument('--seeds', nargs='+', type=int, default=[47, 71])
    p.add_argument('--seconds', type=float, default=None)
    args = p.parse_args()
    if args.updates < 8:
        p.error('need at least eight updates for SWA')
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.codec_source))
    spec = importlib.util.spec_from_file_location('mini_codec', args.codec_source / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    tok = mod.CopyTikTok.load(str(args.codec))
    src = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    root = args.fixture / 'input/train'
    raw = np.fromfile(root / 'tokens.bin', dtype=np.uint32)
    docs = [torch.tensor(tok.encode(src.decode(raw[a:b].tolist(), skip_special_tokens=False)))
            for a, b in np.load(root / 'offsets.npy')]
    T = 128
    docs = [d for d in docs if len(d) >= T + 2]
    panel = []
    for line in (args.fixture / args.panel / 'sessions.jsonl').read_text().splitlines():
        text = json.loads(line)['text']
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        spans = score.assistant_spans(text)
        calls = score.tool_call_spans(text, spans)
        ag = score.tool_args_spans(text, calls)
        off = np.asarray(tok.token_offsets(text))
        mask = np.logical_and.reduce([score.model_output_mask(text, off, s) for s in (spans, calls, ag)])
        panel.append((ids, mask, score.span_bytes(text, ag)))
    for pair, seed in enumerate(args.seeds):
        rng = np.random.default_rng(seed)
        batches = []
        for _ in range(args.updates):
            rows = []
            for _ in range(2):
                d = docs[rng.integers(len(docs))]
                j = rng.integers(len(d) - T - 1)
                rows.append(d[j:j + T + 2])
            batches.append(torch.stack(rows))
        for skip in ((False, True) if pair % 2 == 0 else (True, False)):
            torch.manual_seed(seed)
            width = 128
            net = Qwen3(dict(CONFIG, hidden=64, inter=width, heads=4, kv_heads=2, head_dim=16,
                             layers=args.layers, seq_len=T, vocab=tok.vocab_size))
            net.init_weights(seed)
            if skip:
                net.input_gate = torch.nn.Parameter(torch.zeros(()))
            mtp = torch.nn.Linear(64, tok.vocab_size, bias=False)
            opt = torch.optim.AdamW([*net.parameters(), *mtp.parameters()], lr=.002)
            rope = rope_tables(T, 16, CONFIG['rope_theta'], 'cpu')

            def hidden(ids):
                B, L = ids.shape
                cs = [v[:L].repeat(B, 1) for v in rope]
                cu = torch.arange(B + 1, dtype=torch.int32) * L
                if not skip:
                    return net.hidden(ids.reshape(-1), *cs, cu, L).float()
                x = net.embed(ids.reshape(-1)).to(torch.bfloat16)
                identity = F.rms_norm(x.float(), (x.shape[-1],), eps=net.c['eps'])
                for i, layer in enumerate(net.layers):
                    if i == len(net.layers) - 1:
                        x = (x.float() + net.input_gate * identity).to(x.dtype)
                    x = layer(x, *cs, cu, L)
                return rms_norm(x, net.norm, net.c['eps']).float()

            class Runner:
                context = T
                bos_id = None

                def logits(self, ids):
                    return net.lm_head(hidden(ids)).reshape(*ids.shape, -1)

            start = time.perf_counter()
            avg = {}
            tail = deque(maxlen=8)
            for step, batch in enumerate(batches):
                h = hidden(batch[:, :T])
                loss = F.cross_entropy(net.lm_head(h), batch[:, 1:T+1].reshape(-1))
                loss += .15 * F.cross_entropy(mtp(h), batch[:, 2:].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
                if args.seconds is not None:
                    tail.append({n: w.detach().clone() for n, w in net.named_parameters()})
                    if time.perf_counter() - start >= args.seconds:
                        break
                elif step >= args.updates - 8:
                    for n, w in net.named_parameters():
                        if n not in avg:
                            avg[n] = w.detach().clone()
                        else:
                            avg[n].add_(w.detach())
            seconds = time.perf_counter() - start
            if args.seconds is not None:
                assert seconds >= args.seconds and len(tail) == 8
                avg = {n: torch.stack([snap[n] for snap in tail]).sum(0) for n in tail[0]}
            with torch.no_grad():
                for n, w in net.named_parameters():
                    w.copy_(avg[n] / 8)
                bits = sum(np.nansum(bpb.token_bits(Runner(), ids, 'cpu')[mask]) for ids, mask, _ in panel)
            nbytes = sum(n for _, _, n in panel)
            print(json.dumps(dict(seed=seed, skip=skip, gate=float(net.input_gate.detach()) if skip else None, updates=step+1, positions=(step+1)*2*T,
                                  layers=args.layers, width=width, scoring_params=sum(w.numel() for w in net.parameters()),
                                  optimizer_loop_seconds=seconds, bytes_args=nbytes, bpb=bits/nbytes)), flush=True)


if __name__ == '__main__':
    main()
