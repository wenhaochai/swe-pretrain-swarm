"""Train-only byte-argument diagnostic for actual interpreted AttnRes VJPs.
Reduced width/context; not the production optimizer, tokenizer, GPU or dev metric.
Nothing derived from the data is written to disk.
"""
import argparse
from contextlib import ExitStack
import gzip
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ['TRITON_INTERPRET'] = '1'
import torch
import torch.nn.functional as F
sys.path.append('/task')  # judge-provided span helpers
from nanotb.score import assistant_spans, tool_args_spans, tool_call_spans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'job'))
sys.path.insert(0, str(ROOT))
import model as M
import inkling_attnres_v2 as ar
import inkling_attnres_patch as port
import inkling_direct3 as direct
from check_parity import enable_interpreter_rne


def windows(path, ctx, count):
    items = []
    with gzip.open(path, 'rt', encoding='utf-8') as src:
        for line in src:
            text = json.loads(line)['text']
            for lo, hi in tool_args_spans(text, tool_call_spans(text, assistant_spans(text))):
                arg = text[lo:hi].encode('utf-8')
                if 0 < len(arg) < ctx and lo:
                    prefix = text[max(0, lo-ctx):lo].encode('utf-8')[-(ctx-len(arg)):]
                    items.append((torch.tensor(list(prefix+arg)), len(prefix)))
                    break
            if len(items) == count:
                return items
    raise ValueError('insufficient eligible train sessions')


def loss(net, item):
    ids, start = item
    h = net.hidden(ids[:-1], torch.tensor([0, len(ids)-1], dtype=torch.int32))
    return F.cross_entropy(net.lm_head(h[start-1:].float()), ids[start:], reduction='sum')


def run(arm, seed, items, nfit, observe=None):
    c = dict(M.CONFIG, loop_num_passes=1, hidden=32, inter=48, heads=2, kv_heads=1,
             head_dim=16, d_rel=4, rel_extent=16, sliding_window_size=16, vocab=256)
    torch.manual_seed(seed)
    net = M.Inkling2Mini(c); net.init_weights(seed)
    opt = torch.optim.SGD(net.parameters(), lr=.04)
    probe = items[nfit:]
    size = sum(len(ids)-start for ids,start in probe)
    def score():
        net.eval()
        # Same stock eager evaluation for all arms: only update paths vary.
        with torch.no_grad(), patch.object(M, '_BLOCK_AR', M._block_attn_res_impl):
            value = sum(loss(net, item).item() for item in probe) / (math.log(2)*size)
        net.train()
        return value
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        stack.enter_context(patch.object(M, '_BLOCK_AR', M._fused_block_attn_res))
        if arm != 'stock':
            stack.enter_context(patch.object(port, '_eligible', lambda net,ids,n: net.training and torch.is_grad_enabled() and n == 1))
            stack.enter_context(patch.object(ar, '_use_triton', lambda *a: True))
            stack.callback(port.install(M, compile_mlps=False))
        if arm == 'direct':
            stack.callback(direct.install(ar))
        bpb, losses = [score()], []
        if observe: observe('params',0,net)
        for step,item in enumerate(items[:nfit],1):
            l = loss(net,item) / (len(item[0])-item[1]); l.backward()
            if observe: observe('grads',step,net)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); opt.zero_grad(set_to_none=True)
            if observe: observe('params',step,net)
            losses.append(l.item()); bpb.append(score())
        print(json.dumps(dict(arm=arm, nfit=nfit, probe_sessions=len(probe), probe_arg_bytes=size,
                              fit_nll=losses, train_probe_bpb=bpb)), flush=True)
        return losses+bpb


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=5657)
    args = parser.parse_args(); torch.set_num_threads(1)
    items = windows('/data/train/sessions.jsonl.gz', 40, 9)
    ref = run('stock',args.seed,items,3)
    for arm in ('tiled','direct'):
        row = run(arm,args.seed,items,3)
        delta = max(abs(a-b) for a,b in zip(row,ref)); print(arm,'max nll or bpb delta',delta,flush=True)
        if not all(map(math.isfinite,ref+row)) or delta > .005:
            raise RuntimeError('paired training trajectories diverged')
