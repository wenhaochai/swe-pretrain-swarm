"""Score every argument target, paired by window, on the same TRAIN repo panel."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    for key in ('parent', 'recipe', 'checkpoints', 'panel', 'output'):
        p.add_argument(key, type=Path)
    p.add_argument('--context', type=int, default=0, help='rebuild only the deterministic positional buffers for a longer window')
    a = p.parse_args()
    sys.path[:0] = [str(a.recipe), '/task']
    from data import SourceDecoder
    from nanotb import bpb, score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1)
    offsets = np.load('/data/train/offsets.npy')
    src = np.memmap('/data/train/tokens.bin', dtype='uint32', mode='r')
    dec = SourceDecoder('/data/tokenizer/tokenizer.json')
    rows = []
    for seed in (0, 1):
        nets = []
        for arm, code in enumerate((a.parent, a.recipe)):
            ck = a.checkpoints / f'{seed}-{arm}'
            spec = importlib.util.spec_from_file_location(f'arm{arm}', code/'model.py')
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            model = mod.load(ck, 'cpu')
            if a.context:
                assert a.context >= model.context
                cfg = json.loads((ck/'config.json').read_text())
                net = mod.Net(dict(cfg, context=a.context)).eval()
                net.load_state_dict(model.net.state_dict(), strict=True)
                for name in ('cos', 'sin'):
                    assert torch.equal(getattr(net, name)[:model.context], getattr(model.net, name))
                model.net, model.context = net, a.context
            nets.append(model)
        assert (a.checkpoints/f'{seed}-0/tokenizer.json').read_bytes() == (a.checkpoints/f'{seed}-1/tokenizer.json').read_bytes()
        m = nets[0]; per = []
        for i in np.load(a.panel/'eval_ids.npy'):
            lo, hi = offsets[i]; hi -= int(src[hi-1] == dec.eos_id)
            text = b''.join(map(dec.pb.__getitem__, src[lo:hi].tolist())).decode()
            ids = m.tokenize(text); assert m.detokenize(ids) == text
            spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
            mask = np.asarray(score.model_output_mask(text, decode_offsets(m, ids, text), spans), dtype=bool)
            sums = np.zeros(2); count = 0
            for lo, hi, start, pre in bpb.plan(len(ids), m.context-1, m.bos_id, ids[0]):
                begin = max(start, lo+1-int(pre)); at = np.flatnonzero(mask[begin:hi]) + begin
                if len(at) == 0: continue
                x = torch.tensor(([m.bos_id] if pre else []) + ids[lo:hi])[None]
                j = torch.tensor(at-lo+int(pre)-1); count += len(j)
                for k, model in enumerate(nets):
                    sums[k] += bpb._bits_of(model.logits(x)[0,j], x[0,j+1]).sum()
            assert count == mask.sum()
            per.append([score.span_bytes(text, spans), count, *sums])
        v = np.array(per); total = v.sum(0); b = total[2:]/total[0]
        draws = np.random.default_rng(52).integers(len(v), size=(2000,len(v))); bt = v[draws].sum(1)
        rows.append(dict(seed=seed, bytes=int(total[0]), targets=int(total[1]), bpb=b.tolist(), delta=b[1]-b[0], wins=int((v[:,3]<v[:,2]).sum()), repos=len(v), interval=np.quantile((bt[:,3]-bt[:,2])/bt[:,0],[.025,.975]).tolist()))
        print(rows[-1], flush=True)
    a.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__': main()
