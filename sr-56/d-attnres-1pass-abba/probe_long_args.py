"""Test transfer from the short-argument training pilot to long argument interiors.
One qualifying long call per session, one session per evaluation repo. Each
128-byte window has 64 context bytes followed by exactly 64 scored bytes.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
from check_train_args import assistant_spans, tool_call_spans, tool_args_spans
from probe_loss_weight import fit_model, measure, split_samples


def panels(count):
    repos, starts, interiors = set(), [], []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            repo = row.get('repo_key') or row.get('repo')
            if not repo or repo in repos or hashlib.sha256(repo.encode()).digest()[0] % 4 != 0:
                continue
            text = row['text']
            for lo, hi in tool_args_spans(text, tool_call_spans(text, assistant_spans(text))):
                arg = text[lo:hi].encode('utf-8')
                if len(arg) < 256:
                    continue
                prefix = text[max(0,lo-64):lo].encode('utf-8')[-64:]
                if len(prefix) != 64:
                    continue
                # Sample the interior by repository hash rather than byte content.
                offset = 128 + int.from_bytes(hashlib.sha256(repo.encode()).digest()[1:9], 'big') % (len(arg)-191)
                starts.append((torch.tensor(list(prefix + arg[:64])), 64))
                interiors.append((torch.tensor(list(arg[offset-64:offset+64])), 64))
                repos.add(repo)
                break
            if len(repos) == count:
                return starts, interiors
    raise RuntimeError('insufficient long arguments from disjoint evaluation repos')


def main():
    torch.set_num_threads(1)
    data, _, _ = split_samples()
    probes = panels(24)
    assert all(len(p) == 24 and all(len(x) == 128 and s == 64 for x,s in p) for p in probes)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
        ordered = [data[i] for i in order]
        result = {}
        for name, weight in [('uniform',1.), ('args',2.)]:
            model = fit_model(ordered, seed, weight)
            result[name] = [measure(model, p) for p in probes]
        delta = [b-a for a,b in zip(result['uniform'],result['args'])]
        assert all(math.isfinite(x) for x in delta)
        print(json.dumps(dict(seed=seed, repos=24, bytes_per_panel=24*64, **result, delta=delta)), flush=True)


if __name__ == '__main__':
    main()
