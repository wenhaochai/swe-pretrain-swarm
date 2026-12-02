"""Input/head alignment and current-token logit preference on fixed synthetic positions."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


def probe(model, x, boundaries):
    with torch.inference_mode():
        inp, head = model.embed.weight.float(), model.lm_head.weight.float()
        cosine = F.cosine_similarity(inp, head, dim=1)
        h = model.hidden(x.flatten(), *boundaries)
        logits = F.linear(h.float(), head)
        current = logits.gather(1, x.reshape(-1, 1)).flatten()
        others = (logits.sum(1) - current) / (logits.size(1) - 1)
        return dict(mean_row_cosine=cosine.mean().item(),
                    mean_self_advantage=(current - others).mean().item(), positions=x.numel())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('checkpoints', type=Path, nargs='+')
    a = p.parse_args()
    sys.path.insert(0, str(a.code.resolve()))
    from model import Inkling2Mini, doc_boundaries
    cfg = json.loads((a.checkpoints[0]/'config.json').read_text())['model']
    model = Inkling2Mini(cfg).eval()
    # Exclude special-token IDs. This probe measures a mechanism, not loss on text.
    x = torch.randint(0, cfg['vocab']-32, (12,64), generator=torch.Generator().manual_seed(4511))
    bounds = doc_boundaries(x, cfg['eos_id'])
    model.init_weights(a.seed)
    results = {'independent_init':probe(model,x,bounds)}
    with torch.no_grad():
        model.lm_head.weight.copy_(model.embed.weight * cfg['hidden']**0.5)
    results['aligned_init'] = probe(model,x,bounds)
    for ck in a.checkpoints:
        assert json.loads((ck/'config.json').read_text())['model'] == cfg
        model.load_state_dict(torch.load(ck/'model.pt', weights_only=True,map_location='cpu'),strict=True)
        results[str(ck)] = probe(model,x,bounds)
    print(json.dumps(results,indent=2))
