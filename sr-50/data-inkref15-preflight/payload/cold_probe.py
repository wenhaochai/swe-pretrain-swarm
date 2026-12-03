"""Read-only checkpoint check, in a new interpreter per torchrun rank."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

import torch
import torch.distributed as dist


def probe(out, device):
    path = Path(__file__).resolve().with_name('model.py')
    spec = importlib.util.spec_from_file_location('nanotb_submission_model', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert not torch.is_inference_mode_enabled()
    api = mod.load(str(out), device).eval()  # no patches; strict model.pt/config.json/custom_tok.json
    c = api.model.c
    assert (api.context, c['vocab'], c['layers'], c['hidden'], c['inter'], c['heads'], c['kv_heads'],
            c['head_dim'], c['loop_num_passes'], c['sliding_window_size']) == (32768,32768,18,1024,3072,16,4,64,1,1024)
    assert mod._HAS_TRITON and c['use_split_band'] and mod._INKLING_SB._HAS_TRITON
    cache = mod._INKLING_SB._FAR_BACKEND_CACHE
    assert not cache and os.environ.get('TRITON_INTERPRET') != '1'
    summary = json.loads((out/'config.json').read_text())['train_summary']['members'][0]
    assert summary['steps'] == 1 and summary['total_tokens'] == 8*256
    text = 'smoke: café.'
    ids = api.tokenize(text)
    assert api.detokenize(ids) == text and len(api.token_offsets(text)) == len(ids)
    with torch.inference_mode():
        # One uninterrupted document: 128 active far queries past the real W=1024.
        x = torch.arange(1152, device=device)[None] % 251
        assert api.eos_id > 250
        for n in (64, x.size(1)):
            print(f'[preflight:forward] rank={dist.get_rank()} T={n} cold_far={not cache}', flush=True)
            y = api.logits(x[:,:n])
            assert y.device == device and y.shape == (1,n,c['vocab']) and torch.isfinite(y).all().item()
            del y
    # Only the active far kernel populates this cache; do not accept a near-only pass.
    key = (device.index,16,4,64,64)
    kind = cache[key][0]
    if kind not in ('fa3', 'aten'):
        raise RuntimeError(f'far-band did not select a fused backend: {kind}')
    return kind


def main():
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    # Fresh FileStore in the unique, shared judge output directory; do not reuse
    # the trainer's TCP store keys across exec. No checkpoint file is modified.
    store_url = (Path(sys.argv[1]).resolve() / 'cold-probe-rendezvous').as_uri()
    dist.init_process_group('nccl', init_method=store_url, rank=int(os.environ['RANK']),
                            world_size=int(os.environ['WORLD_SIZE']), device_id=device)
    rank = dist.get_rank()
    try:
        ok = torch.zeros(1, dtype=torch.int, device=device)
        try:
            assert dist.get_world_size() == 8
            backend = probe(Path(sys.argv[1]), device)
            torch.cuda.synchronize()
            ok.fill_(1)
            print(f'[preflight:pass] rank={rank} far_backend={backend}', flush=True)
        except Exception:
            traceback.print_exc()
        dist.all_reduce(ok)
        passed = ok.item()
        dist.barrier()
    finally:
        dist.destroy_process_group()
    if rank == 0:
        print(f'[preflight:exit] {passed}/8 cold probes passed', flush=True)
    if passed != 8:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
