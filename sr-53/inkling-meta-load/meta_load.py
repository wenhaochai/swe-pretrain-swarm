"""Load a complete native Inkling scoring checkpoint before attaching an optimizer."""
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer


def load(M, out_dir, device, num_passes=None, *, mmap=False):
    root = Path(out_dir)
    cfg = json.loads((root / 'config.json').read_text())['model']
    with torch.device('meta'):
        model = M.Inkling2Mini(cfg)
    sd = torch.load(root / 'model.pt', map_location=device, weights_only=True, mmap=mmap)
    # assign=True retains checkpoint dtypes rather than casting into destination tensors.
    for key, expected in model.state_dict().items():
        if sd[key].dtype != expected.dtype:
            raise ValueError(f'native dtype required: {key}')
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    tok = Tokenizer.from_file(str(root / 'tokenizer.json'))
    return M._M(model, tok, torch.device(device), cfg['seq_len'], num_passes=num_passes)
