"""Final rank-zero curve export for owner Inkling's detached scalar records."""
import json
from pathlib import Path
import torch


def write_curve(out_dir, records):
    path = Path(out_dir) / 'train_curve.jsonl'
    if not records:
        path.unlink(missing_ok=True)
        return
    with path.open('w') as f:
        for i in range(0, len(records), 512):
            batch = records[i:i+512]
            # Owner stores homogeneous detached floating scalar tensors on this rank.
            values = torch.stack([loss for _, _, loss in batch]).tolist()
            for (step, seconds, _), value in zip(batch, values):
                row = {'step': int(step), 'train_seconds': round(float(seconds), 3),
                       'train_loss': float(value)}
                f.write(json.dumps(row) + '\n')
