"""Verify locked-panel postwarm width comparisons before interpreting seed replication."""
import argparse
import hashlib
import json
from pathlib import Path

PANEL = '0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420'
ARMS = [(128, 48), (112, 48), (112, 52)]


def verify(result_path):
    row = json.loads(result_path.read_text())
    assert (row['repos'], row['arg_bytes'], row['panel_sha256']) == (32, 16736, PANEL)
    assert len(row['arms']) == len(ARMS) == len(row['bpb'])
    checks = []
    for path, (width, steps) in zip(map(Path, row['arms']), ARMS):
        cfg = json.loads((path / 'config.json').read_text())
        m, s = cfg['model'].copy(), cfg['train_summary']
        assert (m.pop('hidden'), m.pop('inter')) == (width, 3 * width)
        assert (s['steps'], s['total_tokens']) == (steps, 512 * steps)
        assert [(st['T'], st['B'], st['steps']) for st in s['stages']] == [(256, 2, steps)]
        assert s['swa']['winner'] == 'raw_final'
        digest = hashlib.sha256((path / 'custom_tok.json').read_bytes()).hexdigest()
        checks.append((m, digest, s['selection'], s['probe_counts']))
    assert checks[0] == checks[1] == checks[2], 'Model settings, tokenizer or data summaries differ within seed'
    ref, equal, extra = row['bpb']
    return dict(tokenizer_sha256=checks[0][1], bpb=row['bpb'], equal_step_delta=equal-ref,
                extra_step_delta=extra-ref, paired_intervals=row['paired_repo_bootstrap_95'][1:])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path, nargs='+')
    for path in p.parse_args().results:
        print(json.dumps({'source': str(path), **verify(path)}))
