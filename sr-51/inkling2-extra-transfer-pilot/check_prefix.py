"""Research only: bounded real TRAIN native-subset admission; no optimizer, dev or checkpoint."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import E, T, BOS, EOS, SH, EH, EOT


def check(panel, limit=48, examples=2):
    blocked = json.loads(panel.read_text())['repo_keys']
    keys = {E._key(r) for r in blocked}
    assert '' not in keys and len(keys) == len(blocked)
    markers = [BOS, EOS, SH, EH, EOT, '<think>', '</think>', '<tool_call>', '</tool_call>',
               '<tool_response>', '</tool_response>']
    specials = {s: 256+i for i, s in enumerate(markers)}
    tok = T.M.CopyTikTok(T.M.ISO_HOMO_COPY_BPE_PAT, {bytes([i]):i for i in range(256)}, specials,
                         256+len(specials), specials[BOS], specials[EOS])
    tagger = T.ToolArgsTokenTagger(tok)
    train = Path('/data/train'); report = []
    for source in E._sources(train, tagger, blocked):
        stat = dict(subset=source[0].parent.name, sessions=0, tokens_with_eos=0, argument_role_tokens=0)
        for s in islice(E._emit(train, tok, tagger, *source, line_limit=limit), examples):
            assert s.repo not in keys and len(s.ids) == len(s.cats)
            raw = b''.join(tok.pb[i] for i in s.ids[:-1])
            assert s.sha256 == hashlib.sha256(raw).hexdigest()
            stat['sessions'] += 1; stat['tokens_with_eos'] += len(s.ids)
            stat['argument_role_tokens'] += int(((s.cats == 6) | (s.cats == 7)).sum())
        report.append(stat)
    return dict(panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(), held_repos=len(keys),
                max_source_lines_per_emission=limit, max_emitted_per_native_subset=examples, native=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('panel', type=Path)
    args = parser.parse_args(); print(json.dumps(check(args.panel), indent=2))
