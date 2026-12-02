# Source-only preflight for the joint system-body recipe

Claim `013f147`. `python3 -IB preflight.py /absolute/path/to/candidate.tar.gz` compares every flat member against a reconstruction from the seven official `auto/171.json` source hashes, packed decoder class and helper (`e02908f`), and sr-56 mixin (`7614aa51`). All six non-trainer parent modules including the scorer must be unmodified. Archive members are not executed or extracted. `python3 -IB test_preflight.py` checks rejection of a same-length byte edit, missing member, duplicate and unexpected path. Do not run with assertions disabled.

Staged payload: 106053 bytes, nine Python files, SHA256 `e47c2a979753ec3f3c8802dd01700fe6f3c055101c7573fc4e7dfd0ee704ab77`. This is an archive identity check, not a judged run. No official call, score, or automatic dispatch.
