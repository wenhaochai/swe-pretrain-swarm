"""Apply an exact, single-file unified diff; no repository or patch binary required."""
import re, sys
from pathlib import Path
base, diff, out = map(Path, sys.argv[1:])
lines = base.read_bytes().splitlines(keepends=True)
hunks = iter(diff.read_bytes().splitlines(keepends=True))
assert next(hunks).startswith(b'--- ') and next(hunks).startswith(b'+++ ')
pos, result = 0, []
for line in hunks:
    if line.startswith(b'@@ '):
        dest = int(re.match(rb'@@ -(\d+)', line)[1])-1
        assert pos <= dest <= len(lines)
        result.extend(lines[pos:dest]); pos = dest
    else:
        op, text = line[:1], line[1:]
        assert op in (b' ', b'-', b'+')
        if op != b'+':
            assert lines[pos] == text
            pos += 1
        if op != b'-': result.append(text)
with out.open('xb') as f: f.writelines(result + lines[pos:])
