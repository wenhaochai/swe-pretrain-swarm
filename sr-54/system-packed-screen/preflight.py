"""Validate a flat source archive as bytes. Never extract or import a member."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
LIMIT = 64 << 20


def blob(rev, path):
    return subprocess.check_output(['git', '-C', str(HERE), 'show', f'{rev}:{path}'])


def sources():
    record = json.loads(blob('31886b0c', 'auto/171.json'))
    parent = {k: blob('d0609844', 'sr-53/system-body-token/'+k) for k in record['files_sha256']}
    assert {k: hashlib.sha256(v).hexdigest() for k,v in parent.items()} == record['files_sha256']
    t = parent['train.py']; packed = blob('e02908f', 'sr-54/source-decode/recipe/train.py')
    start, end = b'class SourceDecoder:', b'_RE_REPO_PATH_STR ='
    t = t[:t.index(start)] + packed[packed.index(start):packed.index(end)] + t[t.index(end):]
    for old,new in ((b'import optim_zero1 as OZ\n', b'import optim_zero1 as OZ\nfrom atomic_tagger import AtomicThinkMixin\n'),
                    (b'class ToolArgsTokenTagger:', b'class BaseTagger:'),
                    (b'def pretag_corpus_parallel(', b'class ToolArgsTokenTagger(AtomicThinkMixin, BaseTagger):\n    pass\n\n\ndef pretag_corpus_parallel(')):
        assert t.count(old)==1
        t = t.replace(old,new)
    parent['train.py'] = t
    parent['atomic_tagger.py'] = blob('7614aa51', 'sr-56/span-role-tagger/atomic_tagger.py')
    parent['source_bytes.py'] = blob('e02908f', 'sr-54/source-decode/recipe/source_bytes.py')
    return parent


def check(path):
    expected=sources(); seen=set()
    assert path.stat().st_size <= LIMIT
    with tarfile.open(path,'r:gz') as archive:
        for member in archive:
            name=member.name
            assert name in expected and name not in seen and member.isfile() and member.size==len(expected[name]), name
            assert archive.extractfile(member).read()==expected[name], name
            seen.add(name)
    assert seen==set(expected)
    return dict(candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,members=len(seen))


if __name__=='__main__': print(json.dumps(check(Path(sys.argv[1]))))
