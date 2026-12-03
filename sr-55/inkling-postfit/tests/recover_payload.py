"""Recover the exact staged archive from the published source after a restart."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

SOURCE = Path(__file__).resolve().parents[1]
EXPECTED = '97ec6d1e5657ef8cd8b080ae11229cb0d7a4204b3909ef19168073158d6228d2'
# Original PAX timestamps are part of the archive digest, but not tracked by git.
MEMBERS = {
    'atomic_tagger.py': '2483916', 'budget.json': '2563918',
    'cuda_kernels.py': '2493916', 'inkling_attn_fused.py': '2503917',
    'inkling_attnres.py': '2513916', 'inkling_sconv.py': '2523916',
    'model.py': '2533917', 'optim_zero1.py': '2543917',
    'source_bytes.py': '2543917', 'train.py': '3363926',
}


def recover():
    stream = io.BytesIO()
    with gzip.GzipFile(filename='postfit176.tar', mode='wb', fileobj=stream, mtime=1796259803) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as tar:
            for name, fraction in MEMBERS.items():
                data = (SOURCE / name).read_bytes()
                entry = tarfile.TarInfo(name)
                entry.uname = entry.gname = 'root'
                entry.mtime = float('1796259789.' + fraction)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
    data = stream.getvalue()
    actual = hashlib.sha256(data).hexdigest()
    if actual != EXPECTED:
        raise ValueError(f'recovery digest mismatch: {actual}')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new archive path; never overwrites')
    args = parser.parse_args()
    data = recover()
    with args.output.open('xb') as f:
        f.write(data)
    print(EXPECTED, args.output)
