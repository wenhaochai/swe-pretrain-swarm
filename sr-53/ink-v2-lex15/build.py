"""Build fused Triton lexical.py archive from the exact sr-53 v2 15-minute control archive."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

CONTROL = "aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19"
LEX_REF = "36606c480698bd17ab498b7709bd8f3898659128e12cd882099308417be564bd"
PATCHED = Path(__file__).resolve().with_name("lexical_patched.py")


def render(src: bytes) -> bytes:
    if sha256(src).hexdigest() != LEX_REF:
        raise ValueError("not the data_ref v2 lexical.py")
    patched = PATCHED.read_bytes()
    compile(patched, "lexical.py", "exec")
    return patched


def build(data: bytes, smoke: bool = False) -> bytes:
    if sha256(data).hexdigest() != CONTROL:
        raise ValueError("not the sr-53 v2 control15 archive")
    out = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as src,
        gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as z,
        tarfile.open(fileobj=z, mode="w") as dst,
    ):
        for m in src:
            body = src.extractfile(m).read()
            if m.name == "lexical.py":
                body = render(body)
                m.size = len(body)
            elif m.name == "budget.json" and smoke:
                cfg = json.loads(body.decode("utf-8"))
                cfg["smoke"] = True
                body = (json.dumps(cfg, separators=(",", ":")) + "\n").encode("utf-8")
                m.size = len(body)
            dst.addfile(m, io.BytesIO(body))
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = build(args.control.read_bytes(), smoke=args.smoke)
    with args.output.open("xb") as f:
        f.write(result)
    print(sha256(result).hexdigest())
