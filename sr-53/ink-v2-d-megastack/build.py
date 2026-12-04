"""Build deterministic sr-53/ink-v2-d-megastack archives from sr-53 v2 control15 archive."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

CONTROL = "aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19"
REF_SHA256 = {
    "inkling_attn_fused.py": "ebc245ee297854c1b12fe4bc3d87875e1d9da4352316431b5d56fa0e819d5d0b",
    "inkling_attnres_v2.py": "ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533",
    "inkling_sconv.py": "fb08ad3ee8f2ea3f36f2284d179661a20da41b607d4cf3935b090be488acc59d",
    "inkling_static_sconv.py": "c59db9608f93e22ad2db64d2865c311a37612e52c5e376af72ddea5a18a86969",
    "lexical.py": "36606c480698bd17ab498b7709bd8f3898659128e12cd882099308417be564bd",
    "model.py": "45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd",
    "train.py": "5a434137e903fe00ef27f85722fbe62124faedc51634e98b1f1aca91cfdfb35a",
}
EXTRA_FILES = (
    "sr72_attn_gl.py",
    "sr72_attn_gl2.py",
)
HERE = Path(__file__).resolve().parent


def render(name: str, src: bytes | None) -> bytes:
    if src is not None and sha256(src).hexdigest() != REF_SHA256[name]:
        raise ValueError(f"unexpected reference hash for {name}")
    patched = (HERE / name).read_bytes()
    compile(patched, name, "exec")
    return patched


def build(data: bytes, smoke: bool = False, budget: int = 900) -> bytes:
    if sha256(data).hexdigest() != CONTROL:
        raise ValueError("not the sr-53 v2 control15 archive")
    entries: dict[str, tuple[tarfile.TarInfo, bytes]] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as src:
        for m in src:
            body = src.extractfile(m).read()
            if m.name in REF_SHA256:
                body = render(m.name, body)
                m.size = len(body)
            elif m.name == "budget.json":
                cfg = json.loads(body.decode("utf-8"))
                cfg["seconds"] = int(budget)
                if smoke:
                    cfg["smoke"] = True
                body = (json.dumps(cfg, separators=(",", ":")) + "\n").encode("utf-8")
                m.size = len(body)
            entries[m.name] = (m, body)

    for extra in EXTRA_FILES:
        body = render(extra, None)
        ti = tarfile.TarInfo(name=extra)
        ti.mode = 0o644
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        ti.size = len(body)
        entries[extra] = (ti, body)

    out = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as z,
        tarfile.open(fileobj=z, mode="w") as dst,
    ):
        for name in sorted(entries):
            ti, body = entries[name]
            dst.addfile(ti, io.BytesIO(body))
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--budget", type=int, default=900, choices=(900, 3600, 21600))
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = build(args.control.read_bytes(), smoke=args.smoke, budget=args.budget)
    with args.output.open("wb") as f:
        f.write(result)
    print(sha256(result).hexdigest())
