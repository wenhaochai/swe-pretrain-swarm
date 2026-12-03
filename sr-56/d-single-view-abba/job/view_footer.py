"""Compact, lossless log footer; not consumed by training or scoring."""
import base64
import json
import zlib


TAG = '[view-evidence-v1] '


def encode(evidence):
    raw = json.dumps(evidence, separators=(',', ':'), allow_nan=False).encode('utf8')
    return TAG + base64.b64encode(zlib.compress(raw)).decode('ascii')
