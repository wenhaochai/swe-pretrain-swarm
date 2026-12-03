"""Emit the two-line optimizer variant for a matched native timing experiment."""
import argparse
from hashlib import sha256
from pathlib import Path


PARENTS = {'faac6eb90c7efc1c603c6206da65bb8d28bf0bb8c00aefc741aaa0f47a217468',
           'a079f526c810bb45a7ce4ad5cc57a1289ce56c8a70cf61df254468b5f11f61af'}


def render(src):
    if sha256(src).hexdigest() not in PARENTS:
        raise ValueError('expected exact /364 or /399 optimizer')
    for old,new in [(b'                self.g_tot_buf[key].zero_()\n',b'                self.g_tot_buf[key][len(idx):].zero_()\n'),
                    (b'                elif not self.has_padding[key]:\n',b'                else:\n')]:
        if src.count(old)!=1: raise ValueError('ambiguous pack loop')
        src=src.replace(old,new)
    compile(src,'optim_zero1.py','exec')
    return src


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result=render(a.source.read_bytes())
    with a.output.open('xb') as f:f.write(result)
    print(sha256(result).hexdigest())
