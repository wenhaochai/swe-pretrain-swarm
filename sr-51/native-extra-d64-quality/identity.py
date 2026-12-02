"""Metadata and first-user-task exclusion. Never feed held text to native profiling."""
import hashlib
import re
import unicodedata


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(s):
    if not isinstance(s, str) or not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)?', s.strip(), re.ASCII):
        raise ValueError('missing/malformed repository identity')
    s = re.sub(r'__\d+(?:\.\d+)*$', '', s.strip().lower().removesuffix('.git'))
    return re.sub(r'/|__', '_', s).strip('_')


def repo(r):
    keys = {canonical(r[k]) for k in ('repo', 'repo_key') if r.get(k) is not None}
    if r.get('split', 'train') != 'train' or len(keys) != 1 or '' in keys:
        raise ValueError('missing or ambiguous TRAIN repository')
    return keys.pop()


def words(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


def signature(row):
    user = '<|start_header_id|>user<|end_header_id|>'
    _, sep, rest = row['text'].partition(user)
    prompt, end, _ = rest.partition('<|eot_id|>')
    if not sep or not end or not prompt.strip():
        raise ValueError('no complete first user turn')
    keys = set()
    for k in ('instance_id','task_id','problem_id','issue_id','id'):
        if row.get(k) is not None:
            v = row[k]
            if not isinstance(v, (str,int)) or not words(str(v)):
                raise ValueError('invalid task metadata')
            keys.add(('id', words(str(v)).replace('_',' ').replace(' ','')))
    for op, cl in (('--- BEGIN ISSUE ---','--- END ISSUE ---'), ('<issue_description>','</issue_description>'), ('<pr_description>','</pr_description>')):
        if op not in prompt:
            continue
        before, _, rest = prompt.partition(op); body, end, after = rest.partition(cl)
        if not end or op in rest or cl in before or cl in after or not words(body):
            raise ValueError('ambiguous first-user issue boundary')
        normalized = words(body)
        keys.add(('issue', sha(normalized.encode())))
        # Catch a partial, reformatted or rewrapped copy of a held issue too.
        # Use all contiguous 32-word spans (conservative: boilerplate can veto).
        tokens = normalized.split()
        keys.update(('span32',sha(' '.join(tokens[j:j+32]).encode())) for j in range(len(tokens)-31))
    if not any(k == 'issue' for k,_ in keys):
        raise ValueError('unrecognized first-user issue template')
    keys.add(('prompt', sha(words(prompt).encode())))
    keys.add(('text', sha(row['text'].encode())))
    return keys


class Audit:
    def __init__(self, manifest):
        self.expected = dict(zip(manifest['eval_ids'],map(canonical,manifest['repo_keys']),strict=True))
        self.blocked = set(self.expected.values())
        assert len(self.blocked) == len(self.expected) == 48
        self.legacy = set(manifest['legacy_ids'])
        self.held, self.fit, self.profile = {}, {}, []

    def inspect(self,i,row,in_fit):
        if i not in self.expected and not in_fit and i not in self.legacy:
            return
        r = repo(row)
        if i in self.legacy:
            self.blocked.add(r)  # extra only; legacy repos are not the scored panel
        if i not in self.expected and not in_fit:
            return
        keys = signature(row)
        if not row.get('instance_id') or not row.get('id'):
            raise ValueError('incomplete primary identity')
        if i in self.expected:
            assert r == self.expected[i] and not in_fit
            self.held[i] = (r,keys)
        else:
            self.fit[i] = (r,keys)
            text = row['text']
            if len(self.profile)<48 and len(text.encode()) <= 512<<10 and row.get('resolved') == 1:
                self.profile.append((i,(r,text,None,True)))

    def freeze(self):
        assert self.held.keys() == self.expected.keys() and len(self.fit) == 1024
        self.deny = set().union(*(s for _,s in self.held.values()))
        for r,s in self.fit.values():
            if r in self.expected.values() or s & self.deny:
                raise ValueError('fixed primary fit overlaps held repo/task: cannot repair U0')
        assert self.profile

    def accepts(self,row):
        try:
            if not isinstance(row,dict) or repo(row) in self.blocked or row.get('resolved') != 1:
                return None
            text = row['text']
            if not isinstance(text,str) or not 0 < len(text) <= 512<<10 or len(text.encode()) > 512<<10:
                return None
            if not row.get('id') or self.deny & signature(row):
                return None
            return repo(row), text, text.encode(), True
        except (ValueError, KeyError):
            return None
