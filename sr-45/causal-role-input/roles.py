"""CPU-only, prefix-causal role features for CopyTikTok token windows."""
import json

import numpy as np

ROLE_NAMES = ('neutral', 'reasoning', 'tool_response', 'call_shell', 'command',
              'path', 'old_str', 'new_str', 'file_text')
NEUTRAL, REASONING, TOOL_RESPONSE, CALL_SHELL, COMMAND, PATH, OLD_STR, NEW_STR, FILE_TEXT = range(9)
_FIELDS = {s.encode(): i for i, s in enumerate(ROLE_NAMES) if i >= COMMAND}
# Each ASCII character of a recognized key may be written as a six-byte JSON escape.
_MAX_KEY = max(map(len, _FIELDS)) * 6
_OPEN = {'<think>': REASONING, '<tool_response>': TOOL_RESPONSE, '<tool_call>': CALL_SHELL}
_CLOSE = {'</think>': -REASONING, '</tool_response>': -TOOL_RESPONSE, '</tool_call>': -CALL_SHELL}
_RESET = 9


def _field(key):
    raw = bytes(key)
    if b'\\' in raw:
        try:
            raw = json.loads(b'"' + raw + b'"').encode('ascii')
        except (ValueError, UnicodeError):
            return CALL_SHELL
    return _FIELDS.get(raw, CALL_SHELL)


class _Call:
    """Lex JSON incrementally. Never decode or buffer value strings."""
    def __init__(self):
        self.string = self.escape = self.expect_key = False
        self.key = None
        self.pending = self.value = self.role = CALL_SHELL

    def token(self, piece):
        for c in piece:
            if self.string:
                if not self.escape and c == 34:  # closing quote
                    self.string = False
                    self.pending = _field(self.key) if self.key is not None else CALL_SHELL
                    self.key = None
                    self.role = CALL_SHELL
                    continue
                if self.key is not None:
                    self.key.append(c)
                    if len(self.key) > _MAX_KEY:
                        self.key = None
                self.escape = c == 92 and not self.escape
            elif c == 34:
                self.string = True
                self.key = bytearray() if self.expect_key else None
                self.role = self.value
                self.expect_key = False
                self.value = self.pending = CALL_SHELL
            elif c not in b' \n\r\t':
                self.expect_key = c == 123 or c == 44  # '{' or ','
                self.value = self.pending if c == 58 else CALL_SHELL
                self.pending = CALL_SHELL
        return self.role


class RoleParser:
    """Hold tokenizer tables, not document state; each tag() starts neutral."""
    def __init__(self, ctok):
        self._pb = ctok.pb
        self._events = np.zeros(len(ctok.pb), dtype=np.int8)
        markers = {**_OPEN, **_CLOSE}
        for s in ('<|begin_of_text|>', '<|end_of_text|>', '<|eot_id|>', '<|eom_id|>',
                  '<|start_header_id|>', '<|end_header_id|>'):
            markers[s] = _RESET
        for s, event in markers.items():
            if s in ctok.special_tokens:
                self._events[ctok.special_tokens[s]] = event
        for name in ('bos_id', 'eos_id'):
            i = getattr(ctok, name, None)
            if i is not None:
                self._events[i] = _RESET
        self._plain = [b'"' not in s and b'\\' not in s for s in ctok.pb]

    def tag(self, ids, reset=None):
        """Return uint8 post-token states (ROLE_NAMES) for a 1D integer window.

        Boolean reset[i] starts a new document *before* ids[i]; BOS/EOS and
        header/turn boundaries clear state themselves. Absent an observed opener,
        even a window starting inside a call is neutral. Reasoning and responses
        are opaque until their matching closer. Within calls, region tags inside
        JSON strings are literal; explicit document/turn resets still win.
        Recognized JSON string members at any depth enter their value role on
        the opening quote and leave it on the unescaped closing quote.
        """
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu':
            raise ValueError('ids must be a 1D integer array')
        if ids.dtype.kind == 'i' and ids.size and ids.min() < 0:
            raise ValueError('negative token ID')
        events = self._events[ids]
        boundary = events != 0
        if reset is not None:
            reset = np.asarray(reset, dtype=bool)
            if reset.shape != ids.shape:
                raise ValueError('reset must match ids.shape')
            boundary |= reset
        out = np.zeros(ids.size, dtype=np.uint8)
        region, call, start = NEUTRAL, None, 0

        def fill(lo, hi):
            if region != CALL_SHELL:
                if region != NEUTRAL:
                    out[lo:hi] = region
                return
            plain, pb = self._plain, self._pb
            for j, tid in enumerate(ids[lo:hi].tolist(), lo):
                if call.string and call.key is None and not call.escape and plain[tid]:
                    out[j] = call.role
                else:
                    out[j] = call.token(pb[tid])

        for i in np.flatnonzero(boundary).tolist():
            fill(start, i)
            event = int(events[i])
            if (reset is not None and reset[i]) or event == _RESET:
                region, call = NEUTRAL, None
            if region == NEUTRAL and event in (REASONING, TOOL_RESPONSE, CALL_SHELL):
                region = event
                if region == CALL_SHELL:
                    call = _Call()
            elif event == -region and region and not (call and call.string):
                region, call = NEUTRAL, None
            elif call is not None:
                call.token(self._pb[ids[i]])
            out[i] = call.role if call is not None else region
            start = i + 1
        fill(start, len(ids))
        return out
