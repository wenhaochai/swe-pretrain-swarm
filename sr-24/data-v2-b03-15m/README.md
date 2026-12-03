# sr-24/data-v2-b03-15m — Underscore- & Space-Isolated Identifier Pretokenization (`CopyTikTok`) on `data_ref` v2

1-factor Group-B Tokenizer (`b03`) experiment on `/opt/start/data_ref` v2 (900s screen):
- Replaces `r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+'` with `r'[ _]?\p{L}+'` inside `ISO_HOMO_COPY_BPE_PAT` (`model.py:62`, `CopyTikTok` pretokenizer only; trunk/optimizer/schedule 100% untouched).
- Isolates punctuation delimiters (`/`, `.`, `-`, `(`, `[`, `{`, `:`, `=`, `,`) from identifier stems while preserving ` word` and `_word` (`snake_case` segment prefixes), enabling unseen-repo identifiers, file paths, DualSurface 4-channel `lemma/prefix3/suffix3` rows, and 2-gram `canon_lut` copy detection to share subword stems (`-0.04744` BPB, `2/2` seeds on unseen `/data/train` repos).
