"""Compare the CPU likelihood screen's target mask with the judge path, without scoring."""
import gzip, itertools, json, sys
from collections import Counter
import numpy as np
sys.path.append('/task')
from nanotb.score import assistant_spans, tool_args_spans, tool_call_spans, model_output_mask, valid_offsets, load_model
from nanotb.appl import decode_offsets

code, checkpoint, source, start, stop = sys.argv[1:]
model = load_model(code, checkpoint, 'cpu')
counts = Counter()
with gzip.open(source, 'rt') as f:
    for s in itertools.islice(f, int(start), int(stop)):
        text = json.loads(s)['text']; ids = list(model.tokenize(text))
        raw = np.asarray(model.token_offsets(text)); accepted = valid_offsets(raw, ids, text, model)
        off = raw if accepted else decode_offsets(model, ids, text)
        a = assistant_spans(text); t = tool_call_spans(text, a); g = tool_args_spans(text, t)
        fast = model_output_mask(text, raw, g)
        ref = (model_output_mask(text, off, a) & model_output_mask(text, off, t) & model_output_mask(text, off, g)) if off is not None else np.zeros(len(ids), bool)
        counts.update(sessions=1, tokens=len(ids), accepted=int(accepted), fallback_failed=int(off is None), roundtrip_fail=int(model.detokenize(ids)!=text), fast_targets=int(fast[1:].sum()), judge_targets=int(ref[1:].sum()), disagreement=int(np.count_nonzero(fast[1:] != ref[1:])))
print(dict(counts))
