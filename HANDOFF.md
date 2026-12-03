Train-only replay of sr-50/data-v2-extra-crop-choice on the same 96 docs, including 45 long docs; every original rank/source aggregate reproduced. No independent sample.
At each eligible cat7 target ask if the canonical bigram ending there occurred strictly earlier wholly within the actual 32K crop. Include visible warmup context but not warmup targets.
Native: 205877 visible and 6647 outside-only. Chosen: 216473 visible and 7851 outside-only. Thus 10596 of 11800 net additional copy targets have an earlier canonical pair inside the window.
Canonical-pair recurrence does not establish verbatim copying, model access via a particular head, ease of prediction, or improved held-repo quality. No label changes or quality score.
Keep crop choice off the GPU queue; the own unchanged v2 15-minute control is next. No archive, dev reads or training.
