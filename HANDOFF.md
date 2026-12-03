Hypothesis #85e7f62: reducing gzip read-ahead lowers stock read/filter time without changing documents.
Last official job 2: superseded v1 control queued; next official run is the prepared stock v2 baseline.
Profile raw-line, JSON and fast-filter time; compare 256KiB read-ahead vs stock on two rank panels.
Exact parity; candidate/stock median read-filter time 1.029x / 1.027x; smaller buffer failed the 0.90 gate.
Next: keep stock buffer; investigate shared sequential reading across ranks rather than buffer tuning.
