Train-only estimator sensitivity on original crop-held-bigram panel: exact reproduction of all prior aggregates; 88 fit docs, 41 held docs, 185144 argument targets / 712437 piece bytes.
Use two preceding in-window tokens, no context across crop boundaries, fixed 16 pseudocounts backing off to the corresponding unchanged bigram fit. Same selection and evaluation masks.
Native 2.637093 vs choice 2.639891 bits/piece-byte: choice minus native +0.002799; synth -0.011058, copy +0.005118. Bigram pooled delta -0.000550 reverses sign.
70959/185144 native and 71185/185144 choice held targets had no fitted two-token context. Both two-token fits scored worse pooled than their one-token counterparts; no model or quality superiority claimed.
No tuning or GPU treatment: hold crop choice. The unchanged own v2 900 s control remains next. No dev, tokenizer, fitted tables or submission archive in this study.
