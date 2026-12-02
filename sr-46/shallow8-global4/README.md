# Two global layers in the eight-layer full-stream trunk

Builds-on: sr-46/shallow8-fullstream@1963c2a05 (job 1: 0.1837557 in 816.15s). Issue #7e1a5f9. The only recipe change is the full-attention cadence: layers 4 and 8 are global, instead of layer 6. The final readout now gets direct long-range context. More global attention costs time; compare both the final official score and the held-TRAIN curves at matched updates. No pointer, scoring adaptation, or auxiliary data.

Reduced CPU preflight: eight layers, width 64, both 256/512 context stages, 64 updates, training loss 7.3702 → 3.9160. This is a functionality test rather than a performance estimate.
