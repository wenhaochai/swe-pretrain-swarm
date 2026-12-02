"""Optional extra-stream category tagger; leaves document selection and fitting unchanged."""
from atomic_tagger import AtomicThinkMixin
from train import ToolArgsTokenTagger


class ExtraSpanTagger(AtomicThinkMixin, ToolArgsTokenTagger):
    pass
