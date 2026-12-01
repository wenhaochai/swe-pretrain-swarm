"""Block-only scratch variant; leaves head AdamH and ordinary Adam unchanged."""
from optim import MuonH
from muon_scratch import newton_schulz
from matrix_norm_update import norm_preserving_scratch


class ScratchMuonH(MuonH):
    @staticmethod
    def block_update(P,U,lr):
        return norm_preserving_scratch(P,newton_schulz(U),lr)
