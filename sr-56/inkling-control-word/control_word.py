"""Synchronous rank-zero checkpoint/stop decision for the default process group."""
import torch
import torch.distributed as dist


class ControlWord:
    def __init__(self, device, rank):
        self.word = torch.empty(1, dtype=torch.int32, device=device)
        self.rank = rank

    def broadcast(self, checkpoint, stop):
        if self.rank == 0:
            self.word.fill_(int(bool(checkpoint)) | (int(bool(stop)) << 1))
        dist.broadcast(self.word, src=0)
        bits = self.word.item()
        return bits & 1, (bits >> 1) & 1
