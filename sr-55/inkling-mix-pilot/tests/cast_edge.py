"""For one immutable BF16 head value within one training forward/backward."""
import torch

class CastEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,weight,value):return value
    @staticmethod
    def backward(ctx,grad):return grad.float(),None
