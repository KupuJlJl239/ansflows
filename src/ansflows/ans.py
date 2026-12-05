import torch
from torch import Tensor, ByteTensor, Size, device, dtype
from typing import BinaryIO

from revpy import reversible, ReversibleFunction



class Ans:
    """
    ans.encode(parameters)[symbol]
    symbol = ans.decode(parameters)[None]

    ans.decode = ans.encode.rev
    """
    def encode(*args, **kwargs):
        # TODO
        raise NotImplementedError

    def decode(*args, **kwargs):
        # TODO
        raise NotImplementedError

    @property
    def size(self):
        """
        Approximate size of current ans state (in bytes).
        """
        return torch.log2(self.x) / 8

    @property
    def memory(self):
        """
        Real size of current ans state (in bytes).
        """
        return self.x.element_size() * self.x.numel()


