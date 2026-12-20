import torch
from torch import Tensor, ByteTensor, Size, device, dtype
from typing import BinaryIO

"""
Все тензоры-параметры конструктора должны иметь размерность (B, ...),
где B --- размерность батча (сколько элементов мы кодируем).

Должен быть как минимум один параметр-тензор размера (B, ...)
"""

def range_layout_shape(*args, **kwargs):
    tensors = list(args) + list(kwargs.values())
    Bs = torch.tensor([t.shape[0] for t in tensors if isinstance(t, Tensor)])
    B = Bs[0].item()
    assert (Bs == B).all()
    return B

def _r(t, a, b):
    if isinstance(t, Tensor):
        return t[a:b]
    return t

def range_sublayout(a, b, *args, **kwargs):
    return tuple([
        _r(t, a, b) for t in args
    ]), {k: _r(v, a, b) for k, v in kwargs.items()}


class AnsRangeLayout:
    """
    Abstract class for interval layout for range ANS compression algorithm.

    An instance of AnsIntervalLayout represents partitioning of interval [0; L) = {0; 1; ...; L-1} into non-overlapping segments.
    Each segment has it's own unique symbol (coded as integer number).

    for example, say L=6 and
        0 -> [0; 2) = {0; 1}
        1 -> [2; 3) = {2}
        4 -> [3; 6) = {3; 4; 5}

    AnsIntervalLayout provides following operations:
    - given the symbol of an interval spot that interval
    - given a number from {0; 1; ...; L-1} spot the interval containing it and the symbol of that interval
    """

    def get_interval(self, c: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def get_symbol_and_interval(self, r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

    @property
    def symbol_itype(self):
        raise NotImplementedError

    @property
    def range_itype(self):
        raise NotImplementedError

    @property
    def shape(self):
        raise NotImplementedError


class MultiUniformRangeLayout(AnsRangeLayout):
    # TODO
    pass