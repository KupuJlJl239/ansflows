from __future__ import annotations

import torch 
from torch import Tensor

from dataclasses import dataclass
import torch.distributions as D

from revpy import reversible, ReversibleFunction


# (not used)
def itype_range(dtype: torch.dtype) -> tuple[int, int]:
    """
    Returns range of possible values of torch integer dtype.

    For example,
        itype_range(torch.uint8) -> (0, 256)
        itype_range(torch.int8) -> (-128, 128)

    If something else than torch integer dtype is given, raises error.
    """
    info = torch.iinfo(dtype)
    return info.min, info.max + 1


# @dataclass
class qtype:
    """
    Type of quantized tensor.

    Also represents reversible transformation:
        raw data (tensor with int dtype) <--> QTensor 

    So,
        qtensor = qtype(...)[data]
        data = qtype(...).rev[qtensor]
    """
    # distr: D.Distribution
    # ftype: torch.dtype
    # itype: torch.dtype
    # range: tuple[int, int]  # [min; max)
    # reversed: bool = False


    def __init__(
        self,
        distr: D.Distribution = D.Uniform(0, 1), 
        ftype: torch.dtype = torch.float32,
        itype: torch.dtype | None = None,
        range: tuple[int, int] | None = None,
        reversed: bool = False
    ):
        torch.finfo(ftype)  # check that ftype is correct float dtype
        
        self.distr = distr
        self.ftype = ftype

        self.itype = None 
        self.range = None

        self.reversed = reversed

        if itype is not None:
            self._with_itype(itype, range)
        else:
            self.range = range

    def _with_itype(self, itype, range=None) -> None:
        """
        Specify `itype` and hence `range`.
        If already specified, check that it is correct.
        """
        if self.itype is not None and self.itype != itype:
            assert False, (self.itype, itype)

        ii = torch.iinfo(itype)
        min, max = ii.min, ii.max + 1
        if range is None:
            range = min, max
        else:
            assert min <= range[0] and range[1] <= max

        self.itype = itype
        self.range = range

    def _types(self):
        return self.ftype, self.itype, self.range

    def copy(self) -> qtype:
        return qtype(self.distr, self.ftype, self.itype, self.range, self.reversed)

    def __eq__(self, other: qtype) -> bool:
        return self._types() == other._types()

    def with_itype(self, itype, range=None) -> qtype:
        new = self.copy()
        new._with_itype(itype, range)
        return new

    @property
    def rev(self) -> qtype:
        new = self.copy()
        new.reversed = not new.reversed
        return new

    def __getitem__(self, data: Tensor) -> QTensor:
        if not self.reversed:
            new = self.with_itype(data.dtype)
            return QTensor(data, new)
        else:
            assert isinstance(data, QTensor)
            assert data.qtype == self.with_itype(data.qtype.itype)
            return data.data


"""
Варианты, что указано:
1) distr, ftype, itype, range
2) distr, ftype, range  # в этом случае itype выводится динамически из data.dtype
3) distr, ftype         # в этом случае itype выводится динамически из data.dtype, а range берётся максимальным доступным

"""


class QTensor:
    """
    Tensor with real values from [0; 1], quantized to integers from min to max.
    """
    def __init__(self, data: Tensor, qtype: qtype):
        """
        Constructs qtensor from raw data. 
        By default min=minvalue(data.dtype) and max=maxvalue(data.dtype).
        """
        self.data = data 
        self.qtype = qtype.with_itype(data.dtype)

        # вычисляем как qtype.distr.icdf(середина интервала)
        # requires_grad = True
        self._value = qtype.distr.icdf((data.to(qtype.ftype) - qtype.range[0] + 0.5) / (qtype.range[1] - qtype.range[0])).requires_grad_()
        
    @property
    def value(self):
        return self._value

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.qtype



