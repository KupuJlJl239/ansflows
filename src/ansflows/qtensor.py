import torch 
from torch import Tensor


class QTensor:
    """
    Tensor with real values from [0; 1], quantized to integers from min to max.
    """
    def __init__(self, data: Tensor, min: int | None = None, max: int | None = None):
        """
        Constructs qtensor from raw data. 
        By default min=minvalue(data.dtype) and max=maxvalue(data.dtype).
        """

    def float(self) -> Tensor:
        raise NotImplementedError


    def range(self) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


def qtensor(tensor: Tensor, itype, min, max) -> QTensor:
    assert ((0 <= tensor) & (tensor <= 1)).all()
    data = (tensor * (max - min) + min).floor().to(itype)
    data = torch.where(data == max, max - 1, data)  # for numerical stability
    assert ((min <= data) & (data < max)).all()
    return QTensor(data, min, max)


if __name__ == '__main__':
    x = torch.rand(10, dtype=float, requires_grad=True)  # x in [0; 1]
    qx = qtensor(x, itype=torch.int32, min=0, max=256*128)
    y = qx.float()
    assert (torch.abs(x - y) < 1e-3).all()

    # TODO: modify functions qtensor and .float() to work with autograd.
    # y.sum().backward()
    # assert (torch.abs(x.grad - 1) < 1e-3).all()


