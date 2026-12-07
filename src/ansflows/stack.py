import torch
from torch import Tensor, ByteTensor, Size, device, dtype
from typing import BinaryIO
from revpy import ReversibleFunction, reversibility_assert
from .qtensor import qtype, QTensor

class Stack:
    """
    Abstract class for infinite byte stack.
    """
    def _pop(self, n: int) -> ByteTensor:
        """
        Pop top n bytes from the stack and form a ByteTensor with shape (n,).
        The top byte from the stack goes to the last element of ByteTensor.
        """
        raise NotImplementedError

    def _push(self, data: ByteTensor) -> None:
        """
        Push bytes on stack.
        The last element of ByteTensor becomes the top of the stack.
        """
        raise NotImplementedError

    @property
    def size(self) -> int:
        """
        Position of the top of the stack.
        Initial .size is arbitrary. So .size is relative and it's absolute value doesn't matter.
        """
        raise NotImplementedError

    @property
    def memory(self) -> int:
        """
        Count of bytes that are currently on the stack which were pushed or loaded on it from the outside.
        I.e it is the size of investigated area of the stack.
        It is the minimum amount of memory required to process the stack correctly, independent from it's realization.
        """
        raise NotImplementedError

    @property
    def device(self) -> device:
        """ 
        torch.device for pushed and popped tensors
        """
        raise NotImplementedError

    def save(self, file: BinaryIO) -> None:
        """
        Save the investigated area of the stack to the file as row bytes.
        Writes exactly .memory bytes.

        Top bytes of the stack go to last bytes of the file.
        """
        raise NotImplementedError

    def load(self, file: BinaryIO) -> None:
        """
        Load the entire file and put it on stack.
        Last bytes of the file go to the top of the stack.
        """
        raise NotImplementedError

    """
    Above: required to be implemented.
    Below: wrapper functions
    """


    def pop_tensor(self, shape: Size | int, dtype: dtype) -> Tensor:
        """
        Pop a tensor from stack with given shape and dtype.
        Totally prod(shape) * sizeof(dtype) bytes are popped.
        """
        if isinstance(shape, int):
            shape = (shape,)
        shape = tuple(int(s) for s in shape)
        numel = 1
        for s in shape:
            numel *= s
        itemsize = torch.empty(0, dtype=dtype).element_size()
        return self._pop(numel * itemsize).view(dtype).reshape(shape)

    def push_tensor(self, tensor: Tensor) -> None:
        """
        Pop a tensor from stack with given shape and dtype.
        Totally prod(shape) * sizeof(dtype) bytes are popped.
        """
        self._push(tensor.detach().contiguous().reshape(-1).view(torch.uint8))

    def pop_qtensor(self, shape: Size | int, dtype: dtype | qtype) -> Tensor | QTensor:
        if isinstance(dtype, qtype):
            data = self.pop_tensor(shape, dtype.itype)
            return QTensor(data, dtype)
        return self.pop_tensor(shape, dtype)

    def push_qtensor(self, tensor: Tensor | QTensor) -> None:
        if isinstance(tensor, QTensor):
            tensor = tensor.data
        return self.push_tensor(tensor)


    def __init__(self):
        def push(inp, shape=None, dtype=None):
            if isinstance(shape, int):
                shape = (shape,)
            reversibility_assert(shape is None or inp.shape == shape)
            reversibility_assert(dtype is None or inp.dtype == dtype)

            self.push_qtensor(inp)

            if shape is None and dtype is None:
                return inp.shape, inp.dtype
            elif shape is None and dtype is not None:
                return inp.shape
            elif shape is not None and dtype is None:
                return inp.dtype
            else:
                return None

        def pop(outp, shape=None, dtype=None):
            if shape is None and dtype is None:
                shape, dtype = outp
            elif shape is None and dtype is not None:
                shape = outp
            elif shape is not None and dtype is None:
                dtype = outp
            else:
                reversibility_assert(outp is None)

            reversibility_assert(shape is not None and dtype is not None)
            
            if isinstance(shape, int):
                shape = (shape,)

            return self.pop_qtensor(shape, dtype)

        self.push = ReversibleFunction(push, pop)
        self.pop = self.push.rev
