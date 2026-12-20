import torch
from torch import Tensor, ByteTensor, Size, device, dtype
from typing import BinaryIO

from revpy import reversible, ReversibleFunction, reversibility_assert


from .stack import Stack
from .ans_range_layout import AnsRangeLayout, range_layout_shape, range_sublayout
from .ans_range_layout_multiuniform import AnsRangeLayoutMultiuniform


def ans_encode(x, b, l, stack, B, L, stype):
    # изначально x лежит в [L; B*L)
    assert ((L <= x) & (x <= B*L-1)).all()
    assert (0 < l).all()

    # переводим x в [l; B*l), записывая что-то на стек
    push_idx = B * l.to(x.dtype) - 1 < x
    stack.push[x[push_idx].to(stype)]
    x[push_idx] = x[push_idx] // B
    assert ((l <= x) & (x <= B * l.to(x.dtype) - 1)).all()

    # переводим x обратно в [L; B*L)
    x[...] = L * (x // l) + b + x % l
    assert ((L <= x) & (x <= B*L-1)).all()

def ans_decode(x, b, l, stack, B, L, stype):
    # изначально x лежит в [L; B*L)
    assert ((L <= x) & (x <= B*L-1)).all()

    r = x % L 
    assert ((b <= r) & (r <= b + l - 1)).all()

    # переводим x в [l; B*l), пользуясь знанием интервала (assert выше)
    x[...] = l * (x // L) + r - b 
    assert ((l <= x) & (x <= B * l.to(x.dtype) - 1)).all() 

    # переводим x обратно в [L; B*L), читая что-то со стека
    pop_idx = x < L
    g = stack.pop((pop_idx.sum().item(),), stype)[None].to(x.dtype)
    x[pop_idx] = x[pop_idx] * B + g
    assert ((L <= x) & (x <= B*L-1)).all()




class Ans:
    """
    ans.encode(parameters)[symbol]
    symbol = ans.decode(parameters)[None]

    ans.decode = ans.encode.rev
    """
    def __init__(
        self, 
        size: int, 
        stack: Stack, 
        # L: int=128*256, 
        # xtype=torch.int32, 
        # stype=torch.uint16, 
        L: int=128*256*256*256, 
        xtype=torch.int64, 
        stype=torch.uint32, 
        layout=AnsRangeLayoutMultiuniform
    ):
        x = torch.empty(size=(size,), dtype=xtype, device=stack.device)
        x[...] = L

        assert torch.iinfo(stype).min == 0
        B = torch.iinfo(stype).max + 1

        self.x = x 
        self.stack = stack
        self.all = x, size, stack, B, L, stype, layout


        def encode(c, *args, **kwargs):
            self._encode(c, *args, **kwargs)

        def decode(none, *args, **kwargs):
            reversibility_assert(none is none)
            return self._decode(*args, **kwargs)

        self.encode = ReversibleFunction(encode, decode)
        self.decode = self.encode.rev

    def _encode(self, c, *args, **kwargs):
        x, n, stack, B, L, stype, layout = self.all
        N = range_layout_shape(*args, **kwargs)
        assert c.shape[0] == N

        iters = ((N - 1) // n) + 1

        for i in range(iters):
            pos = i * n
            size = min(N - pos, n)

            _args, _kwargs = range_sublayout(pos, pos + size, *args, **kwargs)
            b, l = layout(L, *_args, **_kwargs).get_interval(c[pos:pos+size])
            assert b.shape == (size,)
            assert l.shape == (size,)

            ans_encode(x[:size], b, l, stack, B, L, stype)

    def _decode(self, *args, **kwargs):
        x, n, stack, B, L, stype, layout = self.all
        N = range_layout_shape(*args, **kwargs)

        iters = ((N - 1) // n) + 1
        cs = []
        for i in range(iters):
            pos = i * n
            size = min(N - pos, n)

            _args, _kwargs = range_sublayout(pos, pos + size, *args, **kwargs)
            c, b, l = layout(L, *_args, **_kwargs).get_symbol_and_interval(x[:size] % L)
            assert c.shape == (size,)
            assert b.shape == (size,)
            assert l.shape == (size,)

            ans_decode(x[:size], b, l, stack, B, L, stype)
            cs.append(c)

        c = torch.cat(cs)
        assert c.shape == (N,)
        return c

    @property
    def size(self):
        """
        Approximate size of current ans state (in bytes).
        """
        return (torch.log2(self.x).sum() / 8).item()

    @property
    def memory(self):
        """
        Real size of current ans state (in bytes).
        """
        return (self.x.element_size() * self.x.numel()).item()



