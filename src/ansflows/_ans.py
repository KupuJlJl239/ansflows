import torch
from torch import Tensor


class MultiUniformIntervalLayout:
    def __init__(
        self,
        L,
        p: Tensor,  # cumsum весов интервалов, (*B, k + 1), возрастает, float
        n: Tensor = None,  # cumsum количеств подинтервалов, (*B, k + 1), возрастает, int
        # min: int, max: int,   # интервал [min; max) мы как раз и будем разбивать на подинтервалы
    ):
        min, max = 0, L 
        if n is None:
            n = torch.ones_like(p, dtype=int)

        k = p.shape[-1] - 1
        B = p.shape[:-1]
        # assert p.shape == n.shape
        assert p.shape[-1] == n.shape[-1]

        # нормируем p так, чтобы оно было ровно от min - 0.5 до max - 0.5
        p = (p - p[..., :1]) / (p[..., -1:] - p[..., :1])
        p = p * (max - min) + min - 0.5
        
        self.all = B, k, p, n


    def get_interval(self, c: Tensor) -> tuple[Tensor, Tensor]:
        """ 
        По наблюдаемому символу c выдаёт соответствующий ему интревал.
        """
        B, k, p, n = self.all

        i = (n <= c[..., None]).sum(dim=-1, keepdim=True) - 1   # номер интервала где мы оказались (в идеале искать бинпоиском)
        assert ((0 <= i) & (i < k)).all()

        # границы большого интервала в исходном пространстве и в образе
        n0 = torch.gather(n, -1, i).squeeze(-1)
        n1 = torch.gather(n, -1, i + 1).squeeze(-1)
        p0 = torch.gather(p, -1, i).squeeze(-1)
        p1 = torch.gather(p, -1, i + 1).squeeze(-1)

        j = c - n0   # номер подинтервала, куда попал c
        coef = (p1 - p0) / (n1 - n0)  # коэффициент наклона линейного участка

        # вычисляем значения в образе и округляем их
        min = p0 + j * coef
        max = p0 + (j + 1) * coef
        max = torch.where(j + 1 == n1 - n0, p1, max)  # нужно для численной стабильности
        # assert 

        min = torch.ceil(min).int()
        max = torch.ceil(max).int()

        return min, max - min

    def get_symbol_and_interval(self, r):
        """ 
        По значению выдаёт тот интервал, куда это значение попало,
        а ещё символ, соответствующий интервалу.
        """
        B, k, p, n = self.all

        i = (p <= r[..., None]).sum(dim=-1, keepdim=True) - 1   # номер интервала где мы оказались (в идеале искать бинпоиском)

        # границы большого интервала в исходном пространстве и в образе
        n0 = torch.gather(n, -1, i).squeeze(-1)
        n1 = torch.gather(n, -1, i + 1).squeeze(-1)
        p0 = torch.gather(p, -1, i).squeeze(-1)
        p1 = torch.gather(p, -1, i + 1).squeeze(-1)

        j = torch.floor((n1 - n0)*(r - p0) / (p1 - p0)).int()  # номер подинтервала, куда попал r
        coef = (p1 - p0) / (n1 - n0)  # коэффициент наклона линейного участка

        # для численной стабильности: проверяем что выбрали нужный интервал
        min = p0 + j * coef
        max = p0 + (j + 1) * coef
        max = torch.where(j + 1 == n1 - n0, p1, max)  # нужно для численной стабильности
        j = torch.where(r < min, j - 1, j)
        j = torch.where(max <= r, j + 1, j)

        # считаем финальный результат
        min = p0 + j * coef
        max = p0 + (j + 1) * coef
        max = torch.where(j + 1 == n1 - n0, p1, max)  # нужно для численной стабильности

        min = torch.ceil(min).int()
        max = torch.ceil(max).int()
        c = n0 + j

        return c, min, max - min


def ans_encode(x, b, l, stack, B, L, dtype):
    # изначально x лежит в [L; B*L)
    assert ((L <= x) & (x <= B*L-1)).all()
    assert (0 < l).all()

    # переводим x в [l; B*l), записывая что-то на стек
    push_idx = B * l - 1 < x
    stack.push(x[push_idx].to(dtype))
    x[push_idx] = x[push_idx] // B
    assert ((l <= x) & (x <= B * l - 1)).all()

    # переводим x обратно в [L; B*L)
    x[...] = L * (x // l) + b + x % l
    assert ((L <= x) & (x <= B*L-1)).all()

def ans_decode(x, b, l, stack, B, L, dtype):
    # изначально x лежит в [L; B*L)
    assert ((L <= x) & (x <= B*L-1)).all()

    r = x % L 
    assert ((b <= r) & (r <= b + l - 1)).all()

    # переводим x в [l; B*l), пользуясь знанием интервала (assert выше)
    x[...] = l * (x % L) + r - b 
    assert ((l <= x) & (x <= B * l - 1)).all() 

    # переводим x обратно в [L; B*L), читая что-то со стека
    pop_idx = x < L
    g = stack.pop((pop_idx.sum()), dtype).to(x.dtype)
    x[pop_idx] = x[pop_idx] * B + g
    assert ((L <= x) & (x <= B*L-1)).all()


def split_tensor(x, d):
    N = x.shape[-1]
    k = (N - 1) // d + 1
    return [
        x[..., i * d : min(N, (i + 1) * d)] 
        for i in range(k)
    ]


class Ans:
    def __init__(self, stack, head_size, layout=MultiUniformIntervalLayout, dtype=torch.int32, device='cpu'):
        pass 

        L = 128*256
        B = 256*256
        stack_dtype = torch.uint16  # делаем вывод по 2 байта

        x = torch.empty(size=(head_size,), dtype=dtype, device=device)
        x[...] = L

        self.all = x, B, L, stack, stack_dtype, layout

    def encode(self, c, *args, **kwargs):
        x, B, L, stack, dtype, layout = self.all
        b, l = layout(L, *args, **kwargs).get_interval(c)
        ans_encode(x, b, l, stack, B, L, dtype)

    def decode(self, *args, **kwargs):
        x, B, L, stack, dtype, layout = self.all

        # for r in split_tensor(, d)
        r = x % L
        c, b, l = layout(L, *args, **kwargs).get_symbol_and_interval(r)
        ans_decode(x, b, l, stack, B, L, dtype)
        return c
    