import torch
from torch import Tensor, ByteTensor, Size, device, dtype
from typing import BinaryIO

from .ans_range_layout import AnsRangeLayout


class AnsRangeLayoutMultiuniform(AnsRangeLayout):
    def __init__(
        self,
        L,
        p: Tensor,  # cumsum весов интервалов, (*B, k + 1), возрастает, float
        n: Tensor = None,  # cumsum количеств подинтервалов, (*B, k + 1), возрастает, int
        # min: int, max: int,   # интервал [min; max) мы как раз и будем разбивать на подинтервалы
    ):
        min, max = 0, L 
        if n is None:
            n = torch.arange(p.shape[1])[None, :].repeat(p.shape[0], 1)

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