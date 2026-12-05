import torch


class Stack:
    """
    Бесконечный байтовый стек с ленивой материализацией.

    Модель:
    * вершина стека — неявный курсор на бесконечной ленте байт;
    * ниже материализованной области лежит ленивый поток случайных байт,
      который генерируется на device через torch RNG при первом заходе;
    * верхние до max_pages_on_device страниц живут на device в виде
      torch.uint8-тензоров длины page_size, остальные материализованные
      страницы — в RAM как bytes длины page_size;
    * size() возвращает знаковый сдвиг вершины относительно исходного
      положения (положительный после push, отрицательный после pop ниже
      материализованной области).

    Семантическое замечание: байты ниже материализованной области
    недетерминированы — при повторном заходе туда генерируются новые
    случайные байты. Если нужна воспроизводимость, фиксируйте torch RNG
    снаружи.
    """

    def __init__(self, device='cpu', page_size=1024 * 1024, max_pages_on_device=3):
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if max_pages_on_device < 1:
            raise ValueError("max_pages_on_device must be at least 1")

        self.device = device
        self.page_size = int(page_size)
        self.max_pages_on_device = int(max_pages_on_device)

        self.device_pages = []   # list[torch.Tensor(uint8, (page_size,))] on device
        self.ram_pages = []      # list[bytes] длины page_size, нижние -> верхние
        self.top_offset = 0      # занятых байт в верхней device-странице
        self._size = 0

    # ------------------------------------------------------------------ utils

    def _random_page(self) -> torch.Tensor:
        # Генерация сразу на целевом устройстве через torch RNG.
        return torch.randint(
            0, 256, (self.page_size,), dtype=torch.uint8, device=self.device
        )

    def _pull_page(self) -> torch.Tensor:
        # RAM -> device: frombuffer zero-copy на CPU-стороне, ровно один H2D.
        if self.ram_pages:
            data = self.ram_pages.pop()
            return torch.frombuffer(
                bytearray(data), dtype=torch.uint8
            ).to(self.device)
        return self._random_page()

    def _evict_bottom(self) -> None:
        # device -> RAM: одна D2H + один tobytes. Никаких промежуточных копий.
        bottom = self.device_pages.pop(0)
        self.ram_pages.append(bottom.cpu().numpy().tobytes())

    # ------------------------------------------------------------- public API

    def pop(self, shape, dtype) -> torch.Tensor:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if isinstance(shape, int):
            shape = (shape,)
        shape = tuple(int(s) for s in shape)

        itemsize = torch.empty(0, dtype=dtype).element_size()
        numel = 1
        for s in shape:
            numel *= s
        n = numel * itemsize

        if n == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)

        parts = []          # views, собираем «сверху вниз»
        remaining = n

        while remaining > 0:
            if self.top_offset == 0:
                # верхняя страница исчерпана — снимаем её
                if self.device_pages:
                    self.device_pages.pop()
                    self.top_offset = (
                        self.page_size if self.device_pages else 0
                    )
                # на device пусто — поднимаем из RAM или генерируем
                if self.top_offset == 0:
                    self.device_pages.append(self._pull_page())
                    self.top_offset = self.page_size

            take = min(remaining, self.top_offset)
            # ВАЖНО: без clone. cat ниже всё равно скопирует,
            # а исходные страницы до cat не модифицируются.
            parts.append(
                self.device_pages[-1][
                    self.top_offset - take:self.top_offset
                ]
            )
            self.top_offset -= take
            remaining -= take

        # Один cat — вся склейка. parts[::-1]: срез верхней страницы даёт
        # байты «сверху вниз», а склеивать надо «снизу вверх».
        raw = torch.cat(parts[::-1])

        # Подчистить пустую верхнюю страницу после точного попадания
        # в границу страницы (top_offset == 0).
        while self.device_pages and self.top_offset == 0:
            self.device_pages.pop()
            self.top_offset = (
                self.page_size if self.device_pages else 0
            )

        self._size -= n
        return raw.view(dtype).reshape(shape)

    def push(self, tensor: torch.Tensor) -> None:
        n = tensor.numel() * tensor.element_size()
        if n == 0:
            return

        # Один view; без round-trip через CPU/RAM.
        flat = tensor.detach().contiguous().reshape(-1)
        if flat.dtype != torch.uint8:
            flat = flat.view(torch.uint8)

        pos = 0
        while pos < n:
            if not self.device_pages or self.top_offset == self.page_size:
                self.device_pages.append(
                    torch.empty(
                        self.page_size,
                        dtype=torch.uint8,
                        device=self.device,
                    )
                )
                self.top_offset = 0
                while len(self.device_pages) > self.max_pages_on_device:
                    self._evict_bottom()

            take = min(n - pos, self.page_size - self.top_offset)
            self.device_pages[-1][
                self.top_offset:self.top_offset + take
            ] = flat[pos:pos + take]
            self.top_offset += take
            pos += take

        self._size += n

    def size(self) -> int:
        return self._size