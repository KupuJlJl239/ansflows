from .stack import *


class PageStack(Stack):
    """
    Stack implementation with lazy materialisation.

    * Top pages live on `device` as uint8 tensors of page_size bytes;
      at most `max_pages_on_device` of them, the rest of the materialised
      area lives in RAM as `bytes` pages (lower part of the stack).
    * Below the materialised area is an implicit stream of random bytes,
      generated lazily via torch RNG on `device` when first touched.
    * `.size` is the signed offset of the top from the initial position;
      `.memory` is `max(0, pushed_total - popped_since_last_push_that_hit_zero)`.

    `.load` is only implemented for a fresh PageStack.
    """

    def __init__(self, device='cpu', page_size=1024 * 1024, max_pages_on_device=3):
        super().__init__()
        
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if max_pages_on_device < 1:
            raise ValueError("max_pages_on_device must be at least 1")

        self._device = device if isinstance(device, torch.device) else torch.device(device)
        self.page_size = int(page_size)
        self.max_pages_on_device = int(max_pages_on_device)

        self._device_pages = []   # list[torch.uint8 Tensor(page_size,)] on _device
        self._ram_pages = []      # list[bytes] of length page_size, bottom -> top
        self._top_offset = 0      # used bytes in the top device page
        self._size = 0
        self._memory = 0

    # ------------------------------------------------------------- properties

    @property
    def size(self) -> int:
        return self._size

    @property
    def memory(self) -> int:
        return self._memory

    @property
    def device(self) -> device:
        return self._device

    # ----------------------------------------------------------------- utils

    def _random_page(self) -> Tensor:
        return torch.randint(0, 256, (self.page_size,),
                             dtype=torch.uint8, device=self._device)

    def _pull_page(self) -> Tensor:
        if self._ram_pages:
            data = self._ram_pages.pop()
            return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(self._device)
        return self._random_page()

    def _evict_bottom(self) -> None:
        bottom = self._device_pages.pop(0)
        self._ram_pages.append(bottom.cpu().numpy().tobytes())

    # ----------------------------------------------------------- core ops

    def _pop(self, n: int) -> ByteTensor:
        if n == 0:
            return torch.empty(0, dtype=torch.uint8, device=self._device)

        parts = []
        remaining = n
        while remaining > 0:
            if self._top_offset == 0:
                if self._device_pages:
                    self._device_pages.pop()
                    self._top_offset = self.page_size if self._device_pages else 0
                if self._top_offset == 0:
                    self._device_pages.append(self._pull_page())
                    self._top_offset = self.page_size

            take = min(remaining, self._top_offset)
            parts.append(self._device_pages[-1][self._top_offset - take:self._top_offset])
            self._top_offset -= take
            remaining -= take

        raw = torch.cat(parts[::-1])

        while self._device_pages and self._top_offset == 0:
            self._device_pages.pop()
            self._top_offset = self.page_size if self._device_pages else 0

        self._size -= n
        self._memory = max(0, self._memory - n)
        return raw

    def _push(self, data: ByteTensor) -> None:
        flat = data.reshape(-1)
        n = flat.numel()
        if n == 0:
            return

        pos = 0
        while pos < n:
            if not self._device_pages or self._top_offset == self.page_size:
                self._device_pages.append(
                    torch.empty(self.page_size, dtype=torch.uint8, device=self._device)
                )
                self._top_offset = 0
                while len(self._device_pages) > self.max_pages_on_device:
                    self._evict_bottom()

            take = min(n - pos, self.page_size - self._top_offset)
            self._device_pages[-1][self._top_offset:self._top_offset + take] = flat[pos:pos + take]
            self._top_offset += take
            pos += take

        self._size += n
        self._memory += n

    # --------------------------------------------------------------- save/load

    def save(self, file: BinaryIO) -> None:
        M = self._memory
        if M == 0:
            return

        # Walk down from top: device pages first (top-down), then RAM pages.
        device_parts = []
        remaining = M
        for i in range(len(self._device_pages) - 1, -1, -1):
            if remaining == 0:
                break
            page = self._device_pages[i]
            avail = self._top_offset if i == len(self._device_pages) - 1 else self.page_size
            take = min(remaining, avail)
            device_parts.append(page[avail - take:avail])
            remaining -= take

        ram_parts = []
        for i in range(len(self._ram_pages) - 1, -1, -1):
            if remaining == 0:
                break
            data = self._ram_pages[i]
            take = min(remaining, self.page_size)
            ram_parts.append(data[self.page_size - take:self.page_size])
            remaining -= take

        assert remaining == 0, "memory invariant violated: not fully materialised"

        # Bottom-to-top: RAM (bottom) first, then device (top).
        for part in reversed(ram_parts):
            file.write(part)

        if device_parts:
            if len(device_parts) == 1:
                file.write(device_parts[0].cpu().numpy().tobytes())
            else:
                file.write(torch.cat(device_parts[::-1]).cpu().numpy().tobytes())

    def load(self, file: BinaryIO) -> None:
        if (self._device_pages or self._ram_pages or self._top_offset != 0
                or self._size != 0 or self._memory != 0):
            raise RuntimeError("load() requires an empty (freshly-created) PageStack")

        pending = file.read(self.page_size)
        if not pending:
            return

        while True:
            nxt = file.read(self.page_size)
            if not nxt:
                # pending is the last (possibly partial) chunk -> device.
                if len(pending) == self.page_size:
                    self._device_pages.append(
                        torch.frombuffer(bytearray(pending), dtype=torch.uint8).to(self._device)
                    )
                    self._top_offset = self.page_size
                else:
                    page = torch.zeros(self.page_size, dtype=torch.uint8, device=self._device)
                    page[:len(pending)] = torch.frombuffer(
                        bytearray(pending), dtype=torch.uint8
                    ).to(self._device)
                    self._device_pages.append(page)
                    self._top_offset = len(pending)
                break
            # pending was a full non-last page -> RAM.
            self._ram_pages.append(pending)
            pending = nxt

        total = sum(len(p) for p in self._ram_pages) + self._top_offset
        self._size = total
        self._memory = total