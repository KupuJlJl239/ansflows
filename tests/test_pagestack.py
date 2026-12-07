import io

import pytest
import torch

from ansflows import Stack, PageStack


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_stack(page_size=4, max_pages=2):
    """Tiny CPU PageStack for edge-case testing."""
    return PageStack(device='cpu', page_size=page_size, max_pages_on_device=max_pages)


def u8(values):
    return torch.tensor(values, dtype=torch.uint8)


def save_to_bytes(stack: PageStack) -> bytes:
    buf = io.BytesIO()
    stack.save(buf)
    return buf.getvalue()


def load_from_bytes(stack: PageStack, data: bytes) -> None:
    stack.load(io.BytesIO(data))


# ---------------------------------------------------------------------------
# Abstract class interface
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda s: s._pop(1),
    lambda s: s._push(torch.tensor([1], dtype=torch.uint8)),
    lambda s: s.size,
    lambda s: s.memory,
    lambda s: s.device,
    lambda s: s.save(io.BytesIO()),
    lambda s: s.load(io.BytesIO(b'')),
])
def test_abstract_stack_methods_raise(call):
    # Works for both NotImplementedError and the buggy `raise NotImplemented`.
    with pytest.raises((NotImplementedError, TypeError)):
        call(Stack())


# ---------------------------------------------------------------------------
# Basic push/pop
# ---------------------------------------------------------------------------

def test_push_then_pop_single_byte_tensor_roundtrips():
    s = make_stack()
    data = u8([42])
    s.push_tensor(data)
    assert s.size == 1
    assert s.memory == 1
    assert torch.equal(s.pop_tensor((1,), torch.uint8), data)
    assert s.size == 0
    assert s.memory == 0


def test_push_then_pop_small_tensor_roundtrips():
    s = make_stack()
    data = u8([10, 20, 30])
    s.push_tensor(data)
    assert torch.equal(s.pop_tensor((3,), torch.uint8), data)


def test_push_three_tensors_pops_back_in_LIFO_order():
    s = make_stack()
    a, b, c = u8([1, 2]), u8([3]), u8([4, 5, 6])
    s.push_tensor(a)
    s.push_tensor(b)
    s.push_tensor(c)
    assert s.size == 6
    assert torch.equal(s.pop_tensor((3,), torch.uint8), c)
    assert torch.equal(s.pop_tensor((1,), torch.uint8), b)
    assert torch.equal(s.pop_tensor((2,), torch.uint8), a)
    assert s.size == 0


def test_int_shape_argument_is_accepted():
    s = make_stack()
    data = u8([1, 2, 3])
    s.push_tensor(data)
    out = s.pop_tensor(3, torch.uint8)  # int, not Size
    assert out.shape == (3,)
    assert torch.equal(out, data)


def test_zero_sized_push_and_pop_are_noops():
    s = make_stack()
    s.push_tensor(torch.empty(0, dtype=torch.uint8))
    assert s.size == 0 and s.memory == 0
    out = s.pop_tensor((0,), torch.uint8)
    assert out.shape == (0,)
    assert s.size == 0


def test_device_property_reports_configured_device():
    s = make_stack()
    assert s.device == torch.device('cpu')
    s.push_tensor(u8([1]))
    assert s.pop_tensor((1,), torch.uint8).device == torch.device('cpu')


# ---------------------------------------------------------------------------
# Cross-page scenarios
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_bytes", [1, 3, 4, 5, 8, 9, 12, 13])
def test_push_pop_across_page_boundaries(n_bytes):
    # page_size=4 -> sizes cover partial/exact/multi page cases.
    s = make_stack(page_size=4, max_pages=3)
    data = u8(range(n_bytes))
    s.push_tensor(data)
    assert s.size == n_bytes
    assert s.memory == n_bytes
    assert torch.equal(s.pop_tensor((n_bytes,), torch.uint8), data)
    assert s.size == 0


def test_push_exactly_one_page_then_pop():
    s = make_stack(page_size=4)
    data = u8([1, 2, 3, 4])
    s.push_tensor(data)
    assert s.size == 4
    assert torch.equal(s.pop_tensor((4,), torch.uint8), data)
    assert s.size == 0


def test_push_spanning_multiple_pages_pop_returns_bytes_in_correct_order():
    s = make_stack(page_size=4, max_pages=3)
    data = u8([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])
    s.push_tensor(data)
    assert torch.equal(s.pop_tensor((10,), torch.uint8), data)


# ---------------------------------------------------------------------------
# Eviction to RAM
# ---------------------------------------------------------------------------

def test_push_exceeding_max_pages_evicts_to_ram_and_still_pops_correctly():
    # max_pages=2, page_size=4 -> pushing 12 bytes forces one eviction.
    s = make_stack(page_size=4, max_pages=2)
    data = u8(range(12))
    s.push_tensor(data)
    assert s.size == 12
    assert len(s._device_pages) == 2
    assert len(s._ram_pages) == 1
    assert torch.equal(s.pop_tensor((12,), torch.uint8), data)


def test_max_pages_on_device_one_still_roundtrips():
    s = make_stack(page_size=4, max_pages=1)
    data = u8(range(20))
    s.push_tensor(data)
    assert len(s._device_pages) == 1
    assert torch.equal(s.pop_tensor((20,), torch.uint8), data)


def test_extreme_page_size_one_max_pages_one():
    s = make_stack(page_size=1, max_pages=1)
    data = u8([10, 20, 30])
    s.push_tensor(data)
    assert torch.equal(s.pop_tensor((3,), torch.uint8), data)


# ---------------------------------------------------------------------------
# Pop below initial position (random materialisation)
# ---------------------------------------------------------------------------

def test_pop_from_empty_stack_returns_random_bytes_and_negative_size():
    s = make_stack()
    assert s.size == 0
    out = s.pop_tensor((5,), torch.uint8)
    assert out.shape == (5,) and out.dtype == torch.uint8
    assert s.size == -5
    assert s.memory == 0  # nothing was pushed, so nothing to save


def test_pop_beyond_pushed_content_returns_pushed_bytes_at_top():
    s = make_stack(page_size=4)
    s.push_tensor(u8([1, 2, 3, 4]))
    out = s.pop_tensor((6,), torch.uint8)  # 2 random bytes below, then [1,2,3,4]
    assert s.size == -2
    assert s.memory == 0
    # The pushed bytes are at the very top of the returned tensor.
    assert torch.equal(out[-4:], u8([1, 2, 3, 4]))


def test_push_after_pop_below_zero_saves_only_pushed_part():
    s = make_stack(page_size=4)
    s.pop_tensor((5,), torch.uint8)   # materialise random bytes below; size=-5, mem=0
    s.push_tensor(u8([10, 20, 30]))   # size=-2, mem=3
    assert s.size == -2
    assert s.memory == 3
    assert save_to_bytes(s) == bytes([10, 20, 30])


# ---------------------------------------------------------------------------
# dtype / shape support
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float32,
])
def test_push_pop_roundtrip_various_dtypes(dtype):
    s = make_stack(page_size=32)
    t = torch.arange(6).to(dtype)
    s.push_tensor(t)
    assert s.size == 6 * torch.empty(0, dtype=dtype).element_size()
    out = s.pop_tensor((6,), dtype)
    assert out.dtype == dtype
    assert torch.equal(out, t)


def test_push_pop_2d_tensor():
    s = make_stack(page_size=32)
    t = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    s.push_tensor(t)
    out = s.pop_tensor((2, 3), torch.int32)
    assert out.shape == (2, 3)
    assert torch.equal(out, t)


# ---------------------------------------------------------------------------
# size / memory counters
# ---------------------------------------------------------------------------

def test_memory_tracks_pushed_bytes_and_is_clamped_at_zero():
    s = make_stack(page_size=4)
    s.push_tensor(u8(range(10)))
    assert s.size == 10 and s.memory == 10
    s.pop_tensor((3,), torch.uint8)
    assert s.size == 7 and s.memory == 7
    s.pop_tensor((9,), torch.uint8)        # goes below zero
    assert s.size == -2 and s.memory == 0
    s.push_tensor(u8([99]))
    assert s.size == -1 and s.memory == 1


def test_interleaved_push_pop_size_and_save_payload():
    s = make_stack(page_size=4)
    s.push_tensor(u8([1, 2, 3, 4, 5]))   # size=5, mem=5
    s.pop_tensor((3,), torch.uint8)       # size=2, mem=2
    s.push_tensor(u8([6, 7, 8, 9]))       # size=6, mem=6
    assert s.size == 6
    assert s.memory == 6
    # Kept [1,2] followed by the new [6,7,8,9].
    assert save_to_bytes(s) == bytes([1, 2, 6, 7, 8, 9])


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

def test_save_empty_stack_writes_zero_bytes():
    s = make_stack()
    assert save_to_bytes(s) == b''


def test_save_of_pushed_bytes_has_expected_payload():
    s = make_stack()
    s.push_tensor(u8([1, 2, 3]))
    assert save_to_bytes(s) == bytes([1, 2, 3])


@pytest.mark.parametrize("n_bytes", [1, 3, 4, 5, 8, 9, 12])
def test_save_load_roundtrip_across_page_boundaries(n_bytes):
    s1 = make_stack(page_size=4, max_pages=2)
    data = u8(range(n_bytes))
    s1.push_tensor(data)
    payload = save_to_bytes(s1)
    assert payload == data.numpy().tobytes()

    s2 = make_stack(page_size=4, max_pages=2)
    load_from_bytes(s2, payload)
    assert s2.size == n_bytes
    assert s2.memory == n_bytes
    assert torch.equal(s2.pop_tensor((n_bytes,), torch.uint8), data)


def test_save_load_roundtrip_with_eviction_to_ram():
    s1 = make_stack(page_size=4, max_pages=2)
    data = u8(range(20))
    s1.push_tensor(data)
    payload = save_to_bytes(s1)
    assert payload == data.numpy().tobytes()

    s2 = make_stack(page_size=4, max_pages=2)
    load_from_bytes(s2, payload)
    assert torch.equal(s2.pop_tensor((20,), torch.uint8), data)


def test_save_after_partial_pop_writes_only_pushed_portion():
    s = make_stack(page_size=4)
    s.push_tensor(u8(range(10)))
    s.pop_tensor((3,), torch.uint8)   # drop top 3
    payload = save_to_bytes(s)
    assert payload == bytes(range(7))


def test_load_into_fresh_stack_works():
    data = bytes(range(6))
    s = make_stack(page_size=4, max_pages=2)
    load_from_bytes(s, data)
    assert s.size == 6
    assert s.memory == 6
    assert torch.equal(s.pop_tensor((6,), torch.uint8), u8(range(6)))


def test_load_into_non_empty_stack_raises():
    s = make_stack()
    s.push_tensor(u8([1, 2, 3]))
    with pytest.raises(RuntimeError):
        load_from_bytes(s, b'abcd')


def test_load_of_partial_last_page_marks_top_offset_correctly():
    data = bytes([1, 2, 3, 4, 5])   # page_size=4 -> last page partial
    s = make_stack(page_size=4, max_pages=3)
    load_from_bytes(s, data)
    assert s.size == 5
    assert s._top_offset == 1
    assert torch.equal(s.pop_tensor((5,), torch.uint8), u8([1, 2, 3, 4, 5]))


def test_load_of_exact_multiple_of_page_size():
    data = bytes([1, 2, 3, 4, 5, 6, 7, 8])   # exactly 2 pages
    s = make_stack(page_size=4, max_pages=3)
    load_from_bytes(s, data)
    assert s.size == 8
    assert torch.equal(s.pop_tensor((8,), torch.uint8), u8([1, 2, 3, 4, 5, 6, 7, 8]))


def test_load_empty_bytes_is_noop():
    s = make_stack()
    load_from_bytes(s, b'')
    assert s.size == 0 and s.memory == 0


def test_save_load_page_size_one():
    s1 = make_stack(page_size=1, max_pages=2)
    data = u8([1, 2, 3, 4, 5])
    s1.push_tensor(data)
    payload = save_to_bytes(s1)
    assert payload == bytes([1, 2, 3, 4, 5])

    s2 = make_stack(page_size=1, max_pages=2)
    load_from_bytes(s2, payload)
    assert torch.equal(s2.pop_tensor((5,), torch.uint8), data)


def test_save_of_loaded_stack_reproduces_original_payload():
    payload = bytes(range(17))
    s = make_stack(page_size=4, max_pages=2)
    load_from_bytes(s, payload)
    assert save_to_bytes(s) == payload