"""Fast-path regressions for MHCPostFwdOp on Ascend.

The fast path repeats a call only when its three inputs are real, contiguous NPU
tensors of the same shapes, dtypes and device. These cases guard the five ways that
guard can go wrong: a hit must be bit-exact, a shape switch must fall back, a
non-contiguous view must fall back, an invalid call must keep the checked error, and
an NPU graph capture/replay must stay correct.
"""

import pytest
import torch

from tileops.ops import MHCPostFwdOp
from workloads.device import run_device

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _requires_ascend() -> None:
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")


def _make(batch: int = 2, n_expand: int = 4, c_x: int = 256):
    device = torch.device(run_device())
    x = torch.randn(batch, c_x, device=device, dtype=torch.bfloat16)
    h = torch.randn(batch, n_expand, device=device, dtype=torch.float32)
    r = torch.randn(batch, n_expand * c_x, device=device, dtype=torch.bfloat16)
    return x, h, r


def _ref(x: torch.Tensor, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    batch, c_x = x.shape
    n_expand = h.shape[1]
    mixed = h.unsqueeze(2).float() @ x.unsqueeze(1).float()
    return (mixed.reshape(batch, n_expand * c_x) + r.float()).bfloat16()


def _count_checked_calls(monkeypatch, op: MHCPostFwdOp) -> list[int]:
    """Count calls that reach the checked path; the fast path must not increment it."""
    calls: list[int] = []
    checked = op._run_call

    def counted(*args, **kwargs):
        calls.append(1)
        return checked(*args, **kwargs)

    monkeypatch.setattr(op, "_run_call", counted)
    return calls


def test_contiguous_repeat_reuses_kernel_and_is_bit_exact(monkeypatch) -> None:
    """A repeated contiguous call bypasses the checked path and matches bit for bit."""
    x, h, r = _make()
    op = MHCPostFwdOp()
    calls = _count_checked_calls(monkeypatch, op)

    first = op(x, h, r)
    assert len(calls) == 1
    assert op._fast_call is not None

    second = op(x, h, r)
    assert len(calls) == 1, "the repeated call reached the checked path"
    assert torch.equal(first, second)
    torch.testing.assert_close(second, _ref(x, h, r), atol=1e-2, rtol=1e-2)


def test_shape_switch_falls_back_and_recaches(monkeypatch) -> None:
    """A different shape takes the checked path and replaces the cached key."""
    x1, h1, r1 = _make(c_x=256)
    x2, h2, r2 = _make(c_x=320)
    op = MHCPostFwdOp()
    calls = _count_checked_calls(monkeypatch, op)

    y1 = op(x1, h1, r1)
    assert len(calls) == 1
    op(x1, h1, r1)
    assert len(calls) == 1

    y2 = op(x2, h2, r2)
    assert len(calls) == 2, "the new shape did not take the checked path"
    op(x2, h2, r2)
    assert len(calls) == 2

    y1_again = op(x1, h1, r1)
    assert len(calls) == 3, "returning to the first shape did not recache"

    torch.testing.assert_close(y1, _ref(x1, h1, r1), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y2, _ref(x2, h2, r2), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y1_again, y1)


def test_non_contiguous_inputs_fall_back_and_stay_correct(monkeypatch) -> None:
    """A non-contiguous view never enters the fast path, before or after a cache."""
    device = torch.device(run_device())
    batch, n_expand, c_x = 2, 4, 256
    x = torch.randn(c_x, batch, device=device, dtype=torch.bfloat16).t()
    h = torch.randn(n_expand, batch, device=device, dtype=torch.float32).t()
    r = torch.randn(n_expand * c_x, batch, device=device, dtype=torch.bfloat16).t()
    assert not x.is_contiguous() and not h.is_contiguous() and not r.is_contiguous()

    op = MHCPostFwdOp()
    calls = _count_checked_calls(monkeypatch, op)
    out = op(x, h, r)
    assert len(calls) == 1
    assert op._fast_call is None, "a non-contiguous call installed the fast path"
    torch.testing.assert_close(out, _ref(x, h, r), atol=1e-2, rtol=1e-2)

    # A contiguous call installs the cache; a later non-contiguous call must miss it.
    xc, hc, rc = _make()
    op(xc, hc, rc)
    assert len(calls) == 2
    op(xc, hc, rc)
    assert len(calls) == 2
    out_nc = op(x, h, r)
    assert len(calls) == 3, "a non-contiguous call was served by the fast path"
    torch.testing.assert_close(out_nc, _ref(x, h, r), atol=1e-2, rtol=1e-2)


def test_invalid_calls_keep_the_checked_error(monkeypatch) -> None:
    """Bad dtype/shape raises the same error the checked path raises."""
    x, h, r = _make()
    op = MHCPostFwdOp()
    _count_checked_calls(monkeypatch, op)
    op(x, h, r)

    slow = MHCPostFwdOp()
    slow.set_fast_path(False)

    with pytest.raises(ValueError) as fast_dtype:
        op(x.float(), h, r)
    with pytest.raises(ValueError) as slow_dtype:
        slow(x.float(), h, r)
    assert str(fast_dtype.value) == str(slow_dtype.value)

    bad_h = h[:, :3].contiguous()
    with pytest.raises(ValueError) as fast_shape:
        op(x, bad_h, r)
    with pytest.raises(ValueError) as slow_shape:
        slow(x, bad_h, r)
    assert str(fast_shape.value) == str(slow_shape.value)

    # A failed call must not have poisoned the cache for a valid call.
    out = op(x, h, r)
    torch.testing.assert_close(out, _ref(x, h, r), atol=1e-2, rtol=1e-2)


def test_npugraph_capture_and_replay_single_and_chain() -> None:
    """A warmed fast path still captures and replays in NPU graphs."""
    import torch_npu  # noqa: F401

    x, h, r = _make()
    op = MHCPostFwdOp()
    ref = op(x, h, r)
    torch.npu.synchronize()
    assert op._fast_call is not None

    static_x, static_h, static_r = x.clone(), h.clone(), r.clone()
    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        for _ in range(3):
            op(static_x, static_h, static_r)
    torch.npu.current_stream().wait_stream(side)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        single = op(static_x, static_h, static_r)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(single, ref, atol=1e-2, rtol=1e-2)

    chain = torch.npu.NPUGraph()
    with torch.npu.graph(chain):
        outputs = [op(static_x, static_h, static_r) for _ in range(8)]
    torch.npu.synchronize()
    chain.replay()
    torch.npu.synchronize()
    for output in outputs:
        torch.testing.assert_close(output, ref, atol=1e-2, rtol=1e-2)
