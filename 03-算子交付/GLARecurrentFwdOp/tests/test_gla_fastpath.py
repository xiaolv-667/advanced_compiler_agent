"""Fast-path and graph regressions for GLARecurrentFwdOp on Ascend.

The fast path repeats a call only when its five inputs are real, contiguous NPU
tensors of the same shapes, dtypes and device. These cases guard the ways that
guard can go wrong: a hit must be bit-exact, a shape switch must fall back, a
non-contiguous view must fall back, an invalid call must keep the checked error,
the explicit ``forward_into`` buffers must match the checked path (including
``new_state is state``), and an NPU graph capture/replay must stay correct.
"""

import pytest
import torch

from tileops.ops import GLARecurrentFwdOp
from workloads.device import run_device

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _requires_ascend() -> None:
    if torch.device(run_device()).type != "npu":
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")


def _make(batch: int = 1, heads: int = 8):
    device = torch.device(run_device())
    dtype = torch.bfloat16
    q = torch.randn(batch, heads, 128, device=device, dtype=dtype) * 0.1
    k = torch.randn(batch, heads, 128, device=device, dtype=dtype) * 0.1
    v = torch.randn(batch, heads, 128, device=device, dtype=dtype) * 0.1
    gk = -torch.rand(batch, heads, 128, device=device, dtype=dtype)
    state = torch.randn(batch, heads, 128, 128, device=device, dtype=dtype) * 0.1
    return q, k, v, gk, state


def _count_checked_calls(monkeypatch, op: GLARecurrentFwdOp) -> list[int]:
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
    q, k, v, gk, state = _make()
    op = GLARecurrentFwdOp()
    calls = _count_checked_calls(monkeypatch, op)

    first = op(q, k, v, gk, state)
    assert len(calls) == 1
    assert op._fast_call is not None

    second = op(q, k, v, gk, state)
    assert len(calls) == 1, "the repeated call reached the checked path"
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_shape_switch_falls_back_and_recaches(monkeypatch) -> None:
    """A different shape takes the checked path and replaces the cached key."""
    q1, k1, v1, g1, s1 = _make(heads=8)
    q2, k2, v2, g2, s2 = _make(heads=16)
    op = GLARecurrentFwdOp()
    calls = _count_checked_calls(monkeypatch, op)

    y1 = op(q1, k1, v1, g1, s1)
    assert len(calls) == 1
    op(q1, k1, v1, g1, s1)
    assert len(calls) == 1

    y2 = op(q2, k2, v2, g2, s2)
    assert len(calls) == 2, "the new shape did not take the checked path"
    op(q2, k2, v2, g2, s2)
    assert len(calls) == 2

    y1_again = op(q1, k1, v1, g1, s1)
    assert len(calls) == 3, "returning to the first shape did not recache"
    assert torch.equal(y1[0], y1_again[0])
    assert torch.equal(y1[1], y1_again[1])
    assert torch.equal(y2[0], op(q2, k2, v2, g2, s2)[0])


def test_non_contiguous_inputs_never_install_the_fast_path(monkeypatch) -> None:
    """A non-contiguous view is refused by the guard and never installs a cache."""
    device = torch.device(run_device())
    dtype = torch.bfloat16
    batch, heads = 1, 8
    q = (torch.randn(128, batch * heads, device=device, dtype=dtype) * 0.1).t().view(
        batch, heads, 128
    )
    k = (torch.randn(128, batch * heads, device=device, dtype=dtype) * 0.1).t().view(
        batch, heads, 128
    )
    v = (torch.randn(128, batch * heads, device=device, dtype=dtype) * 0.1).t().view(
        batch, heads, 128
    )
    gk = (-torch.rand(128, batch * heads, device=device, dtype=dtype)).t().view(
        batch, heads, 128
    )
    state = (torch.randn(128, batch * heads * 128, device=device, dtype=dtype) * 0.1).t().view(
        batch, heads, 128, 128
    )
    assert not q.is_contiguous() and not state.is_contiguous()
    assert not GLARecurrentFwdOp._fast_guard((q, k, v, gk, state))

    op = GLARecurrentFwdOp()
    calls = _count_checked_calls(monkeypatch, op)
    # The kernel's packed ABI refuses a non-contiguous view, exactly as before the
    # fast path existed; what matters here is that no cache was installed.
    with pytest.raises(Exception):
        op(q, k, v, gk, state)
    assert len(calls) == 1
    assert op._fast_call is None, "a non-contiguous call installed the fast path"

    # A contiguous call installs the cache and a repeat stays on the fast path.
    qc, kc, vc, gc, sc = _make()
    op(qc, kc, vc, gc, sc)
    assert len(calls) == 2
    op(qc, kc, vc, gc, sc)
    assert len(calls) == 2
    assert op._fast_call is not None


def test_invalid_calls_keep_the_checked_error(monkeypatch) -> None:
    """Bad dtype/shape raises the same error the checked path raises."""
    q, k, v, gk, state = _make()
    op = GLARecurrentFwdOp()
    _count_checked_calls(monkeypatch, op)
    op(q, k, v, gk, state)

    slow = GLARecurrentFwdOp()
    slow.set_fast_path(False)

    with pytest.raises(ValueError) as fast_dtype:
        op(q.float(), k, v, gk, state)
    with pytest.raises(ValueError) as slow_dtype:
        slow(q.float(), k, v, gk, state)
    assert str(fast_dtype.value) == str(slow_dtype.value)

    bad_k = k[:, :4].contiguous()
    with pytest.raises(ValueError) as fast_shape:
        op(q, bad_k, v, gk, state)
    with pytest.raises(ValueError) as slow_shape:
        slow(q, bad_k, v, gk, state)
    assert str(fast_shape.value) == str(slow_shape.value)

    # A failed call must not have poisoned the cache for a valid call.
    out = op(q, k, v, gk, state)
    assert out[0].shape == (q.shape[0], q.shape[1], 128)


def test_forward_into_matches_checked_path_and_allows_in_place_state() -> None:
    """Explicit buffers, including ``new_state is state``, are bit-exact."""
    q, k, v, gk, state = _make()
    op = GLARecurrentFwdOp()
    o_ref, ns_ref = op(q, k, v, gk, state)

    out = torch.empty_like(o_ref)
    new_state = torch.empty_like(ns_ref)
    got_o, got_ns = op.forward_into(q, k, v, gk, state.clone(), out=out, new_state=new_state)
    assert got_o is out and got_ns is new_state
    assert torch.equal(out, o_ref)
    assert torch.equal(new_state, ns_ref)

    inplace = state.clone()
    got_o, got_ns = op.forward_into(q, k, v, gk, inplace, new_state=inplace)
    assert got_ns is inplace
    assert torch.equal(got_o, o_ref)
    assert torch.equal(inplace, ns_ref), "in-place state disagrees with the functional state"


def test_forward_into_rejects_bad_buffers() -> None:
    """A caller-supplied buffer of the wrong shape/dtype is refused, not written."""
    q, k, v, gk, state = _make()
    op = GLARecurrentFwdOp()
    with pytest.raises(ValueError):
        op.forward_into(q, k, v, gk, state, out=torch.empty(1, 1, 128, device=q.device))
    with pytest.raises(ValueError):
        op.forward_into(
            q, k, v, gk, state,
            new_state=torch.empty_like(state, dtype=torch.float32),
        )
    with pytest.raises(ValueError):
        op.forward_into(q, k[:, :4].contiguous(), v, gk, state)
    with pytest.raises(ValueError):
        op.forward_into(q, k, v, gk, state.float())


def test_npugraph_capture_and_replay_single_and_chain() -> None:
    """A warmed fast path still captures and replays; three input sets change every value."""
    import torch_npu  # noqa: F401

    q, k, v, gk, state = _make()
    op = GLARecurrentFwdOp()
    ref_o, ref_s = op(q, k, v, gk, state)
    torch.npu.synchronize()
    assert op._fast_call is not None

    # Single op, explicit static buffers, state updated in place.
    sq, sk, sv, sgk = q.clone(), k.clone(), v.clone(), gk.clone()
    sstate = state.clone()
    sout = torch.empty_like(ref_o)

    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        for _ in range(3):
            op.forward_into(sq, sk, sv, sgk, sstate, out=sout, new_state=sstate)
    torch.npu.current_stream().wait_stream(side)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=side):
        g_o, g_s = op.forward_into(sq, sk, sv, sgk, sstate, out=sout, new_state=sstate)
    torch.npu.synchronize()
    assert g_o is sout and g_s is sstate

    worst = 0.0
    for _ in range(3):
        nq, nk, nv, ngk, nstate = _make()
        expected_o, expected_s = op(nq, nk, nv, ngk, nstate)
        torch.npu.synchronize()
        sq.copy_(nq)
        sk.copy_(nk)
        sv.copy_(nv)
        sgk.copy_(ngk)
        sstate.copy_(nstate)
        graph.replay()
        torch.npu.synchronize()
        worst = max(
            worst,
            float((sout.float() - expected_o.float()).abs().max()),
            float((sstate.float() - expected_s.float()).abs().max()),
        )
    assert worst == 0.0, f"graph replay did not follow the new inputs: max|d|={worst}"

    # K=32 chain in one graph: 32 independent layers, each updating its own state.
    layers = [
        {
            "q": q.clone(), "k": k.clone(), "v": v.clone(), "gk": gk.clone(),
            "state": state.clone(), "out": torch.empty_like(ref_o),
        }
        for _ in range(32)
    ]
    chain = torch.npu.NPUGraph()
    with torch.npu.graph(chain, stream=side):
        chain_out = [
            op.forward_into(
                layer["q"], layer["k"], layer["v"], layer["gk"], layer["state"],
                out=layer["out"], new_state=layer["state"],
            )
            for layer in layers
        ]
    torch.npu.synchronize()
    assert all(got[0] is layer["out"] and got[1] is layer["state"]
               for got, layer in zip(chain_out, layers))

    worst = 0.0
    for _ in range(3):
        expected = []
        for layer in layers:
            nq, nk, nv, ngk, nstate = _make()
            expected.append(op(nq, nk, nv, ngk, nstate))
            for key, value in (("q", nq), ("k", nk), ("v", nv), ("gk", ngk),
                               ("state", nstate)):
                layer[key].copy_(value, non_blocking=True)
        torch.npu.synchronize()
        chain.replay()
        torch.npu.synchronize()
        for layer, (expected_o, expected_s) in zip(layers, expected):
            worst = max(
                worst,
                float((layer["out"].float() - expected_o.float()).abs().max()),
                float((layer["state"].float() - expected_s.float()).abs().max()),
            )
    assert worst == 0.0, f"32-layer graph replay did not follow the new inputs: max|d|={worst}"
