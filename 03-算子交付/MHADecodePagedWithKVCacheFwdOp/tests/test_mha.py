"""Tests for multi-head attention paged decode."""

import pytest
import torch

from tests.workload_test_base import FixtureBase, TestBase
from tileops.ops import MHADecodePagedWithKVCacheFwdOp
from workloads.attention.mha import MHADecodePagedWorkload
from workloads.numerics import compare_outputs


class MHADecodePagedTest(MHADecodePagedWorkload, TestBase):
    pass


class MHADecodePagedFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, dtype, tune",
            [
                pytest.param(
                    1,
                    16,
                    1,
                    512,
                    128,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=[pytest.mark.smoke, pytest.mark.packaging(family="attention")],
                ),
                # bfloat16 dispatch: the same signature admits it and the paged
                # decode kernels are selected on dtype.
                pytest.param(
                    1,
                    16,
                    1,
                    1024,
                    128,
                    128,
                    False,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.smoke,
                ),
                pytest.param(
                    1,
                    8,
                    1,
                    1024,
                    64,
                    256,
                    False,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                ),
                pytest.param(
                    2,
                    8,
                    1,
                    1024,
                    64,
                    256,
                    False,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                ),
                pytest.param(
                    1,
                    8,
                    1,
                    512,
                    64,
                    256,
                    False,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                ),
            ],
        ),
    ]


@MHADecodePagedFixture
def test_mha_decode_paged_op(
    batch: int,
    heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    dim: int,
    page_size: int,
    is_causal: bool,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    test = MHADecodePagedTest(batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, dtype)
    op = MHADecodePagedWithKVCacheFwdOp(page_size=page_size, is_causal=is_causal)
    if tune:
        op.request_tune()
    test.check(op, *test.gen_inputs())


@pytest.mark.parametrize(
    "seqlen_q, is_causal, real_lengths",
    [
        pytest.param(1, False, [1], marks=pytest.mark.smoke),
        # Several queries; a cache shorter than the query block leaves the first ones no key.
        pytest.param(2, True, [65], marks=pytest.mark.smoke),
        pytest.param(4, True, [700, 3], marks=pytest.mark.smoke),
        pytest.param(4, False, [700, 3], marks=pytest.mark.smoke),
        pytest.param(1, False, [37], marks=pytest.mark.full),
        pytest.param(1, False, [700, 1024, 1], marks=pytest.mark.full),
    ],
)
def test_mha_decode_paged_cache_shorter_than_bound(
    seqlen_q: int, is_causal: bool, real_lengths: list
) -> None:
    """Splits, warps and query rows that see no key keep the output finite and exact.

    A cache far shorter than the static bound, or shorter than the causal queries,
    leaves them with no live score. Pool rows no request reads hold NaN.
    """
    _check_partly_filled_cache(seqlen_q, is_causal, real_lengths)


@pytest.mark.sm89
@pytest.mark.smoke
def test_mha_decode_paged_without_wgmma_drops_unread_rows() -> None:
    """SM89 has no TMA or WGMMA, so its paged decode stages the key tile the cache end cuts
    without them; the NaN rows past the cache end must not reach the output."""
    _check_partly_filled_cache(1, False, [700])


def _check_partly_filled_cache(seqlen_q: int, is_causal: bool, real_lengths: list) -> None:
    batch, heads, seqlen_kv, dim, page_size = len(real_lengths), 8, 1024, 64, 256
    test = MHADecodePagedTest(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, is_causal, torch.float16
    )
    q, k, v, _full, block_table = test.gen_inputs()
    real_seqlen_kv = torch.tensor(real_lengths, dtype=torch.int32, device=q.device)
    pos = torch.arange(block_table.shape[1] * page_size, device=q.device)
    rows = block_table[:, pos // page_size] * page_size + pos % page_size
    read = torch.zeros(seqlen_kv, dtype=torch.bool, device=q.device)
    read[rows[pos < real_seqlen_kv[:, None]]] = True
    k[~read] = float("nan")
    v[~read] = float("nan")

    op = MHADecodePagedWithKVCacheFwdOp(page_size=page_size, is_causal=is_causal)
    output = op(q, k, v, real_seqlen_kv, block_table)

    assert torch.isfinite(output).all(), "output is not finite for a partly filled cache"
    compare_outputs(
        output, test.ref_program(q, k, v, real_seqlen_kv, block_table), test.verification(q)
    )


@pytest.mark.smoke
def test_mha_decode_paged_table_width_is_independent_of_pool() -> None:
    test = MHADecodePagedTest(2, 8, 1, 1024, 64, 256, False, torch.float16)
    q, k, v, lengths, table = test.gen_inputs()
    lengths.fill_(512)
    op = MHADecodePagedWithKVCacheFwdOp(page_size=256)
    for width in (2, 4):
        block_table = table[:, :width].contiguous()
        output = op(q, k, v, lengths, block_table)
        compare_outputs(
            output, test.ref_program(q, k, v, lengths, block_table), test.verification(q)
        )


# ---------------------------------------------------------------------------
# G=2 (adjacent two-head) edge coverage.  The manifest only exercises the
# fp16/non-causal/full-page/all-live path; these pin the four blind spots.
# ---------------------------------------------------------------------------

def _g2_edge_case(lens, *, causal=False, dtype=torch.float16, nan_unread=False):
    batch, heads, seqlen_kv, dim, page_size = 4, 32, 256, 64, 128
    test = MHADecodePagedTest(
        batch, heads, 1, seqlen_kv, dim, page_size, causal, dtype
    )
    q, k, v, _full, block_table = test.gen_inputs()
    real_seqlen_kv = torch.tensor(lens, dtype=torch.int32, device=q.device)
    if nan_unread:
        pos = torch.arange(block_table.shape[1] * page_size, device=q.device)
        rows = block_table[:, pos // page_size] * page_size + pos % page_size
        read = torch.zeros(seqlen_kv, dtype=torch.bool, device=q.device)
        read[rows[pos < real_seqlen_kv[:, None]]] = True
        k[~read] = float("nan")
        v[~read] = float("nan")
    op = MHADecodePagedWithKVCacheFwdOp(page_size=page_size, is_causal=causal)
    return test, q, k, v, real_seqlen_kv, block_table, op


@pytest.mark.smoke
def test_mha_g2_tail_and_full_pages() -> None:
    """G=2 with full pages, a valid<64 tail, and a one-row page in one launch."""
    test, q, k, v, lens, table, op = _g2_edge_case([131, 63, 195, 1])
    output = op(q, k, v, lens, table)
    compare_outputs(output, test.ref_program(q, k, v, lens, table), test.verification(q))


@pytest.mark.smoke
def test_mha_g2_causal_empty_rows() -> None:
    """G=2 causal: the first two queries and the zero-length request are exactly 0."""
    test, q, k, v, lens, table, op = _g2_edge_case([2, 0], causal=True)
    batch, seqlen_q, heads, dim = 2, 4, 16, 64
    # The workload's cosine check is undefined for an all-zero request row; the
    # zero-request assertion below is stricter for this case.
    test2 = MHADecodePagedTest(batch, heads, seqlen_q, 128, dim, 128, True, torch.float16)
    q, k, v, _full, table = test2.gen_inputs()
    lens = torch.tensor([2, 0], dtype=torch.int32, device=q.device)
    op = MHADecodePagedWithKVCacheFwdOp(page_size=128, is_causal=True)
    output = op(q, k, v, lens, table)
    ref = test2.ref_program(q, k, v, lens, table)
    assert torch.isfinite(output).all()
    assert output[1].abs().max() == 0
    assert output[0, 0].abs().max() == 0
    assert output[0, 1].abs().max() == 0
    torch.testing.assert_close(output[0, 2:], ref[0, 2:], atol=1e-3, rtol=1e-3)


@pytest.mark.smoke
def test_mha_g2_bfloat16_tail_causal() -> None:
    """G=2 bf16 with non-full pages and causal masking."""
    test, q, k, v, lens, table, op = _g2_edge_case(
        [131, 63, 195, 1], causal=True, dtype=torch.bfloat16
    )
    output = op(q, k, v, lens, table)
    compare_outputs(output, test.ref_program(q, k, v, lens, table), test.verification(q))


@pytest.mark.smoke
def test_mha_g2_nan_unread_rows() -> None:
    """G=2 must stay finite when unread pool rows (and unused pages) hold NaN."""
    test, q, k, v, lens, table, op = _g2_edge_case(
        [131, 63, 195, 1], nan_unread=True
    )
    output = op(q, k, v, lens, table)
    assert torch.isfinite(output).all(), "G=2 output is not finite with NaN unread rows"
    compare_outputs(output, test.ref_program(q, k, v, lens, table), test.verification(q))


# ---------------------------------------------------------------------------
# P0-1 regression: the split prefetch must compare an ABSOLUTE page index
# against last_page, never the relative loop index.  A relative comparison
# reads one past the request's table on the final split.
# ---------------------------------------------------------------------------

@pytest.mark.smoke
def test_mha_split_poisoned_table_tail() -> None:
    """A short request with an invalid table tail must never read the tail."""
    batch, heads, seqlen_q, seqlen_kv, dim, page_size = 2, 8, 1, 1024, 64, 256
    test = MHADecodePagedTest(
        batch, heads, seqlen_q, seqlen_kv, dim, page_size, False, torch.float16
    )
    q, k, v, _full, table = test.gen_inputs()
    lens = torch.tensor([512, 512], dtype=torch.int32, device=q.device)
    table = table.clone()
    table[:, 2:] = 10**6  # beyond the pool; the kernel must not read it
    op = MHADecodePagedWithKVCacheFwdOp(page_size=page_size)
    output = op(q, k, v, lens, table)
    assert torch.isfinite(output).all()
    compare_outputs(output, test.ref_program(q, k, v, lens, table), test.verification(q))


@pytest.mark.smoke
def test_mha_g2_subpage_page256() -> None:
    """G=2 stages a 256-row page as two 128-row sub-pages (B=16,H=32,works_g2=256)."""
    test = MHADecodePagedTest(16, 32, 1, 2048, 64, 256, False, torch.float16)
    q, k, v, _full, table = test.gen_inputs()
    lens = torch.tensor(
        [2048, 1024, 513, 1, 2000, 777, 128, 129,
         255, 256, 257, 511, 512, 1023, 1025, 1500],
        dtype=torch.int32, device=q.device,
    )
    op = MHADecodePagedWithKVCacheFwdOp(page_size=256)
    output = op(q, k, v, lens, table)
    compare_outputs(output, test.ref_program(q, k, v, lens, table), test.verification(q))
