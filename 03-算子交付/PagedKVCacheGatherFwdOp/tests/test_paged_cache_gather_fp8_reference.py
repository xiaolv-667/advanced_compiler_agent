"""FP8 paged gather: a CPU-side reference compared with the Ascend kernel.

``workloads/attention/paged_cache_gather.py`` resolves the gathered rows with one advanced
index over the whole page pool (``cache.flatten(0, 1)[slots]``). The NPU refuses that single
index call for FP8 -- ``AclNN_Parameter_Error: not implemented for DT_FLOAT8_E4M3FN`` -- so the
two FP8 manifest workloads of ``PagedKVCacheGatherFwdOp`` had no reference that could run
beside the kernel, and stayed uncovered even though the kernel itself serves them.

This test closes that gap without touching the shared workload. It replays the workload's
reference program over **CPU** tensors (CPU torch does support advanced indexing of
``float8_e4m3fn``), moves the result to the device, and compares it with what the Ascend
kernel wrote into ``dst``. The tolerance is the workload's own declaration
(``PagedKVCacheGatherWorkload.verification`` -> ``atol=0, rtol=0``, bit exact); it is read from
the workload rather than restated here, so it cannot drift from the manifest contract.

The serving implementation is asserted as well: a bit-exact comparison only means something
when the numbers under it really came from the Ascend kernel.
"""

import math

import pytest
import torch

from tileops.kernels.attention.paged_cache_gather import (
    PagedKVCacheGatherCall as GatherCallSpec,
)
from tileops.kernels.ascend.attention.paged_cache_gather import (  # noqa: F401 - registers
    AscendPagedKVCacheGatherKernel,
)
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from tileops.ops import PagedKVCacheGatherFwdOp
from workloads.attention.paged_cache_gather import (
    PagedKVCacheGatherCall as GatherManifestWorkload,
)
from workloads.device import run_device, run_device_available

OP = "PagedKVCacheGatherFwdOp"


def _fp8_cases() -> list:
    """The manifest workloads whose cache is FP8, with the case ids the manifest gives them."""
    plan = entry_plan(OP, load_manifest()[OP], load_adts(), resolve=False)
    cases = [
        instantiate(plan, row, dtype)
        for row in load_workloads(OP)
        for dtype in row["dtype_cases"]
    ]
    return [case for case in cases if case.indices["KV"] == "float8_e4m3fn"]


FP8_CASES = _fp8_cases()


def _cpu_reference(dst, cache, block_table, cu_seq_lens, seq_starts, scale):
    """``PagedKVCacheGatherWorkload.ref_program``, replayed on CPU tensors.

    Copied deliberately: ``workloads/**`` is shared and must not change, and the NPU cannot run
    the FP8 advanced index the original performs. Every arithmetic step is the original's --
    slots from the block table, one flat advanced index, one FP32 dequantization multiply, one
    rounding to the destination dtype -- so this is the workload's own reference, not a
    substitute one.
    """
    offsets = cu_seq_lens.tolist()
    starts = seq_starts.tolist() if seq_starts is not None else [0] * (len(offsets) - 1)
    slots = []
    for b, (begin, end) in enumerate(zip(offsets, offsets[1:], strict=False)):
        positions = torch.arange(starts[b], starts[b] + end - begin)
        slots.append(
            block_table[b, positions // cache.shape[1]].long() * cache.shape[1]
            + positions % cache.shape[1]
        )
    if dst.numel() == 0:
        return torch.empty_like(dst)
    rows = cache.flatten(0, 1)[torch.cat(slots)]
    if scale is not None:
        rows = rows.float() * scale
    return rows.to(dst.dtype)


@pytest.mark.smoke
@pytest.mark.parametrize("case", FP8_CASES, ids=lambda case: case.case_id)
def test_fp8_gather_matches_cpu_reference(case):
    """The Ascend kernel's gathered rows equal the workload reference computed on the CPU."""
    if torch.device(run_device()).type != "npu" or not run_device_available():
        pytest.skip("requires an Ascend NPU and --tileops-device=npu")
    workload = GatherManifestWorkload(case)
    dst, cache, block_table, cu_seq_lens, seq_starts, scale = workload.gen_inputs()

    # The manifest's own numerical policy: Exact(rtol=0, atol=0), read, never restated.
    evidence = workload.verification(dst, cache, block_table, cu_seq_lens, seq_starts, scale)
    tolerance = evidence.tolerance({})
    assert (tolerance["rtol"], tolerance["atol"]) == (0.0, 0.0), (
        "the workload must stay bit exact; this test never widens it"
    )

    # The reference runs where the FP8 advanced index exists; only its result crosses over.
    reference = _cpu_reference(
        torch.empty_like(dst, device="cpu"),
        cache.cpu(),
        block_table.cpu(),
        cu_seq_lens.cpu(),
        seq_starts.cpu() if seq_starts is not None else None,
        scale.cpu() if scale is not None else None,
    ).to(dst.device)

    op = PagedKVCacheGatherFwdOp(out_dtype=None if dst.dtype == cache.dtype else dst.dtype)
    call = GatherCallSpec(
        batch=block_table.shape[0],
        num_pages=cache.shape[0],
        page_size=cache.shape[1],
        table_width=block_table.shape[1],
        row_width=math.prod(dst.shape[1:]),
        dtype=cache.dtype,
        out_dtype=dst.dtype,
        has_starts=seq_starts is not None,
        device=dst.device,
    )
    served_by_ascend = int(op.key_for("paged_cache_gather", call) == "ascend")

    op(dst, cache, block_table, cu_seq_lens, seq_starts, scale)
    torch.accelerator.synchronize()

    measured = float((dst.float() - reference.float()).abs().max().item())
    torch.testing.assert_close(dst, reference, rtol=tolerance["rtol"], atol=tolerance["atol"])
    assert torch.equal(dst, reference), f"{case.case_id}: not bit exact, max|d| = {measured}"
    assert measured == 0.0, f"{case.case_id}: max|d| = {measured}, expected bitwise"
    assert served_by_ascend == 1, f"{case.case_id}: served_by_ascend = {served_by_ascend}"
    print(
        f"\n{case.case_id}: max|d| = {measured}, bit_exact = True, "
        f"served_by_ascend = {served_by_ascend}"
    )
