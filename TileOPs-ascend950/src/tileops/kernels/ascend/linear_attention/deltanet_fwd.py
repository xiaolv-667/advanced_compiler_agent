"""DeltaNetFwdOp -- NPU kernel wrapper (three Kernel classes; Stage 3 replaces the kernels).

Inference forward for the ungated delta rule, on ``[B, T, H, D]`` layout: one call
covers equal-length prefill, packed-varlen prefill and single-token decode, with an
optional caller-owned FP32 state and optional in-kernel Q/K L2 normalization.

Ported from the GPU kernel modules
``{gpu_repo_root}/src/tileops/kernels/linear_attention/deltanet/`` plus the shared
linear-attention modules they call (``delta_decode.py``, ``chunk_prefill.py``,
``chunk_plan.py``, ``gdn/prefill_forward.py``, ``gdn/prefill_prepare.py``,
``kda/chunk_programs.py``).  The GPU op's ``kernel_types`` roster declares three
maintained regions and all three are kept here:

===============================  ==================================================
kernel key                       program
===============================  ==================================================
``deltanet_dense_decode``        ``DeltaNetDenseDecodeFwdKernel`` -- one token per
                                 sequence, the shared gated/ungated decode program
                                 built with its gate left out
``deltanet_dense_prefill``       ``DeltaNetDensePrefillFwdKernel`` -- the partitioned
                                 prefill: a block solve, per-partition state, a
                                 partition scan and the output pass (the GPU SM90
                                 form; ``dim == 128`` crosses to the GDN programs)
``deltanet_chunk_prefill``       ``DeltaNetChunkPrefillFwdKernel`` -- the chunked
                                 prefill on the KDA chunk programs (the GPU SM89
                                 form), planned against the shared-memory budget
===============================  ==================================================

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The 11 ``@tilelang.jit`` builders these regions run are extracted from the GPU
    repo by ``extract_tl_kernel.py`` into ``_gpu_kernels.py`` (one output file,
    shared by all per-kernel migration prompts for this op), together with the
    non-``jit`` helpers their bodies call (``GroupTiling``, ``step_size``,
    ``inverse_program``, the CUDA warp facts).  They are the GPU (CUDA-target)
    implementations and the reference the NPU kernel component rewrites for the
    ascend target.  K1-K4 and K11 adaptations (decorator, grid/sync semantics,
    ``threads`` removal, boundary-mask strategy) belong to that component.

  **Part B -- Kernel classes + their dispatch** (ported):
    K5: ``supported_archs = None`` on all three classes (the GPU pinned CUDA SM
        ints: decode ``[80, 89, 90]``, dense prefill ``[90]``, chunk prefill
        ``[89]``).  The CUDA launch-shape knobs (``threads``, ``lane_group``) are
        gone with them (K3/K9).
    K6: device queries go through :func:`tileops.device.get_device_backend`:
        ``get_sm_count`` -> the device's vector-core count, ``get_sm_version`` is
        not imported, and the chunk plan's shared-memory budget comes from
        :func:`tileops.utils.tiling.device_smem_budget` (the platform budget)
        instead of a CUDA ``shared_memory_per_block_optin`` read.  The CUDA-arch
        branches of the plan (SM89 value tiles, SM90 1 KiB alignment) do not fire,
        because ascend has no SM number.
    K7: no ``torch.library.custom_op`` wrapper -- the ascend ports call the
        TileLang factory directly (as ``tileops/kernels/attention/gqa_dense.py``
        does).  The three region classes share ``_DeltaNetKernelBase``, which
        carries ``supported_archs = None`` (K5) and ``ascend_mode =
        "Developer"`` -- the SIMD programming mode the integrated sources
        declare (``T.SimtVF``).
    K8: ``autotune_configs`` / ``tune`` / ``request_tune`` are gone -- heuristic
        ``default_config`` only, ``init_config(config)`` takes no ``tune``.  The
        GPU ``CallSpec`` selection hooks (``refusal`` / ``entry_for``) are kept as
        module-level predicates (the NPU ``Kernel`` base has no roster
        resolution), so the op still picks a region from the call rather than from
        the input tensors only.
    K9: ``threads`` (and the decode program's ``lane_group``) removed from the
        factory calls.

Until the NPU kernel component rewrites the extracted factories for the ascend
target, the imported functions are still the CUDA-target ones; the decode build
then raises ``TypeError`` because its GPU factory still requires ``threads`` /
``lane_group``, which is reported as the pending rewrite.  The structure (region
selection, config selection, cache, dispatch) is ported so it is ready once the
kernels are rewritten.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, ClassVar, Dict, Optional, Tuple

import torch
import torch_npu  # noqa: F401 -- registers torch.npu

from tileops.backend import register_kernel_type
from tileops.backend.dispatch import device_facts_of
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.call_spec import DeltaNetCall, DeltaNetFwdInterface

# ---------------------------------------------------------------------------
# Kernel source: the Stage 4 tuned builders, copied verbatim into the
# ``deltanet_fwd_kernel`` package beside this wrapper.
# ---------------------------------------------------------------------------
from .deltanet_fwd_kernel import (
    _build_fused_chunk_gdr_fwd_kernel,
    _build_partition_states_kernel,
    _build_prefill_fwd_kernel,
    _build_prepare_h_kernel,
    _partition_scan_kernel,
    _prefill_blocksolve_A_bthd_tl,
    chunk_prepare_program,
    chunk_scan_program,
    delta_decode_tl,
)

__all__ = [
    "AscendDeltaNetChunkPrefillFwdKernel",
    "AscendDeltaNetDenseDecodeFwdKernel",
    "AscendDeltaNetDensePrefillFwdKernel",
]

# The chunk length the chunked prefill programs are built with (GPU
# ``tileops.kernels.linear_attention.chunk_plan.CHUNK_SIZE``).
CHUNK_SIZE = 64

# Rows one warp-level MMA takes (GPU ``tileops.kernels.constants.WARP_MMA_ROWS``).
# Only the value-major state branch of ``fused_gdr_fwd`` reads it, which an ungated
# DeltaNet call never takes; kept so the ported driver stays complete.
WARP_MMA_ROWS = 16


# ---------------------------------------------------------------------------
# Device helpers (K6: every device query goes through the device backend)
# ---------------------------------------------------------------------------


# The device type this overlay serves; the delivery repo's Kernel base filters the
# in-tree CUDA implementations out on it.
_DEVICE_TYPE = "npu"

# Ascend UB capacity per AI core (192 KiB, the platform constant the task's
# ``device_smem_budget`` resolves to).  The delivery repo registers no NPU device
# facts, so the chunk plan falls back to this documented capacity.
_UB_BYTES = 192 * 1024


def _device() -> str:
    """The device backend's tensor-placement name."""
    return _DEVICE_TYPE


def _device_of(device_index: Optional[int]) -> torch.device:
    """The backend's device, pinned to *device_index* when the build names one."""
    return (
        torch.device(_DEVICE_TYPE, device_index)
        if device_index is not None
        else torch.device(_DEVICE_TYPE)
    )


def _device_index(device_index: Optional[int]) -> int:
    """*device_index*, or the current device's index when the build names none."""
    return torch.npu.current_device() if device_index is None else int(device_index)


def _core_count(device_index: Optional[int] = None) -> int:
    """Vector cores the device runs a launch over.

    K6: the GPU read ``tileops.utils.get_sm_count`` (CUDA streaming processors).
    The delivery repo reports no NPU device facts through the backend registry, so
    this reads ``torch.npu.get_device_properties`` directly (the analogue of the
    SM count for the launch-shape heuristics below).
    """
    index = _device_index(device_index)
    facts = device_facts_of(torch.device(_DEVICE_TYPE, index))
    if facts.sm_count > 0:
        return int(facts.sm_count)
    props = torch.npu.get_device_properties(index)
    count = getattr(props, "vector_core_num", None) or getattr(props, "cube_core_num", None)
    if not count:
        raise ValueError("the device reports no vector_core_num/cube_core_num")
    return int(count)


def _smem_budget(device_index: Optional[int] = None) -> int:
    """Shared-memory budget one block may take, from the platform (K6)."""
    index = _device_index(device_index)
    facts = device_facts_of(torch.device(_DEVICE_TYPE, index))
    return int(facts.smem_budget) if facts.smem_budget > 0 else _UB_BYTES


def _require_device_tensors(owner: str, **named: torch.Tensor) -> None:
    """Raise unless every named tensor already lives on the device backend (O1)."""
    for name, tensor in named.items():
        if tensor is not None and tensor.device.type != _DEVICE_TYPE:
            raise ValueError(
                f"{owner} runs on {_DEVICE_TYPE}; got {name} on {tensor.device}"
            )


# ---------------------------------------------------------------------------
# Call records (the GPU `CallSpec` fields the kernels read; NPU-local)
# ---------------------------------------------------------------------------
# ``DeltaNetCall`` is the delivery repo's call spec (imported above): the op
# builds it and hands it to ``kernel_for``.  Only ``GDNChunkCall`` below is local,
# because the chunk driver is internal to this wrapper.


@dataclasses.dataclass(frozen=True)
class GDNChunkCall:
    """The gated-delta-rule call record the ported chunk programs are driven with.

    DeltaNet passes a zero gate, so the gate fields are fixed at their ungated
    values.  ``arch`` / ``sm_count`` / ``smem_budget`` are the GPU ``GDNCall``'s
    device facts; here they read the ascend device (K6) instead of CUDA.
    """

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    value_heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: Optional[torch.dtype] = None
    scale: float = 0.0
    has_initial_state: bool = False
    varlen: bool = False
    state_v_first: bool = False
    l2norm: bool = False
    gate_in_kernel: bool = False
    beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    num_sequences: int = 0
    device_index: Optional[int] = None

    @property
    def arch(self) -> Optional[int]:
        """No CUDA SM on the ascend backend: the arch-specific plan branches are off."""
        return None

    @property
    def sm_count(self) -> int:
        """Vector cores the launch aims to fill (K6)."""
        return _core_count(self.device_index)

    @property
    def smem_budget(self) -> int:
        """Shared-memory budget one block may take, from the platform (K6)."""
        return _smem_budget(self.device_index)


# ---------------------------------------------------------------------------
# Region predicates (the GPU `Kernel.refusal` classmethods, kept as functions)
# ---------------------------------------------------------------------------


def head_count_refusal(*counts: int) -> Optional[str]:
    """Why no in-tree linear-attention kernel serves these head counts, or ``None``.

    Every model that runs a gated delta rule, a delta rule or GLA splits its state
    into an even number of heads, or into a single one, so an odd count above one
    is declined rather than tuned for.
    """
    for count in counts:
        if count != 1 and count % 2:
            return f"requires an even head count or a single head, got {count}"
    return None


def decode_refusal(call: DeltaNetCall) -> Optional[str]:
    """Why the decode program does not serve *call*, or ``None`` when it does.

    One 16-bit token over a 64- or 128-wide square float32 state.
    """
    heads = head_count_refusal(call.heads)
    if heads is not None:
        return heads
    unsupported = [
        name
        for name, present in (
            ("packed varlen", call.varlen),
            ("T other than 1", call.seq_len != 1),
            (
                "K and V other than matching 64 or 128",
                call.dim_k != call.dim_v or call.dim_k not in (64, 128),
            ),
            (
                "dtype other than float16 or bfloat16",
                call.dtype not in (torch.float16, torch.bfloat16),
            ),
        )
        if present
    ]
    return "does not support " + ", ".join(unsupported) if unsupported else None


def prefill_refusal(call: DeltaNetCall) -> Optional[str]:
    """Why the partitioned prefill program does not serve *call*, or ``None``.

    The pipeline runs chunks of 64 tokens over a square 16-bit state, equal-length
    or packed, with a row that is not a whole chunk, and with the Q/K L2
    normalization taken in kernel.
    """
    heads = head_count_refusal(call.heads)
    if heads is not None:
        return heads
    unsupported = [
        name
        for name, present in (
            ("a single token outside a packed call", call.seq_len == 1 and not call.varlen),
            (
                "K/V dimensions other than matching 64 or 128",
                call.dim_k != call.dim_v or call.dim_k not in (64, 128),
            ),
            (
                "dtype other than float16 or bfloat16",
                call.dtype not in (torch.float16, torch.bfloat16),
            ),
        )
        if present
    ]
    return "does not support " + ", ".join(unsupported) if unsupported else None


# ---------------------------------------------------------------------------
# Chunked prefill: plan + programs (GPU linear_attention/chunk_prefill.py,
# chunk_plan.py -- the ungated paths only; the gated GDN/KDA branches and the
# channel-gate split scan belong to ops that are not migrated)
# ---------------------------------------------------------------------------


def packed_offsets(batch, seq_len, cu_seqlens, device):
    """The per-sequence token offsets: the caller's, or one row per batch entry."""
    if cu_seqlens is not None:
        return cu_seqlens
    return torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int64, device=device)


def scan_value_tile(value_tile, arch, *, total, num_seqs, value_heads, dim):
    """Narrow the scan's value tile on the CUDA arch the GPU favored it on.

    Verbatim from the GPU ``chunk_plan.py``: both branches are SM89 facts, so on
    ascend (``arch is None``) the plan's own value tile stands (K6).
    """
    minimum_tokens = 4096
    sparse_heads = 8
    medium_heads = 16
    medium_tokens = 16384
    narrow_value_tile = 16
    long_tokens = 65536
    long_value_tile = 32
    if (
        num_seqs == 1
        and total >= minimum_tokens
        and (
            value_heads <= sparse_heads or (value_heads <= medium_heads and total <= medium_tokens)
        )
        and dim == 128
        and arch == 89
    ):
        return min(value_tile, narrow_value_tile)
    if (
        arch == 89
        and dim == 128
        and num_seqs == 1
        and value_heads == medium_heads
        and medium_tokens < total <= long_tokens
    ):
        return min(value_tile, long_value_tile)
    return value_tile


def _prepare_bytes(dim, element, sequences, lean):
    tiles = 4 * CHUNK_SIZE * dim * element + 4 * CHUNK_SIZE * dim + 4 * CHUNK_SIZE
    inverse = 2 * CHUNK_SIZE * CHUNK_SIZE * element
    if lean:
        inverse = max(0, inverse - CHUNK_SIZE * dim * element)
    return tiles + inverse + _align_up(4 * (sequences + 1), 16)


def _scan_bytes(dim, value_tile, element, sequences):
    tiles = dim * value_tile + 3 * CHUNK_SIZE * dim + CHUNK_SIZE * (CHUNK_SIZE + value_tile)
    return tiles * element + _align_up(4 * (sequences + 1), 16)


def _align_up(value: int, alignment: int) -> int:
    """Round *value* up to a multiple of *alignment* (GPU ``tileops.kernels.tiling``)."""
    return ((value + alignment - 1) // alignment) * alignment


def _plan(dim, element, sequences, budget, arch):
    """The lean/tile shape the chunk programs fit, or ``None`` when they do not.

    K6: *budget* is the platform shared-memory budget and *arch* is ``None`` on
    ascend, so the SM90 1 KiB-alignment branch of the GPU plan is not applied.
    """

    def fits(size):
        return (_align_up(size, 1024) if arch == 90 else size) <= budget

    lean = not fits(_prepare_bytes(dim, element, sequences, lean=False))
    if lean and not fits(_prepare_bytes(dim, element, sequences, lean=True)):
        return None
    for value_tile in (dim, dim // 2):
        if fits(_scan_bytes(dim, value_tile, element, sequences)):
            return lean, value_tile
    return None


def chunk_plan(call: GDNChunkCall):
    """The plan the chunk programs run *call* in, or ``None`` when it does not fit."""
    return _plan(call.dim_k, call.dtype.itemsize, call.num_sequences, call.smem_budget, call.arch)


def chunk_refusal(call: GDNChunkCall) -> Optional[str]:
    """Why the chunked prefill programs do not serve *call*, or ``None``."""
    if chunk_plan(call) is None:
        return (
            f"needs more than {call.smem_budget} bytes of shared memory for "
            f"{call.num_sequences} sequences"
        )
    return None


def chunk_prefill_refusal(call: DeltaNetCall) -> Optional[str]:
    """Why the chunked prefill region does not serve *call*, or ``None``.

    Same call limits as the partitioned program, then the plan's budget check.
    """
    return prefill_refusal(call) or chunk_refusal(_chunk_call(call))


def _chunk_call(call: DeltaNetCall) -> GDNChunkCall:
    """The chunk driver's call record for an ungated DeltaNet call (GPU ``gated_call``)."""
    return GDNChunkCall(
        batch=call.batch,
        seq_len=call.seq_len,
        heads=call.heads,
        value_heads=call.heads,
        dim_k=call.dim_k,
        dim_v=call.dim_v,
        dtype=call.dtype,
        scale=call.scale,
        l2norm=call.l2norm,
        varlen=call.varlen,
        has_initial_state=call.has_initial_state,
        num_sequences=call.num_sequences,
        device_index=call.device.index,
    )


def prepare_gate(call: GDNChunkCall, inputs, offsets):
    """The gate the chunk programs read; an ungated call passes a zero head gate.

    The GPU driver also built a channel gate and a kernel-computed head gate for
    the gated ops (GDN / KDA); DeltaNet is ungated, so only that branch is kept.
    """
    beta = inputs[4]
    total = call.batch * call.seq_len
    return torch.empty((1, total, call.value_heads), dtype=torch.float32, device=beta.device)


def build_programs(call: GDNChunkCall, num_sequences):
    """The chunk-local prepare program and the state-walking scan program."""
    total = call.batch * call.seq_len
    plan = _plan(call.dim_k, call.dtype.itemsize, num_sequences, call.smem_budget, call.arch)
    if plan is None:
        raise ValueError(f"{num_sequences} sequences need more shared memory than the device has")
    lean, value_tile = plan
    value_tile = scan_value_tile(
        value_tile,
        call.arch,
        total=total,
        num_seqs=num_sequences,
        value_heads=call.value_heads,
        dim=call.dim_k,
    )
    dtype = str(call.dtype).removeprefix("torch.")
    prepare = chunk_prepare_program(
        call.heads,
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        call.scale,
        call.l2norm,
        total,
        num_sequences,
        lean=lean,
        gate_mode="none",
        beta_sigmoid=call.beta_sigmoid,
        allow_neg_eigval=call.allow_neg_eigval,
    )
    scan = chunk_scan_program(
        call.value_heads,
        call.dim_k,
        call.dim_v,
        CHUNK_SIZE,
        dtype,
        total,
        num_sequences,
        value_tile=value_tile,
        state_v_first=call.state_v_first,
    )
    return prepare, scan


def prepare_inputs(call: GDNChunkCall, tensors, *, program):
    """Run the chunk-local prepare program, forming the chunk inverse first."""
    q, k, v, gate, beta, offsets = tensors
    inverse, _ = prefill_blocksolve_A_bthd(
        k,
        gate,
        beta,
        offsets,
        CHUNK_SIZE,
        use_gate=False,
        l2norm=call.l2norm,
        beta_sigmoid=call.beta_sigmoid,
        allow_neg_eigval=call.allow_neg_eigval,
    )
    return program(q, k, v, gate, beta, offsets, inverse)


def run_chunk_prefill(call: GDNChunkCall, inputs):
    """The chunked prefill driver: prepare each chunk, then walk the chunk states.

    Args:
        call: The call record the programs are planned and built for.
        inputs: ``(q, k, v, gate, beta, initial_state, cu_seqlens, a_log, dt_bias)``
            -- the gated slots are ``None`` for an ungated call.

    Returns:
        ``(o, final_state)``: ``o`` like ``v``, and the FP32 state of every sequence.
    """
    q, k, v, _, beta, state, offsets, _, _ = inputs
    total = call.batch * call.seq_len
    offsets = packed_offsets(call.batch, call.seq_len, offsets, q.device)
    num_sequences = offsets.numel() - 1
    q, k, v, beta = (tensor.reshape(1, total, *tensor.shape[2:]) for tensor in (q, k, v, beta))
    gate = prepare_gate(call, inputs, offsets)
    if state is None:
        state = torch.zeros(
            num_sequences,
            call.value_heads,
            call.dim_k,
            call.dim_v,
            dtype=torch.float32,
            device=q.device,
        )
    prepare, scan = build_programs(call, num_sequences)
    prepared = prepare_inputs(call, (q, k, v, gate, beta, offsets), program=prepare)
    output, final_state = scan(*prepared, state, offsets)
    return output.reshape(call.batch, call.seq_len, call.value_heads, call.dim_v), final_state


# ---------------------------------------------------------------------------
# Dense prefill stages (GPU deltanet/{prefill_prepare,prefill_forward,
# partition_scan}.py and the GDN programs its 128-wide state crosses to)
# ---------------------------------------------------------------------------


def prefill_blocksolve_A_bthd(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    use_gate: bool = True,
    l2norm: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    uniform_seq_len: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The per-chunk triangular inverse the delta rule contracts against.

    Returns:
        New ``(1, total_tokens, head, chunk_size)`` inverse in *k*'s dtype, and, where
        *l2norm* holds, the float32 ``(1, total_tokens, key_head)`` reciprocal norms;
        otherwise a one-token tensor none of the later passes reads.
    """
    _, total_tokens, key_head, dim_k = k.shape
    head = g.shape[-1]
    A = torch.empty(1, total_tokens, head, chunk_size, dtype=k.dtype, device=k.device)
    k_rnorm = torch.empty(
        1, total_tokens if l2norm else 1, key_head, dtype=torch.float32, device=k.device
    )
    kernel = _prefill_blocksolve_A_bthd_tl(
        total_tokens,
        cu_seqlens.shape[0] - 1,
        head,
        key_head,
        chunk_size,
        dim_k,
        str(k.dtype).split(".")[-1],
        str(cu_seqlens.dtype).split(".")[-1],
        use_gate,
        l2norm,
        beta_sigmoid,
        allow_neg_eigval,
        uniform_seq_len,
    )
    kernel(k, g, beta, cu_seqlens, A, k_rnorm)
    return A, k_rnorm


def deltanet_partition_states(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    offsets: torch.Tensor,
    replay: torch.Tensor,
    k_rnorm: Optional[torch.Tensor] = None,
    l2norm: bool = False,
    num_stages: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Each partition's state from a zero start, and the transition it applies.

    Returns:
        ``H`` and ``M``, each ``[num_partitions, heads, 64, 64]`` in the activation dtype.
    """
    _, num_tokens, heads, dim = k.shape
    num_partitions = offsets.shape[0] - 1
    ht = torch.empty((num_partitions, heads, dim, dim), dtype=k.dtype, device=k.device)
    mt = torch.empty_like(ht)
    if k_rnorm is None:
        k_rnorm = torch.empty((1, 1, heads), dtype=torch.float32, device=k.device)
    kernel = _build_partition_states_kernel(
        heads, dim, str(k.dtype).removeprefix("torch."), l2norm, num_stages
    )
    kernel(k, v, a, beta, k_rnorm, offsets, replay, ht, mt)
    return ht, mt


def deltanet_prefill_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    partitions: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    k_rnorm: Optional[torch.Tensor] = None,
    l2norm: bool = False,
    num_stages: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packed ungated DeltaNet prefill output and final state.

    ``partitions`` is ``(offsets, sequence_of, first_of, partition_h, partition_m)``
    where a partition reaches its starting state through every earlier partition of
    its sequence; without it the call walks each sequence whole.
    """
    _, _, heads, dim = k.shape
    num_sequences = cu_seqlens.shape[0] - 1
    is_cp = partitions is not None
    if num_stages is None:
        num_stages = 3 if dim == 64 else 2
    if is_cp:
        rows, sequence_of, first_of, partition_h, partition_m = partitions
    else:
        rows, sequence_of, first_of = cu_seqlens, cu_seqlens[:-1], cu_seqlens
        # The unpartitioned build never reads these; their extent binds the row count.
        partition_h = partition_m = torch.empty(
            (num_sequences, heads, dim, dim), dtype=k.dtype, device=k.device
        )
    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (num_sequences, heads, dim, dim), dtype=torch.float32, device=k.device
        )
    final_state = torch.empty(
        (num_sequences, heads, dim, dim), dtype=torch.float32, device=k.device
    )
    o = torch.empty_like(v)
    if k_rnorm is None:
        k_rnorm = torch.empty((1, 1, heads), dtype=torch.float32, device=k.device)
    kernel = _build_prefill_fwd_kernel(
        heads,
        dim,
        float(scale),
        str(q.dtype).removeprefix("torch."),
        str(initial_state.dtype).removeprefix("torch."),
        str(rows.dtype).removeprefix("torch."),
        use_initial_state,
        is_cp,
        l2norm,
        num_stages,
    )
    kernel(
        q,
        k,
        v,
        a,
        beta,
        k_rnorm,
        initial_state,
        partition_h,
        partition_m,
        rows,
        sequence_of,
        cu_seqlens,
        first_of,
        o,
        final_state,
    )
    return o, final_state


def partition_scan(
    initial_state: Optional[torch.Tensor],
    partition_h: torch.Tensor,
    partition_m: torch.Tensor,
    first_partition: torch.Tensor,
    block_dv: int = 16,
    num_stages: int = 2,
) -> torch.Tensor:
    """Each partition's starting state from every earlier partition's state and transition.

    Returns:
        ``[num_partitions, heads, dim, dim]`` starting state of every partition, in
        the dtype of ``initial_state`` or float32 without one.
    """
    num_partitions, heads, dim, _ = partition_h.shape
    num_sequences = first_partition.shape[0] - 1
    has_initial_state = initial_state is not None
    state_dtype = initial_state.dtype if has_initial_state else torch.float32
    if initial_state is None:
        # The build that starts from zero never reads it; one sequence's worth keeps the
        # dynamic extent bound.
        initial_state = torch.empty(
            (num_sequences, heads, dim, dim), dtype=state_dtype, device=partition_h.device
        )
    start_state = torch.empty(
        (num_partitions, heads, dim, dim), dtype=state_dtype, device=partition_h.device
    )
    kernel = _partition_scan_kernel(
        heads,
        dim,
        block_dv,
        num_stages,
        has_initial_state,
        str(state_dtype).removeprefix("torch."),
        str(partition_h.dtype).removeprefix("torch."),
    )
    kernel(initial_state, partition_h, partition_m, first_partition, start_state)
    return start_state


def fused_gdr_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    chunk_size: int = 64,
    cu_seqlens: Optional[torch.Tensor] = None,
    num_warmup_chunks: Optional[torch.Tensor] = None,
    k_rnorm: Optional[torch.Tensor] = None,
    l2norm: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
):
    """The partition states of the GDN prepare program, run with a zero gate."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    assert K == V and K in (64, 128)
    assert chunk_size == 64

    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        is_varlen = False
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        is_varlen = True
        if num_warmup_chunks is None:
            num_warmup_chunks = torch.empty(
                (real_batch_size, H), dtype=cu_seqlens.dtype, device=k.device
            )
            is_cp = False
        else:
            is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    ht_dtype = k.dtype if is_cp else torch.float32
    final_state = torch.empty((real_batch_size, H, K, V), dtype=ht_dtype, device=k.device)
    final_correction = torch.empty((real_batch_size, H, K, K), dtype=ht_dtype, device=k.device)

    prepare_h_kernel = _build_prepare_h_kernel(
        H,
        Hg,
        K,
        V,
        chunk_size,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        is_varlen=is_varlen,
        is_cp=is_cp,
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
    )
    if k_rnorm is None:
        k_rnorm = torch.empty((batch_size, 1, Hg), dtype=torch.float32, device=k.device)
    prepare_h_kernel(
        k,
        v,
        a,
        g,
        b,
        k_rnorm,
        initial_state,
        cu_seqlens,
        num_warmup_chunks,
        final_state,
        final_correction,
    )

    if not output_final_state:
        final_state = None
        final_correction = None

    return final_state, final_correction


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    output_o: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    cp_seq_map: Optional[torch.Tensor] = None,
    raw_cu_seqlens: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
    k_rnorm: Optional[torch.Tensor] = None,
    l2norm: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
):
    """The fused GDN forward, run with a zero gate (the 128-wide partitioned path)."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = K ** (-0.5) if scale is None else scale
    assert K == V and K in (64, 128)
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty((real_batch_size,), dtype=seqlen_dtype, device=k.device)
        is_cp = False
    else:
        is_cp = True

    state_axes = (V, K) if state_v_first else (K, V)
    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, *state_axes), dtype=torch.float32, device=k.device
        )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty((real_batch_size + 1,), dtype=seqlen_dtype, device=k.device)
        final_state = torch.empty(
            (real_batch_size, H, *state_axes), dtype=torch.float32, device=k.device
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, *state_axes), dtype=torch.float32, device=k.device
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    # Fraction of the cores the grid aims to fill (K6: vector cores replace CUDA SMs).
    sm_fill = 0.7
    target_num_ctas = int(_core_count(k.device.index) * sm_fill)
    if grid_size >= target_num_ctas:
        block_DV = min(128, V)
    elif grid_size * 2 >= target_num_ctas:
        block_DV = min(64, V)
    else:
        block_DV = min(32, V)
    # The transposed accumulator's leading extent is the value tile, which no matrix
    # operand may take below one warp-level MMA.
    if state_v_first:
        block_DV = max(block_DV, min(WARP_MMA_ROWS, V))

    fused_chunk_gdr_fwd_kernel = _build_fused_chunk_gdr_fwd_kernel(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        block_DV=block_DV,
        state_v_first=state_v_first,
    )
    if k_rnorm is None:
        k_rnorm = torch.empty((batch_size, 1, Hg), dtype=torch.float32, device=k.device)
    fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        k_rnorm,
        initial_state,
        cu_seqlens,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_o:
        o = None

    return o, final_state


# ---------------------------------------------------------------------------
# Kernel classes: the shared ascend declaration (K5) + the three regions
# ---------------------------------------------------------------------------


class _DeltaNetKernelBase(Kernel, DeltaNetFwdInterface):
    """Shared ascend declaration for the three DeltaNet regions (K5/K7).

    The three classes below are one op's three maintained regions and are the
    same kind of ascend kernel: a SIMD ``T.SimtVF``/UB program with no
    architecture gate.  Declaring the two backend facts once here keeps them
    from drifting apart (the same shape ``gqa_dense`` uses):

    - K5: ``supported_archs = None`` (all architectures; the GPU classes pinned
      the CUDA SM ``[80, 89, 90]`` / ``[90]`` / ``[89]``).
    - ``ascend_mode = "Developer"``: the mode the SelectedToolchain adapter's
      ``integration_mode`` derives from the integrated sources (they contain
      ``T.SimtVF``).  :meth:`Kernel.__call__` scopes ``TILELANG_ASCEND_MODE``
      around ``forward`` with it (CG-2026-0010).
    """

    # K5: [80, 89, 90] / [90] / [89] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None
    # The delivery repo filters implementations by device type before ``refusal``.
    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    ascend_mode = "Developer"


# ---------------------------------------------------------------------------
# Kernel 1: single-token decode
# ---------------------------------------------------------------------------


class AscendDeltaNetDenseDecodeFwdKernel(_DeltaNetKernelBase):
    """FP16/BF16 ungated decode with FP32 recurrent state.

    The shared delta-rule decode program is built with its gate left out, so no
    decay is read, exponentiated or multiplied into the state slice.  The Q/K L2
    normalization and the starting state are build flags of the same program.

    NPU adaptations:

    - K5: ``supported_archs = None`` (was ``[80, 89, 90]``).
    - K6: the placeholder tensors the ungated build passes for the slots it never
      reads live on the device backend, not on CUDA.
    - K8: no ``autotune`` / ``tune``; ``init_config(config)`` takes no ``tune``.
    - K9: the GPU build took ``threads`` and ``lane_group`` from
      ``decode_launch`` (a warp count and a lane grouping).  Both are CUDA block
      shapes; the ascend rewrite fixes its own block shape, so the factory call
      below omits them.  Until that rewrite the GPU factory still requires them
      and the build reports the pending rewrite.

    Args:
        batch: Sequences in the call.
        heads: Recurrent heads (``H``).
        dim: Square state width (``K == V``, 64 or 128).
        scale: Query scale.
        dtype: Input/output dtype (float16 or bfloat16).
        l2norm: Normalize Q and K inside the program.
        has_initial_state: The build reads a starting state.
        config: Optional dict of tiling knobs (none on this region yet).
        device_index: Device the program is built for.
    """

    ascend_mode = "Developer"


    @classmethod
    def refusal(cls, call: DeltaNetCall) -> Optional[str]:
        """Why this region does not serve *call*, or ``None`` when it does."""
        return decode_refusal(call)

    @classmethod
    def entry_for(cls, call: DeltaNetCall):
        """The build arguments this region is constructed from, and their identity."""
        index = call.device.index if call.device is not None else None
        arguments = dict(
            batch=call.batch,
            heads=call.heads,
            dim=call.dim_k,
            scale=call.scale,
            dtype=call.dtype,
            l2norm=call.l2norm,
            has_initial_state=call.has_initial_state,
            device_index=index,
        )
        return tuple(sorted(arguments.items())), lambda: cls(**arguments)

    def __init__(
        self,
        batch: int,
        heads: int,
        dim: int,
        scale: float,
        dtype: torch.dtype,
        l2norm: bool,
        has_initial_state: bool,
        config: Optional[Dict[str, Any]] = None,
        *,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.dim = dim
        self.scale = scale
        self.dtype = dtype
        self.l2norm = l2norm
        self.has_initial_state = has_initial_state
        self.device_index = device_index
        self.init_config(config)
        self.kernel = self._build()
        # The parameters an ungated build leaves unread are declared one element wide.
        self._unread_gate = torch.empty(1, dtype=dtype, device=_device())
        self._unread = torch.empty(1, dtype=torch.float32, device=_device())

    def _build(self) -> Any:
        """Build the decode program (K3/K9: no ``threads`` / ``lane_group``)."""
        try:
            return delta_decode_tl(
                self.batch,
                self.heads,
                self.heads,
                self.dim,
                self.scale,
                self.dtype_str,
                gated=False,
                gate_in_kernel=False,
                beta_sigmoid=False,
                allow_neg_eigval=False,
                l2norm=self.l2norm,
                has_initial_state=self.has_initial_state,
                state_v_first=False,
            )
        except TypeError as exc:
            raise NotImplementedError(
                "DeltaNetDenseDecodeFwdKernel needs the NPU rewrite of delta_decode_tl: "
                "the extracted factory is still the GPU (CUDA-target) implementation "
                "whose build takes (threads, lane_group). Stage 3 reimplements it for the "
                "ascend target with the NPU-shaped signature."
            ) from exc

    @property
    def default_config(self) -> Dict[str, Any]:
        """No tiling knob of its own: the GPU ``decode_launch`` shape is a CUDA fact.

        The GPU region sized ``threads`` and ``lane_group`` from the batch, head and
        state widths; both are gone on ascend (K3/K9), and the ascend rewrite fixes
        its own block shape at trace time.  Stage 4 tunes whatever knobs it adds.
        """
        return {}

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del cu_seqlens, cu_seqlens_cpu
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v, beta=beta)
        if self.has_initial_state and initial_state is None:
            raise ValueError("the build reads initial_state, but the call passed none")
        state = initial_state if self.has_initial_state else self._unread
        return self.kernel(q, k, v, self._unread_gate, beta, self._unread, self._unread, state)


# ---------------------------------------------------------------------------
# Kernel 2: partitioned prefill (the GPU SM90 form)
# ---------------------------------------------------------------------------


class AscendDeltaNetDensePrefillFwdKernel(_DeltaNetKernelBase):
    """Ungated delta rule: the Gated DeltaNet (GDN) block solve and partitioned recurrence, g=0.

    NPU adaptations:

    - K5: ``supported_archs = None`` (was ``[90]``).
    - K6: the partition width reads the device's vector-core count
      (``get_sm_count`` on the GPU) and every device allocation names the backend.
    - K8: the CallSpec selection hooks are dropped; the op keeps the region
      predicates (``prefill_refusal``) and builds this class with explicit
      arguments.
    - K9: no ``threads`` knob (none in the GPU class either).

    Args:
        batch: Rows in the call (``B``).
        heads: Recurrent heads.
        seq_len: Tokens per row.
        num_sequences: Independent recurrences (``B``, or the packed count).
        varlen: The call passes ``cu_seqlens`` (int64) rather than equal rows (int32).
        dim: Square state width (``K == V``, 64 or 128).
        scale: Query scale.
        dtype: Activation dtype (float16 or bfloat16).
        l2norm: Normalize Q and K inside the programs.
        config: Optional dict with ``max_local_chunks``.
        device_index: Device the programs are built for.
    """


    preferred_over: ClassVar[frozenset[str]] = frozenset({"ascend_chunk_prefill"})

    @classmethod
    def refusal(cls, call: DeltaNetCall) -> Optional[str]:
        """Why this region does not serve *call*, or ``None`` when it does."""
        return prefill_refusal(call)

    @classmethod
    def entry_for(cls, call: DeltaNetCall):
        """The build arguments this region is constructed from, and their identity."""
        index = call.device.index if call.device is not None else None
        arguments = dict(
            batch=call.batch,
            heads=call.heads,
            seq_len=call.seq_len,
            num_sequences=call.num_sequences,
            varlen=call.varlen,
            dim=call.dim_k,
            scale=call.scale,
            dtype=call.dtype,
            l2norm=call.l2norm,
            device_index=index,
        )
        return tuple(sorted(arguments.items())), lambda: cls(**arguments)

    def __init__(
        self,
        batch: int,
        heads: int,
        seq_len: int,
        num_sequences: int,
        varlen: bool,
        dim: int,
        scale: float,
        dtype: torch.dtype,
        l2norm: bool = False,
        config: Optional[Dict[str, Any]] = None,
        *,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.seq_len = seq_len
        self.num_sequences = num_sequences
        # A packed call reads the caller's int64 offsets and an equal-length one the
        # int32 offsets this kernel builds, so the two compile different programs.
        self.varlen = varlen
        self.dim = dim
        self.scale = scale
        # Normalizing Q and K changes what every stage is built to read, so it belongs to
        # the build identity rather than to a launch argument.
        self.l2norm = l2norm
        self.dtype = dtype
        self.device_index = device_index
        self.init_config(config)
        if self.config["max_local_chunks"] < 4:
            raise ValueError(
                f"max_local_chunks must be at least 4, got {self.config['max_local_chunks']}"
            )
        # A zero gate is the ungated delta rule.  Keep it across calls so the measured
        # path does not include an extra device memset per invocation.
        self.zero_gate = torch.zeros(
            (1, batch * seq_len, heads), dtype=torch.float32, device=_device_of(device_index)
        )

    @staticmethod
    @functools.lru_cache(maxsize=32)
    def _partition_metadata(
        sequence_lengths: tuple[int, ...],
        heads: int,
        max_local_chunks: int,
        use_partition: bool,
        device_index: Optional[int],
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Cache only shape-derived offsets, maps and replay counts, never recurrent state.

        Without a gate no decay cuts a partition's replay short, so the warmup pass
        replays every chunk of a partition that is not its sequence's last, and none of
        the last.  The count, per partition and per partition and head, is
        shape-derived and is cached with the offsets.
        """
        device = _device_of(device_index)
        raw_offsets = [0]
        for length in sequence_lengths:
            raw_offsets.append(raw_offsets[-1] + length)
        raw_cu = torch.tensor(raw_offsets, dtype=torch.int32, device=device)
        if not use_partition:
            return raw_cu, None, None, None, None, None

        cp_offsets = []
        cp_to_raw = []
        raw_to_cp = [0]
        final_partition_mask = []
        partition_tokens = max_local_chunks * 64
        for raw_idx, (start, end) in enumerate(zip(raw_offsets, raw_offsets[1:], strict=False)):
            for offset in range(start, end, partition_tokens):
                cp_offsets.append(offset)
                cp_to_raw.append(raw_idx)
                final_partition_mask.append(False)
            final_partition_mask[-1] = True
            raw_to_cp.append(len(cp_offsets))
        cp_offsets.append(raw_offsets[-1])
        replay = [
            0 if final else (end - start) // 64
            for start, end, final in zip(cp_offsets, cp_offsets[1:], final_partition_mask, strict=False)
        ]
        return (
            raw_cu,
            torch.tensor(cp_offsets, dtype=torch.int32, device=device),
            torch.tensor(cp_to_raw, dtype=torch.int32, device=device),
            torch.tensor(raw_to_cp, dtype=torch.int32, device=device),
            torch.tensor(replay, dtype=torch.int32, device=device),
            torch.tensor([[count] * heads for count in replay], dtype=torch.int32, device=device),
        )

    @staticmethod
    def _local_chunks(num_chunks: int, heads: int, device_index: Optional[int]) -> int:
        """The partition width the device's core count fits.

        K6: the GPU divided by its SM count; the ascend backend's vector-core count
        plays that role.
        """
        core_count = _core_count(device_index)
        local_chunks = 2 ** round(math.log2(math.sqrt(heads * num_chunks / core_count) * 3))
        if heads >= 64 and num_chunks >= 512:
            local_chunks = max(local_chunks, 256)
        return max(local_chunks, 4)

    def _partitions(
        self,
        num_tokens: int,
        heads: int,
        sequence_lengths: Optional[tuple[int, ...]],
        device_index: Optional[int],
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """Where the sequences split, or ``None`` when they are walked whole.

        Partitioning splits a long sequence at a chunk boundary and replays each piece
        from a corrected state, which asks for every length on the host.  A packed call
        that passes no host copy of the offsets keeps its sequences whole instead.

        A sequence that is not a whole number of chunks still partitions: every split
        lands on a chunk boundary by construction, so only a sequence's last partition
        is short, and it is the one partition the warmup pass skips.
        """
        if sequence_lengths is None or any(length <= 0 for length in sequence_lengths):
            return None
        max_local_chunks = self.config["max_local_chunks"]
        num_chunks = -(-num_tokens // 64)
        # Splitting pays once the longest sequence spans two partitions; below that the
        # partition pass costs more than the chunks it takes off the walk.
        longest = -(-max(sequence_lengths) // 64)
        use_partition = longest >= 2 * max_local_chunks and (
            heads <= 40 or (heads <= 64 and num_chunks >= 128)
        )
        if not use_partition:
            return None
        return self._partition_metadata(
            sequence_lengths, heads, max_local_chunks, True, device_index
        )

    def _gdn_partitioned(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        inverse: torch.Tensor,
        beta: torch.Tensor,
        k_rnorm: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        split: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Partitioned prefill on the GDN programs with a zero gate."""
        raw_cu, offsets, sequence_of, first_of, _, replay_per_head = split
        partition_h, partition_m = fused_gdr_h(
            k=k,
            v=v,
            a=inverse,
            g=self.zero_gate,
            b=beta,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=offsets,
            num_warmup_chunks=replay_per_head,
            k_rnorm=k_rnorm,
            l2norm=self.l2norm,
        )
        start_state = partition_scan(initial_state, partition_h, partition_m, first_of)
        return fused_gdr_fwd(
            q,
            k,
            v,
            inverse,
            self.zero_gate,
            beta,
            scale=self.scale,
            initial_state=start_state,
            output_final_state=True,
            cu_seqlens=offsets,
            cp_seq_map=sequence_of,
            raw_cu_seqlens=raw_cu,
            chunk_size=64,
            k_rnorm=k_rnorm,
            l2norm=self.l2norm,
        )

    @property
    def default_config(self) -> Dict[str, Any]:
        # A partition holds at most this many 64-token chunks; a longer sequence is split.
        num_chunks = -(-self.batch * self.seq_len // 64)
        return {"max_local_chunks": self._local_chunks(num_chunks, self.heads, self.device_index)}

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v, beta=beta)
        batch, seq_len, heads, dim = q.shape
        q_flat, k_flat, v_flat, beta_flat = (
            tensor.reshape(1, batch * seq_len, *tensor.shape[2:]) for tensor in (q, k, v, beta)
        )
        lengths: Optional[tuple[int, ...]]
        if cu_seqlens is None:
            # An equal-length call is a packed call whose offsets step by the row length:
            # the bytes are the same, so one set of kernels serves both.  The offsets are
            # shape-derived and come from the cache rather than a per-call launch.
            lengths = (seq_len,) * batch
            cu_seqlens = self._partition_metadata(
                lengths, heads, self.config["max_local_chunks"], False, q.device.index
            )[0]
        elif cu_seqlens_cpu is not None:
            lengths = tuple(int(length) for length in (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]))
        else:
            lengths = None
        inverse, k_rnorm = prefill_blocksolve_A_bthd(
            k_flat, self.zero_gate, beta_flat, cu_seqlens, 64, use_gate=False, l2norm=self.l2norm
        )
        split = self._partitions(k_flat.shape[1], heads, lengths, q.device.index)
        if dim == 128 and split is not None:
            # Partitions of a 128-wide state would take this file's programs to 64 state
            # columns per CTA and two waves, so they keep the GDN programs at 128.
            o, final_state = self._gdn_partitioned(
                q_flat, k_flat, v_flat, inverse, beta_flat, k_rnorm, initial_state, split
            )
        else:
            partitions = None
            if split is not None:
                raw_cu, offsets, sequence_of, first_of, replay, _ = split
                partition_h, partition_m = deltanet_partition_states(
                    k_flat, v_flat, inverse, beta_flat, offsets, replay, k_rnorm, self.l2norm
                )
                partitions = (offsets, sequence_of, first_of, partition_h, partition_m)
                cu_seqlens = raw_cu
            o, final_state = deltanet_prefill_fwd(
                q_flat,
                k_flat,
                v_flat,
                inverse,
                beta_flat,
                self.scale,
                initial_state,
                cu_seqlens,
                partitions,
                k_rnorm,
                self.l2norm,
            )
        return o.reshape(batch, seq_len, heads, dim), final_state


# ---------------------------------------------------------------------------
# Kernel 3: chunked prefill (the GPU SM89 form)
# ---------------------------------------------------------------------------


class AscendDeltaNetChunkPrefillFwdKernel(_DeltaNetKernelBase):
    """Ungated delta rule on the chunked (KDA chunk-program) prefill path.

    The GPU class takes the gated call record and hands it to the shared chunk
    driver with ``gate_mode="none"``; here the record is built from explicit
    arguments (``GDNChunkCall``) because the NPU project has no CallSpec
    resolution layer, and the driver is the ported ``run_chunk_prefill`` above.

    NPU adaptations:

    - K5: ``supported_archs = None`` (was ``[89]``).
    - K6: the plan's shared-memory budget is the platform budget
      (``tileops.utils.tiling.device_smem_budget``) and its CUDA-arch branches are
      off.
    - K8: no ``autotune`` / ``tune``.
    - K9: no ``threads`` (the GPU class had none).

    Args:
        batch: Rows in the call.
        heads: Recurrent heads (``H``); the value head count equals it.
        seq_len: Tokens per row.
        num_sequences: Independent recurrences.
        varlen: The call passes ``cu_seqlens``.
        dim: Square state width (``K == V``, 64 or 128).
        scale: Query scale.
        dtype: Activation dtype (float16 or bfloat16).
        l2norm: Normalize Q and K inside the programs.
        config: Optional dict of tiling knobs (the plan owns them).
        device_index: Device the programs are built for.
    """


    @classmethod
    def refusal(cls, call: DeltaNetCall) -> Optional[str]:
        """Why this region does not serve *call*, or ``None`` when it does."""
        return chunk_prefill_refusal(call)

    @classmethod
    def entry_for(cls, call: DeltaNetCall):
        """The build arguments this region is constructed from, and their identity."""
        index = call.device.index if call.device is not None else None
        arguments = dict(
            batch=call.batch,
            heads=call.heads,
            seq_len=call.seq_len,
            num_sequences=call.num_sequences,
            varlen=call.varlen,
            dim=call.dim_k,
            scale=call.scale,
            dtype=call.dtype,
            l2norm=call.l2norm,
            device_index=index,
        )
        return tuple(sorted(arguments.items())), lambda: cls(**arguments)

    def __init__(
        self,
        batch: int,
        heads: int,
        seq_len: int,
        num_sequences: int,
        varlen: bool,
        dim: int,
        scale: float,
        dtype: torch.dtype,
        l2norm: bool = False,
        config: Optional[Dict[str, Any]] = None,
        *,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.seq_len = seq_len
        self.num_sequences = num_sequences
        self.varlen = varlen
        self.dim = dim
        self.scale = scale
        self.dtype = dtype
        self.l2norm = l2norm
        self.device_index = device_index
        # The ungated call the chunk driver runs: one value head per recurrent head,
        # no gate, no beta transform, a key-major state.
        self.call = GDNChunkCall(
            batch=batch,
            seq_len=seq_len,
            heads=heads,
            value_heads=heads,
            dim_k=dim,
            dim_v=dim,
            dtype=dtype,
            scale=scale,
            l2norm=l2norm,
            varlen=varlen,
            num_sequences=num_sequences,
            device_index=device_index,
        )
        self.init_config(config)

    @property
    def default_config(self) -> Dict[str, Any]:
        """No knob of its own: the chunk plan is derived from the budget at run time."""
        return {}

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del cu_seqlens_cpu
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v, beta=beta)
        inputs = (q, k, v, None, beta, initial_state, cu_seqlens, None, None)
        return run_chunk_prefill(self.call, inputs)


register_kernel_type("DeltaNetFwdOp", "ascend_decode", AscendDeltaNetDenseDecodeFwdKernel)
register_kernel_type("DeltaNetFwdOp", "ascend_dense_prefill", AscendDeltaNetDensePrefillFwdKernel)
register_kernel_type("DeltaNetFwdOp", "ascend_chunk_prefill", AscendDeltaNetChunkPrefillFwdKernel)
