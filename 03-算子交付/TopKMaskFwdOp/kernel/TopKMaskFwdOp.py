"""TopKMaskFwdOp -- Stage 4 r7 winner: r6 + per-row ``k == 1`` argmax fast path (R2).

r7 (this file, the r7 winner) = the r6 adopted kernel (sha ``6850965d``) with one
measured change, chosen after the KROW_PLAN account (``KROW_PLAN.md``):

* **R2 ``k == 1`` argmax single pass** on the *stream* program (``batch >= 28``).  A block
  is one row, so ``k[bx]`` is block-uniform: ``if kk == 1:`` is a block-level scalar branch
  with **no lane divergence**.  A ``k == 1`` row needs only the row maximum (the top-1 mask
  keeps every element equal to the max), so it can skip the whole 256-bin digit histogram
  in d=0 -- ``plane16``, both ``chistv2`` and the frame-end hist widening -- and set the
  done flag so the digit loop and mask behave exactly as before.  The mask/refusal/contract
  are untouched.  This is the only branch of the round that reduces wall clock: the
  all-``k==1`` workload ``llama-8b-b1`` (B=50, stream tier) gains **+18.4 % bf16 / +16.7 %
  f32** in the same-window paired burst (``opt_log.md`` §3).  The resident tier keeps the
  old ``k == 1`` path (its lone ``k==1`` row in the mixed gpt2/deepseek batches is not the
  critical row, so nothing is gained there); the change is scoped to the stream program.

R1 (``k <= 8`` single-pass candidate maintenance) was rejected on the instruction account
(a vectorised k-th-largest needs k max-extract rounds ~ 5.5*k ops/256, and the rows it
would speed, ``2 <= k <= 7``, are never the critical row of a mixed batch).  R3 (``k >= V``
passthrough) is already present in both programs (one read + one write).  gpt2 / deepseek
(a wall clock set by their 11 ``1<k<V`` rows, which all need the full two-pass radix) cannot
be moved by per-row dispatch; that residual is the one-row-per-core occupancy ceiling (see
``perf_opt/perf_feedback.md``).  The gpt2 plane-tier retile R=12288 was measured and
rejected (-3.1 %).  Everything below is the r6 text.

r6 (the r6 winner) = the r5 adopted kernel (sha ``dfb7978b`` = r5
``round2_fulltile``, text a few lines below) with one measured change plus the L0-13
structural pin made retile-aware:

* ``D2 internal retile`` (a build-time structure choice of the ``(batch, vocab, dtype)``
  specialisation, invisible to the caller): when the caller passes the default launch
  tile ``_THREADS * vec`` (8192 for 16-bit), the internal tile is widened --
  ``_LOWOCC_TILE_R = 16384`` on the 16-bit *resident* tier
  (``batch < _RESIDENT_MAX_BATCH``) and ``_STREAM_TILE_R = 12288`` on the 16-bit
  *stream* tier (``batch >= _RESIDENT_MAX_BATCH``).  A caller that passes any other
  ``block_size`` is honoured verbatim; ``top_k_mask_plan``, the ``_MAX_SLOTS`` refusal,
  the factory signature and the ``out_idx=[]`` call form are unchanged.  Motivation
  (measured, ``opt_log.md`` §D2/D2b + the phase budget of §0/§3): every tune workload is
  per-tile-frame bound rather than HBM bound -- more per-256-element frames (per-tile
  constant setup, the ``d=1`` winner-bin clause, the region/variant split) for the same
  per-element work is pure overhead.  The two tier widths are the largest that still fit
  UB: the resident program holds the whole row + the 2*num_stages staging ring (16384 ->
  room for the resident region), the stream program's deeper pipelined staging ring is
  wider (an 8 x tile footprint), so it takes the smaller 12288 (8 x 24 KB + the 1-tile
  mask frame + reserve <= 253952, verified by a launch on V=201088).  Every fp32 shape is
  *byte-identical* to r5 (``bits == 16`` never holds, the retile never fires).  The L0-13
  anti-unroll pin now matches the group-loop bound by pattern (``R // GROUP`` = 64 / 48
  after the retile) instead of the literal 32; the invariant it protects (one runtime
  ``g`` loop per emitted body, static body size, at most two ``chistv2``) is unchanged.

Everything below this header is the r5 text, kept because the two programs, the contract
and the precision suite are unchanged.

r5 (this file, ``round2_fulltile``) = the live r4 kernel (sha ``eb7fac4c``) with two
measured-only changes, verified on their own before merging:

* ``round1_trim`` (+4.26 % on the nine tune workloads, 97/97): the d=1 digit pass loses
  three redundant per-element instructions -- ``plane16``/``plane32`` skip the shift
  register when ``shift == 0`` (the pack already takes the low byte), the winner-bin byte
  ``star8`` is materialised in a register *before* the group loop instead of being a
  scalar UB load + ``vdup`` per 256 elements, and the key's sign-bit test uses one signed
  ``vcmps_lt(raw, 0)`` in place of ``vand`` + ``vcmps_ne`` (bit-exact for NaN and -0).
* ``round2_fulltile`` (this file, +8.64 % vs the r4 A leg, 97/97): every tile but the last
  is complete, so its ``ni`` is the Python constant ``R`` and no mask has to be computed.
  Each digit frame is now emitted per *tile variant* -- complete tiles run with the static
  ``PAT_ALL`` masks, no per-register kmax select and no ``pand`` on the d=1 filter, and the
  single partial tile runs the old masked path with its group loop bounded by its live
  groups (``ngroups``).  ``ti`` stays the absolute tile index, so resident-buffer
  addressing is unchanged.

Everything below this header is the r4 text, kept because the two programs, the contract
and the precision suite are unchanged.

r4 merge (``round4_d1dispatch``): the branch below is the r4 ``round4_d1plane`` change
applied to **both** programs of this file -- at ``d == 1`` (the last 16-bit digit) the
histogram filter is built as the key's high-byte plane plus one b8 ``vcmp`` against the
winner bin, instead of the per-register ``vand``/``vcmp``/``vsel`` ladder and its own
plane ladder (identical predicate ``(key & 0xFF00) == (st[1] & 0xFF00)``; fp32 rows keep
the ladder).  Each lever was verified on its own before merging: the residency/fp32-gate
structure (``round1_dispatch``) passed 97/97 and measured +0.72 % on its burst window, the
d=1 plane filter (``round4_d1plane``) passed 97/97 and measured +3.89 % on the nine tune
workloads of its own window.  Measured together in ``profiles/burst/d1dispatch``.

One file, one factory contract, two *build-time* programs:

* ``main_stream``  -- the r2 shipped artifact (``stage3pipe``): both tile loops run a
  3-deep DMA pipeline with a 2-slot staging ring and the mask pass stores through a
  separate ``o_ub`` frame.  It is the Stage 4 r2 file's prim_func, copied verbatim, so
  its emitted code is identical to the A leg of this session.
* ``main_resident`` -- the r2 round-4 structure: the first ``tres`` tiles of the row stay
  in UB across the radix passes (``row_ub``), digit 0 stores each resident tile from the
  register it already holds, later passes read it from UB, and the mask pass writes the
  resident tiles in place.

Why a per-specialization choice: the two structures pay on opposite sides of the
occupancy knee.  With ``batch`` rows on 56 vector cores, a saturated shape (B = 50) is
already at 91-93 % of the HBM roofline and its mask pass is bound by the store direction,
so removing a re-read buys nothing while the resident structure costs an extra UB region,
a second emitted region loop and a 2.48x UB high-water (measured, ``probes/emit/``); below
the knee (B = 17/20) the limiter is the per-core DMA rate and cutting a re-read is worth
+6 ... +16 %.  ``batch`` is a compile-time constant of the specialization, exactly like
``block_size`` and ``slots``, so this is a structure choice, not a runtime dispatch:
nothing about it is visible to the caller and no Python-level branch survives into the
program.

Contract unchanged (wrapper sees the same thing as Stage 3): factory name
``_top_k_mask_kernel(batch, vocab, dtype)``, the returned ``(block_size, slots)``
callable, ``block_size = 1024 * (16 / itemsize)`` (8192 for 16-bit, 4096 for fp32),
``slots = ceil(vocab / block_size)``, ``_MAX_SLOTS = 32`` row-width refusal, ``_THREADS =
1024``, in-place ``out_idx=[]``.  The golden, the L0/L1/L2/boundary suites and
``main(--level)`` are the Stage 3 file's.

Bit-exact contract (DESIGN.md 8.2): identical mask set, kept logits bit-identical,
``k >= V`` rows bit-identical, NaN payload preserved, no atol/rtol.

Run (from this directory)::

    ./perf_opt/_env.sh <python> perf_opt/TopKMaskFwdOp_round1_r3compose.py --level L0
"""

import argparse
import functools
import re

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_INF_BITS = {"float16": 0x7C00, "bfloat16": 0x7F80, "float32": 0x7F800000}
# Elements one block walks per slot: the wrapper's ``threads * vec`` (K9), i.e. 1024
# vector-width elements, which is a 16 KB UB tile for every dtype (DESIGN.md 5.2).
_THREADS = 1024
_VECTOR_ACCESS_BYTES = 16
# Slots a single block holds before the row-width refusal fires (wrapper ``_MAX_SLOTS``).
_MAX_SLOTS = 32
# Elements per hardware histogram instruction (a 256-byte plane).
GROUP = 256
_INF = float("inf")


def _dtype_name(dtype):
    """``torch.bfloat16`` / ``"torch.bfloat16"`` / ``"bfloat16"`` -> ``"bfloat16"``."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


# --------------------------------------------------------------------------- #
# Golden (DESIGN.md 8.1): verbatim port of the reference, no radix / histogram
# --------------------------------------------------------------------------- #
def golden_top_k_mask(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Keep every logit at least the ``k[b]``-th largest of row ``b``; ``k[b] >= V`` keeps the row."""
    batch, vocab = logits.shape
    k = k.view(batch).to(logits.device, torch.long)
    if vocab == 0:
        return logits.clone()
    values = logits.float()
    kth = values.sort(-1, descending=True).values.gather(1, (k.clamp(max=vocab) - 1)[:, None])
    kept = (values >= kth) | (k >= vocab)[:, None]
    return logits.masked_fill(~kept, -_INF)


def _bit_view(t: torch.Tensor) -> torch.Tensor:
    """The tensor's raw bits as the matching signed integer type."""
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
        t.element_size()
    ], t


def compare_masked(got: torch.Tensor, expected: torch.Tensor, logits: torch.Tensor) -> None:
    """Bit-exact top-k mask comparator (the GPU ``logit_mask_validator`` policy)."""
    assert got.shape == expected.shape, f"shape {tuple(got.shape)} != {tuple(expected.shape)}"
    assert got.dtype == expected.dtype, f"dtype {got.dtype} != {expected.dtype}"
    assert got.dtype == logits.dtype, "masking changed the logit dtype"
    taken, kept = got != -_INF, expected != -_INF
    assert torch.equal(taken, kept), (
        f"mask differs from the reference at {int((taken != kept).sum())} positions"
    )
    passed = taken & ~logits.isnan()
    bits, _ = _bit_view(logits)
    assert torch.equal(got[passed].view(bits), logits[passed].view(bits)), "retained logits changed"
    assert got[taken & logits.isnan()].isnan().all(), "retained NaN changed"


# --------------------------------------------------------------------------- #
# Shared SIMD expression helpers (DESIGN.md 3.3 / 3.4.3)
#
# These build *expressions* only (no statement emission), so a Python helper is safe to
# call from inside the prim_func body: a helper that emits statements is silently dropped
# there (documented in the header).  The kernel and the L0-04 histogram probe both use
# them, so the ladder under test is the ladder that ships.
# --------------------------------------------------------------------------- #
def plane16(k0, k1, shift):
    """``uint16x128 x2 -> uint8x256``: the digit byte plane of 256 elements.

    ``shift == 0`` (the last 16-bit digit) skips the shift registers entirely: the pack
    itself already takes the low byte, so a ``vshrs`` by zero is one emitted vector
    instruction per register per group for an identity operation (r5 trim).
    """
    if shift:
        k0 = T.simd.vshrs(k0, shift)
        k1 = T.simd.vshrs(k1, shift)
    return T.simd.vsel(
        T.simd.vpack(k0, part=0),
        T.simd.vpack(k1, part=1),
        T.simd.update_mask(128, 8),
    )


def plane32(k0, k1, k2, k3, shift):
    """``uint32x64 x4 -> uint16x128 x2 -> uint8x256`` (two ``vpack`` levels)."""
    if shift:
        k0 = T.simd.vshrs(k0, shift)
        k1 = T.simd.vshrs(k1, shift)
        k2 = T.simd.vshrs(k2, shift)
        k3 = T.simd.vshrs(k3, shift)
    x_half = T.simd.vsel(
        T.simd.vpack(k0, part=0),
        T.simd.vpack(k1, part=1),
        T.simd.update_mask(64, 16),
    )
    y_half = T.simd.vsel(
        T.simd.vpack(k2, part=0),
        T.simd.vpack(k3, part=1),
        T.simd.update_mask(64, 16),
    )
    return T.simd.vsel(
        T.simd.vpack(x_half, part=0),
        T.simd.vpack(y_half, part=1),
        T.simd.update_mask(128, 8),
    )


def key_xform(kb, *, sign_v, ones_v, mag_v, inf_c, all_key, signed_vec=None):
    """Order-preserving key of a raw-bit register (DESIGN.md 3.4.2).

    Non-negative values flip the sign bit, negative values flip every bit, and every NaN
    takes the largest key.  The sign test is a *signed* compare on the reinterpreted raw
    register (``signed_vec``): a bit pattern has its sign bit set exactly when it is a
    negative signed integer, so ``vcmps_lt(signed, 0)`` is bit-exact for NaN and -0 as
    well, and it replaces the ``vand`` + ``vcmps_ne`` pair with one instruction (r5 trim).
    ``signed_vec=None`` keeps the two-instruction form (the L0-04 probe's fp32-free path).
    """
    if signed_vec is None:
        neg = T.simd.vcmps(T.simd.vand(kb, sign_v, all_key), 0, all_key, "ne")
    else:
        neg = T.simd.vcmps(T.reinterpret(signed_vec, kb), 0, all_key, "lt")
    flip = T.simd.vsel(ones_v, sign_v, neg)
    key = T.simd.vxor(kb, flip, all_key)
    mag = T.simd.vand(kb, mag_v, all_key)
    nan = T.simd.vcmps(mag, inf_c, all_key, "gt")
    return T.simd.vsel(ones_v, key, nan)


# --------------------------------------------------------------------------- #
# Host-side plan (wrapper ``default_config`` / refusal, DESIGN.md 5.2 / 9.1 R2)
# --------------------------------------------------------------------------- #
def top_k_mask_plan(batch: int, vocab: int, dtype) -> dict:
    """Config dict of one specialization, with the wrapper's refusal checks."""
    fmt = _dtype_name(dtype)
    if fmt not in _TORCH_DTYPES:
        raise TypeError(f"logits must be float16, bfloat16 or float32, got {dtype}")
    batch, vocab = int(batch), int(vocab)
    if batch <= 0 or vocab <= 0:
        raise ValueError("batch and vocab must both be > 0")
    if batch * vocab > 2**31 - 1:
        raise ValueError(f"indexes elements with int32, and B * V = {batch * vocab}")
    itemsize = _TORCH_DTYPES[fmt].itemsize
    block_size = _THREADS * (_VECTOR_ACCESS_BYTES // itemsize)
    widest_row = block_size * _MAX_SLOTS
    if vocab > widest_row:
        raise ValueError(f"supports rows of at most {widest_row} values, and V = {vocab}")
    return {
        "block_size": block_size,
        "slots": -(-vocab // block_size),
        "itemsize": itemsize,
    }



# --------------------------------------------------------------------------- #
# Stage 4 r3 structure knobs (see _top_k_mask_func)
# --------------------------------------------------------------------------- #
# ``_RESIDENT_TILES=None`` derives the resident count from the UB budget; an int
# overrides it (experiment branches only).
_RESIDENT_TILES = None
UB_BUDGET = 253952
# DMA pipeline depth of both programs (Stage 3 = 2, r2 round 1 = 3).
_NUM_STAGES = 3
# r6 D2: internal tile (elements) of the 16-bit resident tier.  A wider tile means fewer
# per-tile frames (the per-tile constant setup, the d=1 winner-bin clause, the region /
# variant split) for the same per-element work, which the low-occupancy rows (one row on
# a core, row<core) pay in full.  16384 is the widest that fits UB with the 2*num_stages
# staging ring (6 x 32 KB + 5.5 KB reserve <= 253952).  Only used when the caller asks for
# the default launch tile; see _top_k_mask_func.
_LOWOCC_TILE_R = 16384
# r6 D2b: stream-tier (saturated, batch >= _RESIDENT_MAX_BATCH) internal tile.  12288 is
# the widest that fits the stream program's deeper pipelined staging ring (8 x 24 KB +
# the 1-tile mask frame + 5.5 KB reserve <= 253952, verified by a launch on V=201088).
_STREAM_TILE_R = 12288
# r6 D3: gpt2 tier -- 16-bit resident rows no wider than this get two key-byte planes
# stored in UB by d=0 so d=1 reads them instead of recomputing key_xform / the plane ladder.
_PLANE_MAX_V = 65536
# Residency is enabled only below this batch.  56 is the vector core count of
# ``ascend-950pr-9579``; the measured knee sits between the two measured groups, so the
# gate is a compile-time structure choice, exactly like ``block_size`` / ``slots``.
_RESIDENT_MAX_BATCH = 28
# Ablation knobs (probes only, never set in the shipped build):
#   _ABLATE_D1   -- skip every digit pass after d == 0 (timing only, threshold is garbage)
#   _ABLATE_D0   -- skip every digit pass (mask pass then writes stale UB: write floor)
#   _ABLATE_MASK -- skip the mask pass (timing only, out stays unwritten)
#   _MASK_FILL   -- mask pass writes a constant instead of vsel(v, -inf, keep) (floor probe)
_ABLATE_D1 = False
_ABLATE_D0 = False
_ABLATE_MASK = False
_MASK_FILL = False


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3): one vector core per row, MSD 8-bit radix select
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _top_k_mask_kernel(batch: int, vocab: int, dtype: str):
    """Build the top-k mask kernel of ``batch`` rows of ``vocab`` logits.

    ``dtype`` is the storage dtype name (``float16`` / ``bfloat16`` / ``float32``).
    Returns the ``(block_size, slots)`` configuration callable, matching the wrapper's
    ``self.kernel(**self.config)(x, k, out)`` contract (``tilelang.compile`` with
    ``out_idx=[]`` writes into the caller's ``out``).

    Two programs are built (stream and resident) and **one** is compiled, chosen by the
    build-time constant ``use_resident``.  ``main_stream`` is the r2 shipped prim_func
    (the A leg of this session) copied verbatim; ``main_resident`` is the r2 round-4
    prim_func copied verbatim.  Keeping them as separate prim_funcs - instead of one
    body with a Python-level branch - is what makes the saturated program byte-identical
    to the frozen baseline at the emitted-code level (verified in ``probes/emit/``).
    """
    batch = int(batch)
    vocab = int(vocab)
    dtype = _dtype_name(dtype)
    n = batch * vocab
    itemsize = _TORCH_DTYPES[dtype].itemsize
    bits = 8 * itemsize
    digits = bits // 8                                   # 2 (16-bit) / 4 (fp32)
    lanes = 256 // itemsize                              # 128 / 64
    key_dtype = "uint16" if bits == 16 else "uint32"
    key_vec = "uint16x128" if bits == 16 else "uint32x64"
    # r5 trim: the signed view of the same register for the sign-bit test.
    key_signed_vec = "int16x128" if bits == 16 else "int32x64"
    nreg = GROUP // lanes                                # 2 / 4 key registers per group
    sign = 1 << (bits - 1)
    inf_bits = _INF_BITS[dtype]
    neg_inf_bits = sign | inf_bits
    key_max = (1 << bits) - 1
    mag_mask = sign - 1
    zero_key = T.uint16(0) if bits == 16 else T.uint32(0)

    def _top_k_mask_func(block_size: int, slots: int):
        R = int(block_size)
        slots = int(slots)
        # r6 D2 (low-occupancy retile): the row<core shapes are per-tile-overhead bound,
        # not HBM bound (measured: a 2x wider tile is 4-6 % faster on qwen3/deepseek/gpt2,
        # see opt_log.md §D2).  When the caller asks for the *default* launch tile
        # (block_size = threads*vec, which the wrapper and top_k_mask_plan always pass),
        # retile this 16-bit resident specialization to the wider tile.  A caller that
        # passes any other block_size is honoured verbatim, so the external contract
        # (factory signature, returned config, _MAX_SLOTS refusal) is unchanged.
        _default_R = _THREADS * (_VECTOR_ACCESS_BYTES // itemsize)
        # r6 D3 (gpt2 tier): a small 16-bit resident row (V <= _PLANE_MAX_V) keeps the
        # default tile and spends part of the UB budget on two key-byte planes that d=0
        # stores and d=1 reads back, so d=1 needs neither key_xform nor the plane ladder.
        use_planes = (
            bits == 16 and batch < _RESIDENT_MAX_BATCH
            and vocab <= _PLANE_MAX_V and R == _default_R
        )
        plane_len = (-(-vocab // GROUP) * GROUP) if use_planes else 0
        plane_bytes = 2 * plane_len
        if use_planes:
            slots = -(-vocab // R)
        elif bits == 16 and R == _default_R:
            R = _LOWOCC_TILE_R if batch < _RESIDENT_MAX_BATCH else _STREAM_TILE_R
            slots = -(-vocab // R)
        assert R % GROUP == 0 and R > 0, f"block_size {R} must be a multiple of {GROUP}"
        groups = R // GROUP
        assert slots >= -(-vocab // R)

        # ---- structure choice: build-time constant of this specialization ----------
        # Saturated shapes (a row on most vector cores) stay on the stream program:
        # measured on this toolchain, the resident structure is 4-6 % slower there
        # (store-bound mask pass, extra region loop, 2.48x UB high-water).  Below the
        # knee the resident structure removes a full row re-read and pays +4 ... +6 %.
        tile_bytes = R * itemsize
        reserve = 1024 + 64 + lanes * itemsize + 64 + 4096   # hist, st, kmax_ub, bst, slack
        staging_tiles = 2 * _NUM_STAGES
        room = (UB_BUDGET - reserve - staging_tiles * tile_bytes - plane_bytes) // tile_bytes
        # r4: the resident program is 16-bit only.  The r3 composed file failed
        # ``fp32, B=4, V=32000`` on the device (INSTALL_DECISION.md), and every fp32
        # specialisation therefore keeps the byte-identical stream program.
        use_resident = batch < _RESIDENT_MAX_BATCH and bits == 16
        tres = _RESIDENT_TILES if _RESIDENT_TILES is not None else max(0, min(slots, room))
        tres = max(0, min(tres, slots)) if use_resident else 0
        # (start tile, tile count, resident?) of each emitted region loop.
        if tres == 0:
            REGIONS = ((0, slots, False),)
        elif tres >= slots:
            REGIONS = ((0, slots, True),)
        else:
            REGIONS = ((0, tres, True), (tres, slots - tres, False))
        assert (tres + staging_tiles) * tile_bytes + reserve + plane_bytes <= UB_BUDGET, (
            f"resident rows {tres} + {staging_tiles} staging x {tile_bytes} B + {plane_bytes} B planes + "
            f"{reserve} B exceeds UB {UB_BUDGET}"
        )
        # r5 fulltile: every tile but the last is complete, so ``ni`` is the Python constant
        # ``R`` there and no mask has to be computed per group.  Split each region at the one
        # partial tile; ``ti`` stays the absolute tile index (it addresses ``row_ub``), and
        # ``ngroups`` bounds the group loop by that tile's live groups.
        def _variants(regions):
            out = []
            last = slots - 1
            for r0, rn, is_res in regions:
                if rn <= 0:
                    continue
                if r0 <= last < r0 + rn:
                    head = last - r0
                    if head > 0:
                        out.append((r0, head, is_res, True, R, groups))
                    tail_ni = vocab - last * R
                    out.append((last, 1, is_res, False, tail_ni, -(-tail_ni // GROUP)))
                else:
                    out.append((r0, rn, is_res, True, R, groups))
            return tuple(out)

        TILE_VARIANTS = _variants(((0, slots, False),))
        REGION_TILES = _variants(REGIONS)

        def thr_value_of(key_scalar):
            """Value-domain threshold: the INVERSE key map, then a bit re-read (3.4.2).

            16-bit keys are unsigned < 2**15 in the int32 domain, so a mask test on the
            sign bit is exact.  For fp32 the sign test must run on the *bit pattern*:
            ``T.cast(uint32 -> int32)`` is not sign-preserving at this scope (probed: every
            bit31-set key took the "positive" branch and the whole row kept everything),
            while ``T.reinterpret("int32", key)`` and the pure uint32 form are exact.  The
            uint32 form below avoids the signed domain altogether.
            """
            if bits == 16:
                kb = T.cast(key_scalar, "int32")
                vb = T.if_then_else((kb & 0x8000) != 0, kb ^ 0x8000, kb ^ 0xFFFF)
                return T.reinterpret(dtype, T.cast(vb, "uint16"))
            ku = T.cast(key_scalar, "uint32")
            vb = T.if_then_else(
                (ku & T.uint32(0x80000000)) != T.uint32(0),
                ku & T.uint32(0x7FFFFFFF),
                ku ^ T.uint32(0xFFFFFFFF),
            )
            return T.reinterpret(dtype, T.cast(vb, "uint32"))

        def _build_stream():
            @T.prim_func
            def main(
                x: T.Tensor((n,), dtype),
                k: T.Tensor((batch,), "int32"),
                out: T.Tensor((n,), dtype),
            ):
                with T.Kernel(batch) as bx:
                    x_ub = T.alloc_shared((2, R), dtype)
                    o_ub = T.alloc_shared((R,), dtype)
                    hist = T.alloc_shared((4, 64), "uint32")
                    st = T.alloc_shared((8,), "uint32")
                    kmax_ub = T.alloc_shared((lanes,), key_dtype)
                    bst = T.alloc_shared((1,), "int32")
                    base = bx * vocab
                    kk = k[bx]

                    if kk >= vocab:
                        # ---- k >= V: copy the row through, one read plus one write ----
                        for ti in T.serial(slots):
                            ni = T.min(R, vocab - ti * R)
                            T.copy(x[base + ti * R : base + ti * R + ni], x_ub[0, 0:ni])
                            T.copy(x_ub[0, 0:ni], out[base + ti * R : base + ti * R + ni])
                    else:
                        st[0] = T.cast(kk, "uint32")           # remaining rank r
                        st[1] = T.uint32(0)                    # settled key prefix
                        st[3] = T.uint32(0)                    # done flag
                        # Row-max slot (E2).  It is zeroed from a frame: T.clear only lowers
                        # for 32-bit UB buffers (a uint16/uint8 fill fails in codegen).
                        with T.SimdVF():
                            zk = T.simd.vdup(zero_key, key_dtype)
                            all_key = T.simd.pset(bits, "PAT_ALL")
                            T.simd.vsts(kmax_ub[0], zk, all_key)

                        # ---- r7 R2: k == 1 rows take an argmax-only single pass ----
                        # A block is one row, so ``kk`` is uniform across the whole block:
                        # this runtime branch has no lane divergence. A k==1 row needs only
                        # the row maximum, which d=0 already computes, so it can skip the
                        # 256-bin digit histogram (plane16 + 2x chistv2 + the frame-end hist
                        # widening) entirely. Set st[3]=1 so the digit loop's ``if st[3]==0``
                        # skips to the shared mask pass. (Stream program only: the k==1 tune
                        # workload llama-8b-b1 has B=50 >= _RESIDENT_MAX_BATCH; the resident
                        # tier's lone k==1 row in the mixed batches is not the critical row.)
                        if kk == 1:
                            for t0, tn, _u, is_full, ni, ngroups in TILE_VARIANTS:
                                for ti0 in T.Pipelined(tn, num_stages=3):
                                    ti = t0 + ti0
                                    T.copy(
                                        x[base + ti * R : base + ti * R + ni],
                                        x_ub[ti % 2, 0:ni],
                                    )
                                    with T.SimdVF():
                                        all_key = T.simd.pset(bits, "PAT_ALL")
                                        kmaxv = T.simd.alloc_local([1], key_dtype)
                                        kx = T.simd.alloc_local([nreg], key_dtype)
                                        zerov = T.simd.vdup(zero_key, key_dtype)
                                        sign_v = T.simd.vdup(
                                            T.uint16(sign) if bits == 16 else T.uint32(sign),
                                            key_dtype,
                                        )
                                        ones_v = T.simd.vdup(
                                            T.uint16(key_max) if bits == 16
                                            else T.uint32(key_max),
                                            key_dtype,
                                        )
                                        mag_v = T.simd.vdup(
                                            T.uint16(mag_mask) if bits == 16
                                            else T.uint32(mag_mask),
                                            key_dtype,
                                        )
                                        inf_c = (
                                            T.uint16(inf_bits) if bits == 16
                                            else T.uint32(inf_bits)
                                        )
                                        kmaxv[0] = zerov
                                        for g in T.serial(ngroups):
                                            gb = g * GROUP
                                            for r in tuple(range(nreg)):
                                                v = T.simd.vld(x_ub[ti % 2, gb + r * lanes])
                                                kb = T.reinterpret(key_vec, v)
                                                kx[r] = key_xform(
                                                    kb,
                                                    sign_v=sign_v,
                                                    ones_v=ones_v,
                                                    mag_v=mag_v,
                                                    inf_c=inf_c,
                                                    all_key=all_key,
                                                    signed_vec=key_signed_vec,
                                                )
                                                if is_full:
                                                    kmaxv[0] = T.simd.vmax(
                                                        kmaxv[0], kx[r], all_key
                                                    )
                                                else:
                                                    pk = T.simd.update_mask(
                                                        T.max(
                                                            0,
                                                            T.min(
                                                                lanes,
                                                                ni - gb - r * lanes,
                                                            ),
                                                        ),
                                                        bits,
                                                    )
                                                    kmaxv[0] = T.simd.vmax(
                                                        kmaxv[0],
                                                        T.simd.vsel(kx[r], zerov, pk),
                                                        all_key,
                                                    )
                                        tmaxv = T.simd.vdupv(
                                            T.simd.vcmax(kmaxv[0], all_key),
                                            all_key,
                                            "POS_LOWEST",
                                        )
                                        T.simd.vsts(
                                            kmax_ub[0],
                                            T.simd.vmax(
                                                T.simd.vld(kmax_ub[0]), tmaxv, all_key
                                            ),
                                            all_key,
                                        )
                                        T.simd.mem_bar("VS_ALL")
                            st[4] = T.cast(kmax_ub[0], "uint32")
                            st[3] = T.uint32(1)

                        for d in tuple(range(digits)):
                            shift = 8 * (digits - 1 - d)
                            if st[3] == 0:
                                T.clear(hist)
                                for t0, tn, _unused_res, is_full, ni, ngroups in TILE_VARIANTS:
                                    for ti0 in T.Pipelined(tn, num_stages=3):
                                        ti = t0 + ti0
                                        # DMA stays outside the vector frame (DESIGN.md 3.3/6.2).
                                        T.copy(
                                            x[base + ti * R : base + ti * R + ni],
                                            x_ub[ti % 2, 0:ni],
                                        )
                                        with T.SimdVF():
                                            all_key = T.simd.pset(bits, "PAT_ALL")
                                            all_b8 = T.simd.pset(8, "PAT_ALL")
                                            all_b32 = T.simd.pset(32, "PAT_ALL")
                                            h16 = T.simd.alloc_local([2], "uint16")
                                            kmaxv = T.simd.alloc_local([1], key_dtype)
                                            kx = T.simd.alloc_local([nreg], key_dtype)
                                            hx = T.simd.alloc_local([nreg], key_dtype)
                                            zerov = T.simd.vdup(zero_key, key_dtype)
                                            one_key = T.simd.vdup(
                                                T.uint16(1) if bits == 16 else T.uint32(1), key_dtype
                                            )
                                            one8 = T.simd.vdup(T.uint8(1), "uint8")
                                            sign_v = T.simd.vdup(
                                                T.uint16(sign) if bits == 16 else T.uint32(sign),
                                                key_dtype,
                                            )
                                            ones_v = T.simd.vdup(
                                                T.uint16(key_max) if bits == 16 else T.uint32(key_max),
                                                key_dtype,
                                            )
                                            mag_v = T.simd.vdup(
                                                T.uint16(mag_mask) if bits == 16
                                                else T.uint32(mag_mask),
                                                key_dtype,
                                            )
                                            inf_c = (
                                                T.uint16(inf_bits) if bits == 16
                                                else T.uint32(inf_bits)
                                            )
                                            h16[0] = T.simd.vdup(T.uint16(0), "uint16")
                                            h16[1] = T.simd.vdup(T.uint16(0), "uint16")
                                            kmaxv[0] = zerov
                                            # r5 trim: the winner-bin byte is a scalar UB read that
                                            # is loop-invariant inside a tile.  Materialising it in a
                                            # register before the group loop removes one scalar load
                                            # plus one vdup per 256 elements from the d=1 pass.
                                            star8 = T.simd.alloc_local([1], "uint8")
                                            if d > 0 and bits == 16:
                                                star8[0] = T.simd.vdup(
                                                    T.cast(
                                                        (st[1] >> T.uint32(shift + 8))
                                                        & T.uint32(0xFF),
                                                        "uint8",
                                                    ),
                                                    "uint8",
                                                )
                                            if d > 0 and bits != 16:
                                                # Only the digits settled *before* this round may
                                                # enter the filter: high (bits - shift - 8) bits.
                                                pmask = key_max ^ ((1 << (shift + 8)) - 1)
                                                pm = T.simd.vdup(
                                                    T.cast(T.uint32(pmask), key_dtype), key_dtype
                                                )
                                                pv = T.simd.vdup(
                                                    T.cast(st[1] & T.uint32(pmask), key_dtype), key_dtype
                                                )
                                            for g in T.serial(ngroups):
                                                gb = g * GROUP
                                                m8 = all_b8 if is_full else T.simd.update_mask(
                                                    T.max(0, T.min(GROUP, ni - gb)), 8
                                                )
                                                for r in tuple(range(nreg)):
                                                    v = T.simd.vld(x_ub[ti % 2, gb + r * lanes])
                                                    kb = T.reinterpret(key_vec, v)
                                                    # key(v): non-negative flips the sign bit, a
                                                    # negative value flips every bit, NaN -> ALL1.
                                                    kx[r] = key_xform(
                                                        kb,
                                                        sign_v=sign_v,
                                                        ones_v=ones_v,
                                                        mag_v=mag_v,
                                                        inf_c=inf_c,
                                                        all_key=all_key,
                                                        signed_vec=key_signed_vec,
                                                    )
                                                    if d == 0:
                                                        # Row max (E2): lanes past ni must not
                                                        # contribute a stale UB value.
                                                        if is_full:
                                                            kmaxv[0] = T.simd.vmax(
                                                                kmaxv[0], kx[r], all_key
                                                            )
                                                        else:
                                                            pk = T.simd.update_mask(
                                                                T.max(0, T.min(lanes, ni - gb - r * lanes)),
                                                                bits,
                                                            )
                                                            kmaxv[0] = T.simd.vmax(
                                                                kmaxv[0],
                                                                T.simd.vsel(kx[r], zerov, pk),
                                                                all_key,
                                                            )
                                                if bits == 16:
                                                    pb = plane16(kx[0], kx[1], shift)
                                                else:
                                                    pb = plane32(kx[0], kx[1], kx[2], kx[3], shift)
                                                if d == 0:
                                                    filt = m8
                                                elif bits == 16:
                                                    # d == 1 is the last 16-bit digit: the settled prefix is exactly the
                                                    # high byte of the key, so the filter "high byte == winner bin" is
                                                    # built once as the key's high-byte plane plus one b8 compare, instead
                                                    # of the per-register vand/vcmp/vsel ladder (3 ops x 2 registers) and
                                                    # its own plane ladder.  Identical predicate to
                                                    # (key & 0xFF00) == (st[1] & 0xFF00).
                                                    pbh = plane16(kx[0], kx[1], shift + 8)
                                                    if is_full:
                                                        filt = T.simd.vcmp(pbh, star8[0], all_b8, "eq")
                                                    else:
                                                        filt = T.simd.pand(
                                                            m8,
                                                            T.simd.vcmp(pbh, star8[0], all_b8, "eq"),
                                                            all_b8,
                                                        )
                                                else:
                                                    # (key & pmask) == (prefix & pmask), landed as a 256-lane b8 predicate
                                                    # through the same vpack ladder as the data plane (no punpack, 9.1 R4).
                                                    for r in tuple(range(nreg)):
                                                        hx[r] = kx[r]
                                                    for r in tuple(range(nreg)):
                                                        hx[r] = T.simd.vsel(
                                                            one_key,
                                                            zerov,
                                                            T.simd.vcmp(
                                                                T.simd.vand(hx[r], pm, all_key),
                                                                pv,
                                                                all_key,
                                                                "eq",
                                                            ),
                                                        )
                                                    fp8 = plane32(hx[0], hx[1], hx[2], hx[3], 0)
                                                    if is_full:
                                                        filt = T.simd.vcmp(fp8, one8, all_b8, "eq")
                                                    else:
                                                        filt = T.simd.pand(
                                                            m8,
                                                            T.simd.vcmp(fp8, one8, all_b8, "eq"),
                                                            all_b8,
                                                        )
                                                T.simd.chistv2(h16[0], pb, filt, bin=0)
                                                T.simd.chistv2(h16[1], pb, filt, bin=1)
                                            # Frame end: widen the u16 counters once and add them
                                            # into the UB cumulative counts.
                                            for j in tuple(range(2)):
                                                T.simd.vsts(
                                                    hist[2 * j, 0],
                                                    T.simd.vadd(
                                                        T.simd.vld(hist[2 * j, 0]),
                                                        T.simd.vcvt(h16[j], "uint32", part=0),
                                                        all_b32,
                                                    ),
                                                    all_b32,
                                                    extent=64,
                                                )
                                                T.simd.vsts(
                                                    hist[2 * j + 1, 0],
                                                    T.simd.vadd(
                                                        T.simd.vld(hist[2 * j + 1, 0]),
                                                        T.simd.vcvt(h16[j], "uint32", part=1),
                                                        all_b32,
                                                    ),
                                                    all_b32,
                                                    extent=64,
                                                )
                                            if d == 0:
                                                # This tile's lane max, broadcast, merged into the
                                                # row-level UB slot (cross-tile state stays in UB).
                                                tmaxv = T.simd.vdupv(
                                                    T.simd.vcmax(kmaxv[0], all_key),
                                                    all_key,
                                                    "POS_LOWEST",
                                                )
                                                T.simd.vsts(
                                                    kmax_ub[0],
                                                    T.simd.vmax(
                                                        T.simd.vld(kmax_ub[0]), tmaxv, all_key
                                                    ),
                                                    all_key,
                                                )
                                            T.simd.mem_bar("VS_ALL")

                                # ---- scalar section (one visit per round) ----
                                ngrp = hist[3, 63]              # cum(255) == this round's N_group
                                r0 = st[0]
                                if kk == 1:
                                    # E2: the first largest value is the row maximum.  It is
                                    # complete only after the whole tile loop has run.
                                    st[4] = T.cast(kmax_ub[0], "uint32")
                                    st[3] = T.uint32(1)
                                else:
                                    # Crossing search: b* = min b with cum(b) >= N_group - r + 1.
                                    # vci has no unsigned overload (verified), so the ramp and
                                    # the search run in int32 - exact, since a bin index is
                                    # 0..255 and a count is at most V (see RETROSPECTIVE).
                                    with T.SimdVF():
                                        all_i32 = T.simd.pset(32, "PAT_ALL")
                                        vl1 = T.simd.pset(32, "PAT_VL1")
                                        idx = T.simd.alloc_local([1], "int32")
                                        cand = T.simd.alloc_local([1], "int32")
                                        best = T.simd.alloc_local([1], "int32")
                                        bigv = T.simd.vdup(T.int32(0x7FFFFFFF), "int32")
                                        tgt = T.cast(ngrp - r0 + T.uint32(1), "int32")
                                        idx[0] = T.simd.vadd(
                                            T.simd.vci(0, "int32"), T.simd.vci(0, "int32"), all_i32
                                        )
                                        best[0] = bigv
                                        for hh in tuple(range(2)):
                                            for pp in tuple(range(2)):
                                                cand[0] = T.simd.vadd(
                                                    idx[0],
                                                    T.simd.vdup(
                                                        T.int32(128 * hh + pp), "int32"
                                                    ),
                                                    all_i32,
                                                )
                                                cand[0] = T.simd.vsel(
                                                    cand[0],
                                                    bigv,
                                                    T.simd.vcmps(
                                                        T.reinterpret(
                                                            "int32x64",
                                                            T.simd.vld(hist[2 * hh + pp, 0]),
                                                        ),
                                                        tgt,
                                                        all_i32,
                                                        "ge",
                                                    ),
                                                )
                                                best[0] = T.simd.vmin(best[0], cand[0], all_i32)
                                        best[0] = T.simd.vdupv(
                                            T.simd.vcmin(best[0], all_i32), all_i32, "POS_LOWEST"
                                        )
                                        T.simd.vsts(bst[0], best[0], vl1, extent=1)
                                        T.simd.mem_bar("VS_ALL")
                                    b_star = T.cast(bst[0], "uint32")
                                    cum_bs = hist[
                                        2 * (b_star // 128) + (b_star % 2), (b_star % 128) // 2
                                    ]
                                    # cum_at(b) is 0 for b < 0: clamp the index so a b* == 0 row
                                    # never forms a negative / wrapped address (L0-09).
                                    bprev = T.if_then_else(
                                        b_star == 0, b_star, b_star - T.uint32(1)
                                    )
                                    cum_prev = T.if_then_else(
                                        b_star == 0,
                                        T.uint32(0),
                                        hist[
                                            2 * (bprev // 128) + (bprev % 2),
                                            (bprev % 128) // 2,
                                        ],
                                    )
                                    above = ngrp - cum_bs
                                    cbin = cum_bs - cum_prev
                                    new_r = r0 - above
                                    st[0] = new_r
                                    st[1] = st[1] | (b_star << shift)
                                    if d == digits - 1:
                                        st[4] = st[1]
                                        st[3] = T.uint32(1)
                                    else:
                                        if new_r == cbin:
                                            # E3: the remaining rank is the whole bin, so the
                                            # threshold is that bin's smallest key.
                                            st[4] = st[1]
                                            st[3] = T.uint32(1)

                        # ---- mask pass: one read plus one write (E1) ----
                        # The threshold is built in the block scope: a scalar UB load plus a
                        # bitcast does not lower inside a vector frame (verified).
                        thr_f = thr_value_of(st[4])
                        for ti in T.Pipelined(slots, num_stages=3):
                            ni = T.min(R, vocab - ti * R)
                            T.copy(x[base + ti * R : base + ti * R + ni], x_ub[ti % 2, 0:ni])
                            with T.SimdVF():
                                all_b = T.simd.pset(bits, "PAT_ALL")
                                negv = T.simd.vdup(
                                    T.reinterpret(
                                        T.uint16(neg_inf_bits) if bits == 16
                                        else T.uint32(neg_inf_bits),
                                        dtype,
                                    ),
                                    dtype,
                                )
                                for j in T.serial(R // lanes):
                                    v = T.simd.vld(x_ub[ti % 2, j * lanes])
                                    keep = T.simd.vcmps(v, thr_f, all_b, "ge")
                                    # mask ? value : -inf  (value stays in src0)
                                    T.simd.vsts(
                                        o_ub[j * lanes], T.simd.vsel(v, negv, keep), all_b
                                    )
                            T.copy(o_ub[0:ni], out[base + ti * R : base + ti * R + ni])

            return main

        def _build_resident():
            @T.prim_func
            def main(
                x: T.Tensor((n,), dtype),
                k: T.Tensor((batch,), "int32"),
                out: T.Tensor((n,), dtype),
            ):
                with T.Kernel(batch) as bx:
                    x_ub = T.alloc_shared((2, R), dtype)
                    row_ub = T.alloc_shared((max(tres, 1), R), dtype)
                    if use_planes:
                        low_ub = T.alloc_shared((max(plane_len, 1),), "uint8")
                        high_ub = T.alloc_shared((max(plane_len, 1),), "uint8")
                    hist = T.alloc_shared((4, 64), "uint32")
                    st = T.alloc_shared((8,), "uint32")
                    kmax_ub = T.alloc_shared((lanes,), key_dtype)
                    bst = T.alloc_shared((1,), "int32")
                    base = bx * vocab
                    kk = k[bx]

                    if kk >= vocab:
                        # ---- k >= V: copy the row through, one read plus one write ----
                        for ti in T.Pipelined(slots, num_stages=_NUM_STAGES):
                            ni = T.min(R, vocab - ti * R)
                            T.copy(x[base + ti * R : base + ti * R + ni], x_ub[ti % 2, 0:ni])
                            T.copy(x_ub[ti % 2, 0:ni], out[base + ti * R : base + ti * R + ni])
                    else:
                        st[0] = T.cast(kk, "uint32")           # remaining rank r
                        st[1] = T.uint32(0)                    # settled key prefix
                        st[3] = T.uint32(0)                    # done flag
                        # Row-max slot (E2).  It is zeroed from a frame: T.clear only lowers
                        # for 32-bit UB buffers (a uint16/uint8 fill fails in codegen).
                        with T.SimdVF():
                            zk = T.simd.vdup(zero_key, key_dtype)
                            all_key = T.simd.pset(bits, "PAT_ALL")
                            T.simd.vsts(kmax_ub[0], zk, all_key)

                        for d in tuple(range(digits)) if not _ABLATE_D0 else ():
                            shift = 8 * (digits - 1 - d)
                            if _ABLATE_D1 and d > 0:
                                continue
                            if st[3] == 0:
                                T.clear(hist)
                                # Region 0 walks the resident tiles, region 1 streams the tail.
                                # ``region`` is a Python int, so this body is emitted twice from
                                # one source, with the buffer choice resolved at trace time.
                                for r0, rn, is_res, is_full, ni, ngroups in REGION_TILES:
                                    for tk in T.Pipelined(rn, num_stages=_NUM_STAGES):
                                        ti = r0 + tk
                                        # A resident tile is already in UB from the first pass;
                                        # everything else is (re)loaded into the staging slot.
                                        if ((not is_res) or d == 0) and not (use_planes and d > 0):
                                            T.copy(
                                                x[base + ti * R : base + ti * R + ni],
                                                x_ub[tk % 2, 0:ni],
                                            )
                                        if d == 0 or not is_res:
                                            vz = x_ub
                                            vr = tk % 2
                                        else:
                                            vz = row_ub
                                            vr = ti
                                        with T.SimdVF():
                                            all_key = T.simd.pset(bits, "PAT_ALL")
                                            all_b8 = T.simd.pset(8, "PAT_ALL")
                                            all_b32 = T.simd.pset(32, "PAT_ALL")
                                            h16 = T.simd.alloc_local([2], "uint16")
                                            kmaxv = T.simd.alloc_local([1], key_dtype)
                                            kx = T.simd.alloc_local([nreg], key_dtype)
                                            hx = T.simd.alloc_local([nreg], key_dtype)
                                            zerov = T.simd.vdup(zero_key, key_dtype)
                                            one_key = T.simd.vdup(
                                                T.uint16(1) if bits == 16 else T.uint32(1),
                                                key_dtype,
                                            )
                                            one8 = T.simd.vdup(T.uint8(1), "uint8")
                                            sign_v = T.simd.vdup(
                                                T.uint16(sign) if bits == 16 else T.uint32(sign),
                                                key_dtype,
                                            )
                                            ones_v = T.simd.vdup(
                                                T.uint16(key_max) if bits == 16
                                                else T.uint32(key_max),
                                                key_dtype,
                                            )
                                            mag_v = T.simd.vdup(
                                                T.uint16(mag_mask) if bits == 16
                                                else T.uint32(mag_mask),
                                                key_dtype,
                                            )
                                            inf_c = (
                                                T.uint16(inf_bits) if bits == 16
                                                else T.uint32(inf_bits)
                                            )
                                            h16[0] = T.simd.vdup(T.uint16(0), "uint16")
                                            h16[1] = T.simd.vdup(T.uint16(0), "uint16")
                                            kmaxv[0] = zerov
                                            # r5 trim: loop-invariant winner-bin byte in a register
                                            # (see the stream program's comment).
                                            star8 = T.simd.alloc_local([1], "uint8")
                                            if d > 0 and bits == 16:
                                                star8[0] = T.simd.vdup(
                                                    T.cast(
                                                        (st[1] >> T.uint32(shift + 8))
                                                        & T.uint32(0xFF),
                                                        "uint8",
                                                    ),
                                                    "uint8",
                                                )
                                            if d > 0 and bits != 16:
                                                pmask = key_max ^ ((1 << (shift + 8)) - 1)
                                                pm = T.simd.vdup(
                                                    T.cast(T.uint32(pmask), key_dtype), key_dtype
                                                )
                                                pv = T.simd.vdup(
                                                    T.cast(
                                                        st[1] & T.uint32(pmask), key_dtype
                                                    ),
                                                    key_dtype,
                                                )
                                            for g in T.serial(ngroups):
                                                gb = g * GROUP
                                                m8 = all_b8 if is_full else T.simd.update_mask(
                                                    T.max(0, T.min(GROUP, ni - gb)), 8
                                                )
                                                # r6 D3: gpt2 tier -- d=1 reads the key-byte
                                                # planes d=0 stored; no key_xform, no plane ladder.
                                                if use_planes and d > 0:
                                                    pb = T.simd.vld(low_ub[ti * R + gb])
                                                    pbh = T.simd.vld(high_ub[ti * R + gb])
                                                    if is_full:
                                                        filt = T.simd.vcmp(pbh, star8[0], all_b8, "eq")
                                                    else:
                                                        filt = T.simd.pand(
                                                            m8,
                                                            T.simd.vcmp(pbh, star8[0], all_b8, "eq"),
                                                            all_b8,
                                                        )
                                                else:
                                                    for r in tuple(range(nreg)):
                                                        v = T.simd.vld(vz[vr, gb + r * lanes])
                                                        if d == 0:
                                                            if is_res:
                                                                # keep the row resident: the value
                                                                # register is already loaded, so
                                                                # the store is one more vsts.
                                                                T.simd.vsts(
                                                                    row_ub[ti, gb + r * lanes],
                                                                    v,
                                                                    all_key,
                                                                )
                                                        kb = T.reinterpret(key_vec, v)
                                                        kx[r] = key_xform(
                                                            kb,
                                                            sign_v=sign_v,
                                                            ones_v=ones_v,
                                                            mag_v=mag_v,
                                                            inf_c=inf_c,
                                                            all_key=all_key,
                                                            signed_vec=key_signed_vec,
                                                        )
                                                        if d == 0:
                                                            if is_full:
                                                                kmaxv[0] = T.simd.vmax(
                                                                    kmaxv[0], kx[r], all_key
                                                                )
                                                            else:
                                                                pk = T.simd.update_mask(
                                                                    T.max(
                                                                        0,
                                                                        T.min(
                                                                            lanes,
                                                                            ni - gb - r * lanes,
                                                                        ),
                                                                    ),
                                                                    bits,
                                                                )
                                                                kmaxv[0] = T.simd.vmax(
                                                                    kmaxv[0],
                                                                    T.simd.vsel(kx[r], zerov, pk),
                                                                    all_key,
                                                                )
                                                    if bits == 16:
                                                        pb = plane16(kx[0], kx[1], shift)
                                                    else:
                                                        pb = plane32(
                                                            kx[0], kx[1], kx[2], kx[3], shift
                                                        )
                                                    if d == 0:
                                                        filt = m8
                                                    elif bits == 16:
                                                        # d == 1 is the last 16-bit digit: the settled prefix is exactly the
                                                        # high byte of the key, so the filter "high byte == winner bin" is
                                                        # built once as the key's high-byte plane plus one b8 compare, instead
                                                        # of the per-register vand/vcmp/vsel ladder (3 ops x 2 registers) and
                                                        # its own plane ladder.  Identical predicate to
                                                        # (key & 0xFF00) == (st[1] & 0xFF00).
                                                        pbh = plane16(kx[0], kx[1], shift + 8)
                                                        if is_full:
                                                            filt = T.simd.vcmp(pbh, star8[0], all_b8, "eq")
                                                        else:
                                                            filt = T.simd.pand(
                                                                m8,
                                                                T.simd.vcmp(pbh, star8[0], all_b8, "eq"),
                                                                all_b8,
                                                            )
                                                    else:
                                                        # (key & pmask) == (prefix & pmask), landed as a 256-lane b8 predicate
                                                        # through the same vpack ladder as the data plane (no punpack, 9.1 R4).
                                                        for r in tuple(range(nreg)):
                                                            hx[r] = kx[r]
                                                        for r in tuple(range(nreg)):
                                                            hx[r] = T.simd.vsel(
                                                                one_key,
                                                                zerov,
                                                                T.simd.vcmp(
                                                                    T.simd.vand(hx[r], pm, all_key),
                                                                    pv,
                                                                    all_key,
                                                                    "eq",
                                                                ),
                                                            )
                                                        fp8 = plane32(hx[0], hx[1], hx[2], hx[3], 0)
                                                        if is_full:
                                                            filt = T.simd.vcmp(fp8, one8, all_b8, "eq")
                                                        else:
                                                            filt = T.simd.pand(
                                                                m8,
                                                                T.simd.vcmp(fp8, one8, all_b8, "eq"),
                                                                all_b8,
                                                            )

                                                if use_planes and d == 0:
                                                    T.simd.vsts(high_ub[ti * R + gb], pb, all_b8)
                                                    T.simd.vsts(low_ub[ti * R + gb], plane16(kx[0], kx[1], 0), all_b8)
                                                T.simd.chistv2(h16[0], pb, filt, bin=0)
                                                T.simd.chistv2(h16[1], pb, filt, bin=1)
                                            # Frame end: widen the u16 counters once and add
                                            # them into the UB cumulative counts.
                                            for j in tuple(range(2)):
                                                T.simd.vsts(
                                                    hist[2 * j, 0],
                                                    T.simd.vadd(
                                                        T.simd.vld(hist[2 * j, 0]),
                                                        T.simd.vcvt(h16[j], "uint32", part=0),
                                                        all_b32,
                                                    ),
                                                    all_b32,
                                                    extent=64,
                                                )
                                                T.simd.vsts(
                                                    hist[2 * j + 1, 0],
                                                    T.simd.vadd(
                                                        T.simd.vld(hist[2 * j + 1, 0]),
                                                        T.simd.vcvt(h16[j], "uint32", part=1),
                                                        all_b32,
                                                    ),
                                                    all_b32,
                                                    extent=64,
                                                )
                                            if d == 0:
                                                tmaxv = T.simd.vdupv(
                                                    T.simd.vcmax(kmaxv[0], all_key),
                                                    all_key,
                                                    "POS_LOWEST",
                                                )
                                                T.simd.vsts(
                                                    kmax_ub[0],
                                                    T.simd.vmax(
                                                        T.simd.vld(kmax_ub[0]),
                                                        tmaxv,
                                                        all_key,
                                                    ),
                                                    all_key,
                                                )
                                            T.simd.mem_bar("VS_ALL")

                                # ---- scalar section (one visit per round) ----
                                ngrp = hist[3, 63]              # cum(255) == this round's N_group
                                r0 = st[0]
                                if kk == 1:
                                    # E2: the first largest value is the row maximum.
                                    st[4] = T.cast(kmax_ub[0], "uint32")
                                    st[3] = T.uint32(1)
                                else:
                                    # Crossing search: b* = min b with cum(b) >= N_group-r+1.
                                    # vci has no unsigned overload (verified), so the ramp and
                                    # the search run in int32.
                                    with T.SimdVF():
                                        all_i32 = T.simd.pset(32, "PAT_ALL")
                                        vl1 = T.simd.pset(32, "PAT_VL1")
                                        idx = T.simd.alloc_local([1], "int32")
                                        cand = T.simd.alloc_local([1], "int32")
                                        best = T.simd.alloc_local([1], "int32")
                                        bigv = T.simd.vdup(T.int32(0x7FFFFFFF), "int32")
                                        tgt = T.cast(ngrp - r0 + T.uint32(1), "int32")
                                        idx[0] = T.simd.vadd(
                                            T.simd.vci(0, "int32"), T.simd.vci(0, "int32"), all_i32
                                        )
                                        best[0] = bigv
                                        for hh in tuple(range(2)):
                                            for pp in tuple(range(2)):
                                                cand[0] = T.simd.vadd(
                                                    idx[0],
                                                    T.simd.vdup(T.int32(128 * hh + pp), "int32"),
                                                    all_i32,
                                                )
                                                cand[0] = T.simd.vsel(
                                                    cand[0],
                                                    bigv,
                                                    T.simd.vcmps(
                                                        T.reinterpret(
                                                            "int32x64",
                                                            T.simd.vld(hist[2 * hh + pp, 0]),
                                                        ),
                                                        tgt,
                                                        all_i32,
                                                        "ge",
                                                    ),
                                                )
                                                best[0] = T.simd.vmin(best[0], cand[0], all_i32)
                                        best[0] = T.simd.vdupv(
                                            T.simd.vcmin(best[0], all_i32), all_i32, "POS_LOWEST"
                                        )
                                        T.simd.vsts(bst[0], best[0], vl1, extent=1)
                                        T.simd.mem_bar("VS_ALL")
                                    b_star = T.cast(bst[0], "uint32")
                                    cum_bs = hist[
                                        2 * (b_star // 128) + (b_star % 2), (b_star % 128) // 2
                                    ]
                                    bprev = T.if_then_else(
                                        b_star == 0, b_star, b_star - T.uint32(1)
                                    )
                                    cum_prev = T.if_then_else(
                                        b_star == 0,
                                        T.uint32(0),
                                        hist[
                                            2 * (bprev // 128) + (bprev % 2),
                                            (bprev % 128) // 2,
                                        ],
                                    )
                                    above = ngrp - cum_bs
                                    cbin = cum_bs - cum_prev
                                    new_r = r0 - above
                                    st[0] = new_r
                                    st[1] = st[1] | (b_star << shift)
                                    if d == digits - 1:
                                        st[4] = st[1]
                                        st[3] = T.uint32(1)
                                    else:
                                        if new_r == cbin:
                                            st[4] = st[1]
                                            st[3] = T.uint32(1)

                        # ---- mask pass: a resident tile only needs the write ----
                        thr_f = thr_value_of(st[4])
                        for r0, rn, is_res, is_full, ni, ngroups in (
                            REGION_TILES if not _ABLATE_MASK else ()
                        ):
                            for tk in T.Pipelined(rn, num_stages=_NUM_STAGES):
                                ti = r0 + tk
                                if not is_res:
                                    T.copy(
                                        x[base + ti * R : base + ti * R + ni],
                                        x_ub[tk % 2, 0:ni],
                                    )
                                if is_res:
                                    vz = row_ub
                                    vr = ti
                                else:
                                    vz = x_ub
                                    vr = tk % 2
                                with T.SimdVF():
                                    all_b = T.simd.pset(bits, "PAT_ALL")
                                    negv = T.simd.vdup(
                                        T.reinterpret(
                                            T.uint16(neg_inf_bits) if bits == 16
                                            else T.uint32(neg_inf_bits),
                                            dtype,
                                        ),
                                        dtype,
                                    )
                                    for j in T.serial(R // lanes):
                                        if _MASK_FILL:
                                            T.simd.vsts(vz[vr, j * lanes], negv, all_b)
                                        else:
                                            v = T.simd.vld(vz[vr, j * lanes])
                                            keep = T.simd.vcmps(v, thr_f, all_b, "ge")
                                            # mask ? value : -inf  (value stays in src0)
                                            T.simd.vsts(
                                                vz[vr, j * lanes],
                                                T.simd.vsel(v, negv, keep),
                                                all_b,
                                            )
                                T.copy(
                                    vz[vr, 0:ni],
                                    out[base + ti * R : base + ti * R + ni],
                                )

            return main

        # One program is built and compiled; the other never reaches codegen.
        program = _build_resident() if use_resident else _build_stream()
        return tilelang.compile(program, target="ascend", out_idx=[])

    return _top_k_mask_func


# --------------------------------------------------------------------------- #
# L0-04 histogram probe (DESIGN.md 8.3): the plane ladder + ``chistv2`` bin map +
# prefix filter, per digit round.  It reuses the shipped ``key_xform`` /
# ``plane16`` / ``plane32`` helpers, so what it checks is what the kernel runs;
# the surrounding state machine (b*, r, prefix) is covered end-to-end by L0-09 /
# L0-15 and by the k sweep of every layer.
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=8)
def _build_hist_probe(vocab: int, dtype: str):
    """One row, one tile: dump the 256 bin cumulative counts and group 0's byte plane per round."""
    dtype = _dtype_name(dtype)
    vocab = int(vocab)
    itemsize = _TORCH_DTYPES[dtype].itemsize
    bits = 8 * itemsize
    digits = bits // 8
    lanes = 256 // itemsize
    key_dtype = "uint16" if bits == 16 else "uint32"
    key_vec = "uint16x128" if bits == 16 else "uint32x64"
    # r5 trim: the signed view of the same register for the sign-bit test.
    key_signed_vec = "int16x128" if bits == 16 else "int32x64"
    nreg = GROUP // lanes
    sign = 1 << (bits - 1)
    key_max = (1 << bits) - 1
    mag_mask = sign - 1
    inf_bits = _INF_BITS[dtype]
    zero_key = T.uint16(0) if bits == 16 else T.uint32(0)
    R = _THREADS * (_VECTOR_ACCESS_BYTES // itemsize)
    groups = R // GROUP
    assert 0 < vocab <= R, f"the probe holds one tile, and V = {vocab} / tile = {R}"

    @T.prim_func
    def main(
        x: T.Tensor((vocab,), dtype),
        prefixes: T.Tensor((digits,), "uint32"),
        hist_out: T.Tensor((digits * 256,), "uint32"),
        plane_out: T.Tensor((digits * 256,), "uint8"),
    ):
        with T.Kernel(1) as bx:
            x_ub = T.alloc_shared((R,), dtype)
            hist = T.alloc_shared((4, 64), "uint32")
            pbuf = T.alloc_shared((GROUP,), "uint8")
            pfx_ub = T.alloc_shared((digits,), "uint32")
            T.copy(x[0:vocab], x_ub[0:vocab])
            T.copy(prefixes, pfx_ub)
            for d in tuple(range(digits)):
                shift = 8 * (digits - 1 - d)
                T.clear(hist)
                with T.SimdVF():
                    all_key = T.simd.pset(bits, "PAT_ALL")
                    all_b8 = T.simd.pset(8, "PAT_ALL")
                    all_b32 = T.simd.pset(32, "PAT_ALL")
                    h16 = T.simd.alloc_local([2], "uint16")
                    kx = T.simd.alloc_local([nreg], key_dtype)
                    hx = T.simd.alloc_local([nreg], key_dtype)
                    zerov = T.simd.vdup(zero_key, key_dtype)
                    one_key = T.simd.vdup(
                        T.uint16(1) if bits == 16 else T.uint32(1), key_dtype
                    )
                    one8 = T.simd.vdup(T.uint8(1), "uint8")
                    sign_v = T.simd.vdup(
                        T.uint16(sign) if bits == 16 else T.uint32(sign), key_dtype
                    )
                    ones_v = T.simd.vdup(
                        T.uint16(key_max) if bits == 16 else T.uint32(key_max), key_dtype
                    )
                    mag_v = T.simd.vdup(
                        T.uint16(mag_mask) if bits == 16 else T.uint32(mag_mask), key_dtype
                    )
                    inf_c = T.uint16(inf_bits) if bits == 16 else T.uint32(inf_bits)
                    h16[0] = T.simd.vdup(T.uint16(0), "uint16")
                    h16[1] = T.simd.vdup(T.uint16(0), "uint16")
                    if d > 0:
                        pmask = key_max ^ ((1 << (shift + 8)) - 1)
                        pm = T.simd.vdup(T.cast(T.uint32(pmask), key_dtype), key_dtype)
                        pv = T.simd.vdup(
                            T.cast(pfx_ub[d] & T.uint32(pmask), key_dtype), key_dtype
                        )
                    for g in T.serial(groups):
                        gb = g * GROUP
                        m8 = T.simd.update_mask(T.max(0, T.min(GROUP, vocab - gb)), 8)
                        for r in tuple(range(nreg)):
                            kb = T.reinterpret(key_vec, T.simd.vld(x_ub[gb + r * lanes]))
                            kx[r] = key_xform(
                                kb,
                                sign_v=sign_v,
                                ones_v=ones_v,
                                mag_v=mag_v,
                                inf_c=inf_c,
                                all_key=all_key,
                                signed_vec=key_signed_vec,
                            )
                        if bits == 16:
                            pb = plane16(kx[0], kx[1], shift)
                        else:
                            pb = plane32(kx[0], kx[1], kx[2], kx[3], shift)
                        if g == 0:
                            T.simd.vsts(pbuf[0], pb, all_b8)
                        if d == 0:
                            filt = m8
                        else:
                            for r in tuple(range(nreg)):
                                hx[r] = T.simd.vsel(
                                    one_key,
                                    zerov,
                                    T.simd.vcmp(
                                        T.simd.vand(kx[r], pm, all_key), pv, all_key, "eq"
                                    ),
                                )
                            if bits == 16:
                                fp8 = plane16(hx[0], hx[1], 0)
                            else:
                                fp8 = plane32(hx[0], hx[1], hx[2], hx[3], 0)
                            filt = T.simd.pand(
                                m8, T.simd.vcmp(fp8, one8, all_b8, "eq"), all_b8
                            )
                        T.simd.chistv2(h16[0], pb, filt, bin=0)
                        T.simd.chistv2(h16[1], pb, filt, bin=1)
                    for j in tuple(range(2)):
                        T.simd.vsts(
                            hist[2 * j, 0],
                            T.simd.vadd(
                                T.simd.vld(hist[2 * j, 0]),
                                T.simd.vcvt(h16[j], "uint32", part=0),
                                all_b32,
                            ),
                            all_b32,
                            extent=64,
                        )
                        T.simd.vsts(
                            hist[2 * j + 1, 0],
                            T.simd.vadd(
                                T.simd.vld(hist[2 * j + 1, 0]),
                                T.simd.vcvt(h16[j], "uint32", part=1),
                                all_b32,
                            ),
                            all_b32,
                            extent=64,
                        )
                    T.simd.mem_bar("VS_ALL")
                for j in tuple(range(4)):
                    T.copy(hist[j, 0:64], hist_out[d * 256 + j * 64 : d * 256 + (j + 1) * 64])
                T.copy(pbuf, plane_out[d * 256 : (d + 1) * 256])

    return tilelang.compile(main, target="ascend", out_idx=[-2, -1])


def _key_bits_cpu(values: torch.Tensor) -> torch.Tensor:
    """CPU order-preserving key of a float row, as int64 (NaN -> all ones)."""
    if values.dtype == torch.float32:
        raw = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        width = 32
    else:
        raw = values.view(torch.int16).to(torch.int64) & 0xFFFF
        width = 16
    sign = 1 << (width - 1)
    mag = raw & (sign - 1)
    inf = _INF_BITS[_dtype_name(values.dtype)]
    key = torch.where(raw < sign, raw ^ sign, raw ^ (sign * 2 - 1))
    return torch.where(mag > inf, torch.full_like(key, sign * 2 - 1), key)


def _cpu_radix_trace(values: torch.Tensor, k: int):
    """Per-round (entering prefix, cumulative histogram, group-0 byte plane) of the design."""
    keys = _key_bits_cpu(values)
    vocab = int(values.numel())
    itemsize = values.element_size()
    bits = 8 * itemsize
    digits = bits // 8
    key_max = (1 << bits) - 1
    prefix, rank = 0, int(k)
    rounds = []
    for d in range(digits):
        shift = 8 * (digits - 1 - d)
        pmask = key_max ^ ((1 << (shift + 8)) - 1)
        sel = (
            (keys & pmask) == (prefix & pmask)
            if d > 0
            else torch.ones_like(keys, dtype=torch.bool)
        )
        digits_of = (keys >> shift) & 0xFF
        counts = torch.bincount(digits_of[sel], minlength=256).to(torch.int64)
        cum = torch.cumsum(counts, 0)
        n_group = int(cum[255])
        b_star = int(torch.nonzero(cum >= n_group - rank + 1)[0])
        above = n_group - int(cum[b_star])
        prefix = prefix | (b_star << shift)
        rank = rank - above
        rounds.append(
            {
                "prefix_in": rounds[-1]["prefix_out"] if rounds else 0,
                "prefix_out": prefix,
                "cum": cum,
                "plane": digits_of[:GROUP].to(torch.int64),
            }
        )
    return rounds


def check_hist_probe(vocab: int, dtype: str, k: int, seed: int = 5) -> None:
    """L0-04: per-round 256 bin cumulative counts and the group-0 byte plane vs the CPU."""
    torch.manual_seed(seed)
    row = torch.randn(vocab, dtype=getattr(torch, dtype))
    rounds = _cpu_radix_trace(row, k)
    prefixes = torch.tensor(
        [r["prefix_in"] for r in rounds], dtype=torch.int64
    ).to(torch.uint32)
    kern = _build_hist_probe(vocab, dtype)
    hist, plane = kern(
        row.to("npu").view(-1), prefixes.to("npu")
    )
    hist = hist.cpu().view(torch.int32).to(torch.int64)
    plane = plane.cpu().to(torch.int64)
    for d, rnd in enumerate(rounds):
        got = torch.zeros(256, dtype=torch.int64)
        for b in range(256):
            got[b] = hist[d * 256 + 64 * (2 * (b // 128) + (b % 2)) + (b % 128) // 2]
        assert torch.equal(got, rnd["cum"]), (
            f"{dtype} V={vocab} k={k} round {d}: cumulative histogram mismatch "
            f"({int((got != rnd['cum']).sum())} of 256 bins)"
        )
        active = min(GROUP, vocab)
        assert torch.equal(plane[d * 256 : d * 256 + active], rnd["plane"][:active]), (
            f"{dtype} V={vocab} k={k} round {d}: byte plane mismatch"
        )


# --------------------------------------------------------------------------- #
# Layered precision suite (DESIGN.md 8.3): L0 gate, L1 manifest rows, L2 wide rows,
# boundary.  Every case runs the kernel on the device and compares bit-exactly with
# ``golden_top_k_mask``; L0/L1 failures block, L2/boundary only warn.
# --------------------------------------------------------------------------- #
_CASES = []
_MAX_DIFF = {"mask": 0, "bit": 0}


def _make_x(batch, vocab, dtype, rows, seed):
    td = _TORCH_DTYPES[_dtype_name(dtype)]
    if rows is None:
        torch.manual_seed(seed)
        return torch.randn(batch, vocab, dtype=td, device="npu")
    assert len(rows) == batch, f"{len(rows)} rows for B={batch}"
    assert all(len(r) == vocab for r in rows), "row width != vocab"
    return torch.tensor(rows, dtype=td, device="npu")


def _diff_stats(got, want, logits):
    """(number of mask positions that differ, number of differing output bit patterns)."""
    taken, kept = got != -_INF, want != -_INF
    mask_diff = int((taken != kept).sum())
    bits, _ = _bit_view(got)
    bit_diff = int((got.view(bits) != want.view(bits)).sum())
    return mask_diff, bit_diff


def run_case(level, name, batch, vocab, dtype, k_list, seed=0, rows=None, twice=False):
    """Build, launch and bit-compare one specialization; record the outcome."""
    detail, ok = "", True
    try:
        assert len(k_list) == batch, f"{len(k_list)} k values for B={batch}"
        plan = top_k_mask_plan(batch, vocab, dtype)
        kern = _top_k_mask_kernel(batch, vocab, dtype)(
            block_size=plan["block_size"], slots=plan["slots"]
        )
        x = _make_x(batch, vocab, dtype, rows, seed)
        k = torch.tensor(k_list, dtype=torch.int32, device="npu")
        out = torch.empty_like(x)
        kern(x.view(-1), k, out.view(-1))
        torch.npu.synchronize()
        got, xc = out.cpu(), x.cpu()
        want = golden_top_k_mask(xc, k.cpu())
        mask_diff, bit_diff = _diff_stats(got, want, xc)
        compare_masked(got, want, xc)
        if twice:
            out2 = torch.empty_like(x)
            kern(x.view(-1), k, out2.view(-1))
            torch.npu.synchronize()
            bits, _ = _bit_view(out)
            assert torch.equal(out2.cpu().view(bits), got.view(bits)), (
                "the same input produced two different outputs (pipeline hazard)"
            )
        detail = (
            f"slots={plan['slots']} mask_diff={mask_diff} bit_diff={bit_diff} "
            f"kept={[int(c) for c in (got != -_INF).sum(-1)]}"
        )
        _MAX_DIFF["mask"] = max(_MAX_DIFF["mask"], mask_diff)
        _MAX_DIFF["bit"] = max(_MAX_DIFF["bit"], bit_diff)
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, not raised
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
    _CASES.append({"level": level, "name": name, "ok": ok, "detail": detail})
    print(f"  {name:<8} {'pass' if ok else 'FAIL'}  {_dtype_name(dtype):<9} "
          f"B={batch:<3} V={vocab:<7} k={k_list[:4]}{'...' if len(k_list) > 4 else ''}  {detail}",
          flush=True)
    return ok


def expect_refusal(level, name, fn, exc_type=ValueError):
    """A host-side refusal must raise before any kernel is built."""
    try:
        fn()
    except exc_type as exc:
        _CASES.append({"level": level, "name": name, "ok": True, "detail": str(exc)})
        print(f"  {name:<8} pass  refusal: {exc}", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        _CASES.append(
            {"level": level, "name": name, "ok": False, "detail": f"wrong type {type(exc).__name__}"}
        )
        print(f"  {name:<8} FAIL  wrong exception {type(exc).__name__}: {exc}", flush=True)
        return False
    _CASES.append({"level": level, "name": name, "ok": False, "detail": "no refusal"})
    print(f"  {name:<8} FAIL  expected {exc_type.__name__}, nothing raised", flush=True)
    return False


def check_structure(level, name, fn):
    """A structural assertion (generated code shape) that is recorded like a case."""
    ok, detail = True, ""
    try:
        detail = fn() or "ok"
    except Exception as exc:  # noqa: BLE001
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
    _CASES.append({"level": level, "name": name, "ok": ok, "detail": detail})
    print(f"  {name:<8} {'pass' if ok else 'FAIL'}  structural  {detail}", flush=True)
    return ok


def _simd_vf_bodies(src):
    """(name, body) of every emitted ``__simd_vf__`` function in the generated source."""
    bodies = []
    for m in re.finditer(r"__simd_vf__ inline void (\w+)\(([^)]*)\) \{", src):
        start = m.end()
        end = src.find("\n}\n", start)
        if end < 0:
            raise AssertionError(f"unterminated VF body {m.group(1)}")
        bodies.append((m.group(1), src[start:end]))
    return bodies


def _vf_structure_check():
    """L0-13 / R14: the 256-element group loop must stay a runtime loop.

    A statically expanded group loop (the fused_topk failure mode: 16032 B VF stack) makes
    the emitted ``__simd_vf__`` body grow with ``groups``.  Two builds of the same dtype
    with 25 and 32 slots (the widest legal 16-bit row) are compared: both have the same
    resident/stream region structure, so the only difference is the stream length.  The
    body may differ by folded constants, never by size, and each digit frame must still
    hold exactly one group loop and at most two histogram instructions.

    Round 1 note (UB row residency): the comparison moved from 1-vs-25 slots to 25-vs-32
    slots because a fully resident single-slot row emits one region while a row wider than
    UB emits two (resident + stream).  That is a structural difference, not unrolling; the
    anti-unroll assertions (exactly one ``g`` loop, at most two ``chistv2``, no body over
    33000 B) carry the invariant across every emitted body.
    """
    # Resident program (batch = 1 < _RESIDENT_MAX_BATCH).
    narrow = _top_k_mask_kernel(1, 201088, "bfloat16")(block_size=8192, slots=25)
    wide = _top_k_mask_kernel(1, 262144, "bfloat16")(block_size=8192, slots=32)
    lo_bodies = _simd_vf_bodies(narrow.get_kernel_source())
    hi_bodies = _simd_vf_bodies(wide.get_kernel_source())
    assert lo_bodies, "no __simd_vf__ body in the generated source"
    assert [n for n, _ in lo_bodies] == [n for n, _ in hi_bodies], (
        f"VF function list changed: {[n for n, _ in lo_bodies]} vs {[n for n, _ in hi_bodies]}"
    )
    # r6 note (low-occupancy retile): the internal tile R is 16384 on the resident
    # 16-bit low-occupancy tier, so the group-loop bound is R // GROUP (64) instead of 32.
    # The invariant is anti-unroll (one runtime ``g`` loop per body, static body size), not
    # the literal bound, so the checks below match the bound by pattern and only require it
    # to be a runtime loop.
    group_loop = re.compile(r"for \(int32_t g = 0; g < \d+; \+\+g\)")
    for (name, lo), (_, hi) in zip(lo_bodies, hi_bodies):
        assert len(hi) <= len(lo) * 1.25 + 200, (
            f"{name} body grew with the slot count ({len(lo)} -> {len(hi)}): unrolled?"
        )
        assert len(group_loop.findall(lo)) <= 1, f"{name}: group loop copied"
        assert lo.count("chistv2") <= 2, f"{name}: per-group histogram copied"
    assert any(group_loop.search(b) for _, b in lo_bodies), (
        "the 256-element group loop is not a runtime loop"
    )
    assert max(len(b) for _, b in lo_bodies) < 33000, "a VF body is suspiciously large"
    # Stream program (batch = 50 >= _RESIDENT_MAX_BATCH): same anti-unroll invariants.
    # r5 note (full-tile / tail-tile split): the stream program now emits one digit frame
    # per *tile variant*, and a single-slot row (slots = 1) has no complete tile at all, so
    # it carries one variant where a multi-slot row carries two.  That is the same kind of
    # structural difference r4 recorded for the region loops, not unrolling, so the pair is
    # now 25-vs-32 slots (both split) and the anti-unroll assertions are unchanged.
    lo = _top_k_mask_kernel(50, 201088, "bfloat16")(block_size=8192, slots=25)
    hi = _top_k_mask_kernel(50, 262144, "bfloat16")(block_size=8192, slots=32)
    lo_bodies = _simd_vf_bodies(lo.get_kernel_source())
    hi_bodies = _simd_vf_bodies(hi.get_kernel_source())
    assert lo_bodies, "no __simd_vf__ body in the stream program"
    assert [n for n, _ in lo_bodies] == [n for n, _ in hi_bodies], (
        f"stream VF function list changed: {[n for n, _ in lo_bodies]} vs "
        f"{[n for n, _ in hi_bodies]}"
    )
    for (name, lo_body), (_, hi_body) in zip(lo_bodies, hi_bodies):
        assert len(hi_body) <= len(lo_body) * 1.25 + 200, (
            f"{name} stream body grew with the slot count ({len(lo_body)} -> "
            f"{len(hi_body)}): unrolled?"
        )
    for _name, body in hi_bodies:
        assert body.count("chistv2") <= 2, "stream digit frame lost its histogram count"

    return (
        f"{len(lo_bodies)} VF bodies, group loop runtime "
        f"(bound {'/'.join(sorted({m for _, b in lo_bodies for m in group_loop.findall(b)}))}), "
        f"largest {max(len(b) for _, b in lo_bodies)} B"
    )


def run_probe(level, name, vocab, dtype, k, seed=5):
    ok, detail = True, ""
    try:
        check_hist_probe(vocab, dtype, k, seed=seed)
        detail = "per-round cumulative histogram and byte plane match the CPU"
    except Exception as exc:  # noqa: BLE001
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
    _CASES.append({"level": level, "name": name, "ok": ok, "detail": detail})
    print(f"  {name:<8} {'pass' if ok else 'FAIL'}  {_dtype_name(dtype):<9} V={vocab:<7} "
          f"k={k}  {detail}", flush=True)
    return ok


def _special_rows(vocab):
    """Six rows of special values (both zeros, both infinities, NaN, repeats, two values)."""
    return [
        [0.0 if i % 2 == 0 else -0.0 for i in range(vocab)],
        [float("inf") if i % 3 else float("-inf") for i in range(vocab)],
        [float("nan") if i % 7 == 0 else float((i % 5) - 2) for i in range(vocab)],
        [1.5] * vocab,
        [2.0 if i % 3 == 0 else -2.0 for i in range(vocab)],
        [float(vocab - i) for i in range(vocab)],
    ]


def run_L0():
    """DESIGN.md 8.3 L0-01 .. L0-15: the blocking gate."""
    print("[L0] gate cases (DESIGN 8.3)", flush=True)

    # L0-01: minimal shapes, slots = 1, single-element rows, k > V.
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("L0", "L0-01", 1, 1, dtype, [1])
        run_case("L0", "L0-01", 1, 3, dtype, [3])
        run_case("L0", "L0-01", 1, 3, dtype, [9])

    # L0-02: one fp32 register (64 lanes), k == 1 fast path and k == V.
    run_case("L0", "L0-02", 2, 64, "float32", [1, 64])

    # L0-03: tail tiles / tail groups / non-32B-aligned row starts / k >= V.
    run_case("L0", "L0-03", 4, 999, "float16", [1, 3, 499, 1006])
    run_case("L0", "L0-03", 4, 999, "float32", [1, 3, 499, 1006])
    for dtype in ("bfloat16", "float16", "float32"):
        run_case("L0", "L0-03", 5, 4099, dtype, [1, 3, 2049, 4099, 4106])
    run_case("L0", "L0-03", 5, 50257, "float16", [1, 3, 25128, 50257, 50264])

    # L0-04: per-round 256-bin cumulative histogram + byte plane vs the CPU.
    for dtype in ("float16", "bfloat16", "float32"):
        run_probe("L0", "L0-04", 4096, dtype, 3)
        run_probe("L0", "L0-04", 4096, dtype, 4095)
    for dtype in ("float16", "bfloat16"):
        run_probe("L0", "L0-04", 8192, dtype, 4000)
        run_probe("L0", "L0-04", 4099, dtype, 7)
    run_probe("L0", "L0-04", 999, "float32", 5)

    # L0-05: vsel polarity and a threshold that sits on a tie (0.0 / 1.0 row).
    row = [0.0 if i % 4 == 0 else 1.0 for i in range(4096)]
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("L0", "L0-05", 2, 4096, dtype, [2048, 2049], rows=[row, row])

    # L0-06: determinism of the pipelined double buffer (same input twice).
    run_case("L0", "L0-06", 2, 4099, "float32", [7, 4098], twice=True)
    run_case("L0", "L0-06", 2, 50257, "float16", [1, 20000], twice=True)

    # L0-07: special values (zeros / infinities / NaN / repeats) on and off the tile.
    for dtype in ("float16", "bfloat16", "float32"):
        for vocab in (4096, 4099):
            rows = _special_rows(vocab)
            run_case("L0", "L0-07", 6, vocab, dtype, [1, 3, vocab // 2, vocab - 1, vocab, vocab + 7], rows=rows)

    # L0-08: k == V and k > V rows that carry NaNs (passthrough must keep the payloads).
    rows = [
        [float("nan") if i % 100 == 0 else float(i % 17) - 8.0 for i in range(4096)],
        [float("nan") if i % 100 == 0 else -float(i) for i in range(4096)],
    ]
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("L0", "L0-08", 2, 4096, dtype, [4096, 4103], rows=rows)

    # L0-09: tie-dense, all-equal, b_star == 0 (k = V-1), k = V-2, k = 1 on a negative row.
    for dtype in ("float16", "bfloat16", "float32"):
        rows = [
            [2.0 if i % 3 == 0 else -2.0 for i in range(4096)],
            [1.5] * 4096,
            [float(i) for i in range(4096)],
        ]
        run_case("L0", "L0-09", 3, 4096, dtype, [3, 1, 4095], rows=rows)
        run_case("L0", "L0-09", 2, 4096, dtype, [4094, 1],
                 rows=[[float(i) for i in range(4096)],
                       [-1.0 - float(i) for i in range(4096)]])

    # L0-10: row-width refusal before the kernel is built.
    expect_refusal("L0", "L0-10", lambda: top_k_mask_plan(1, 1 << 19, "bfloat16"))
    expect_refusal("L0", "L0-10", lambda: top_k_mask_plan(1, 131073, "float32"))

    # L0-11: manifest smoke row, three dtypes, mixed k paths in one kernel.
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("L0", "L0-11", 4, 32000, dtype, [1, 50, 32000, 32007])

    # L0-12: empty host-side input (the wrapper returns before the kernel is built).
    def _empty_forward():
        logits = torch.empty(0, 4096, dtype=torch.float32)
        plan = top_k_mask_plan(1, 4096, "float32")
        return plan, logits.numel()

    assert _empty_forward()[1] == 0
    run_case("L0", "L0-12", 1, 1, "float32", [1])
    expect_refusal("L0", "L0-12", lambda: top_k_mask_plan(0, 4096, "float32"))
    expect_refusal("L0", "L0-12", lambda: top_k_mask_plan(1, 0, "float32"))

    # L0-13: widest 16-bit manifest row compiles, and the group loop stays a runtime loop
    # (the __simd_vf__ body must be identical for slots = 1 and slots = 32).
    check_structure("L0", "L0-13", _vf_structure_check)
    run_case("L0", "L0-13", 2, 201088, "bfloat16", [64, 1])

    # L0-14: negative-only rows (the inverse map) and a negative finite threshold.
    for dtype in ("float16", "bfloat16", "float32"):
        rows = [
            [-1.0 if i % 2 == 0 else -2.0 for i in range(4096)],
            [float(i) - 1000.0 for i in range(4096)],
            [-float(i) - 0.5 for i in range(4096)],
        ]
        run_case("L0", "L0-14", 3, 4096, dtype, [1, 3, 2048], rows=rows)

    # L0-15: the row maximum on the first tile vs the last element (k == 1 row max path).
    for dtype in ("float16", "bfloat16", "float32"):
        torch.manual_seed(19)
        rows = torch.randn(2, 32000, dtype=_TORCH_DTYPES[dtype]).float().tolist()
        rows[0][0] = 100.0
        rows[1][-1] = 100.0
        run_case("L0", "L0-15", 2, 32000, dtype, [1, 1], rows=rows)
        run_case("L0", "L0-15", 1, 999, dtype, [1])
        run_case("L0", "L0-15", 1, 4099, dtype, [1])


def run_L1():
    """L1: the eight manifest workloads, row for row (mixed k, k == V, k > V)."""
    print("[L1] manifest workloads", flush=True)
    run_case("L1", "L1-man", 4, 32000, "float16", [1, 50, 32000, 32007], seed=1)
    run_case("L1", "L1-man", 4, 32000, "bfloat16", [1, 50, 32000, 32007], seed=2)
    run_case("L1", "L1-man", 4, 32000, "float32", [1, 50, 32000, 32007], seed=3)
    run_case("L1", "L1-llama", 50, 128256, "bfloat16", [1] * 50, seed=4)
    run_case("L1", "L1-llama", 50, 128256, "float32", [1] * 50, seed=5)
    run_case("L1", "L1-llama", 50, 128256, "bfloat16", [64] * 50, seed=6)
    run_case("L1", "L1-llama", 50, 128256, "float16", [256] * 50, seed=7)
    run_case("L1", "L1-llama", 50, 128256, "bfloat16", [256] * 50, seed=8)
    run_case("L1", "L1-qwen3", 20, 151936, "bfloat16", [128] * 20, seed=9)
    run_case("L1", "L1-gptoss", 50, 201088, "bfloat16", [64] * 50, seed=10)
    run_case("L1", "L1-gpt2", 17, 50257, "float16",
             [1, 2, 5, 10, 20, 32, 50, 64, 100, 200, 500, 1000, 4000, 16000, 50257, 51257, 3],
             seed=11)
    run_case("L1", "L1-dsv3", 17, 129280, "bfloat16",
             [1, 2, 5, 10, 20, 32, 50, 64, 100, 200, 500, 1000, 4000, 16000, 129280, 130280, 3],
             seed=12)


def run_L2():
    """L2 (non-blocking): widest rows, determinism at 32 slots, degenerate large rows."""
    print("[L2] wide rows and structural repeats (non-blocking)", flush=True)
    run_case("L2", "L2-wide", 2, 201088, "bfloat16", [1, 64], seed=21, twice=True)
    row = [1.5] * 201088
    run_case("L2", "L2-equal", 1, 201088, "bfloat16", [100800], rows=[row])
    torch.manual_seed(22)
    row = torch.randn(50257, dtype=torch.float16)
    row[::5] = float("nan")
    run_case("L2", "L2-nan", 1, 50257, "float16", [1000], rows=[row.tolist()])
    run_case("L2", "L2-cores", 56, 32000, "bfloat16", [64] * 56, seed=23)


def run_boundary():
    """Boundary (non-blocking): tile edges, the widest legal row, dtype extremes."""
    print("[boundary] edges (non-blocking)", flush=True)
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("boundary", "B-tiny", 3, 2, dtype, [1, 2, 7])
        run_case("boundary", "B-tile", 2, 4097 if dtype == "float32" else 8193, dtype, [1, 2])
    run_case("boundary", "B-fp32max", 1, 131072, "float32", [1], seed=31)
    expect_refusal("boundary", "B-refuse", lambda: top_k_mask_plan(1, 131073, "float32"))
    rows = [
        [65504.0] * 4096,
        [-65504.0] * 4096,
        [2.0**-24 if i % 2 else -(2.0**-24) for i in range(4096)],
        [float("nan")] * 4096,
    ]
    for dtype in ("float16", "bfloat16", "float32"):
        run_case("boundary", "B-extreme", 4, 4096, dtype, [1, 3, 2048, 4096], rows=rows)
    expect_refusal("boundary", "B-arg", lambda: top_k_mask_plan(1, 16, "float64"), TypeError)


def _summary(levels):
    for level in levels:
        rows = [r for r in _CASES if r["level"] == level]
        bad = [r for r in rows if not r["ok"]]
        print(f"[{level}] {len(rows)} cases, {len(rows) - len(bad)} passed, {len(bad)} failed",
              flush=True)
        for r in bad:
            print(f"    {r['name']} FAIL: {r['detail']}", flush=True)
    print(f"[diff] max mask_diff={_MAX_DIFF['mask']} max bit_diff={_MAX_DIFF['bit']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"]
    )
    args, _ = parser.parse_known_args()
    layers = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    order = list(layers) if args.level == "all" else [args.level]
    for name in order:
        layers[name]()
    _summary(order)
    blocking = [r for r in _CASES if r["level"] in ("L0", "L1")]
    blocking_bad = [r for r in blocking if not r["ok"]]
    requested_bad = [r for r in _CASES if r["level"] in order and not r["ok"]]
    warn = len(requested_bad) - len(blocking_bad)
    if blocking_bad:
        print(f"[PRECISION_FAIL] {len(blocking_bad)} blocking case(s) failed", flush=True)
        return 1
    if args.level == "all":
        print(
            f"[PRECISION_PASS] L0+L1 passed"
            + (f" ({warn} non-blocking warning(s))" if warn else ""),
            flush=True,
        )
        return 0
    if requested_bad:
        print(f"[LEVEL_FAIL] {len(requested_bad)} case(s) failed at {args.level}", flush=True)
        return 1
    print(f"[LEVEL_PASS] {args.level}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
