"""Pure-Python row schedule for the fused 64-row Hadamard decode kernel.

The kernel writes each original row through one of two paths:

- a two-row tile ``t`` writes rows ``2t`` and ``2t + 1``;
- the first ``tail_rows`` tiles also write one single trailing row
  ``2 * pair_tiles + t``.

For any positive block count the schedule must cover every row exactly once,
and must never ask a tile for a tail row beyond the tile range.  The minimum
number of pair tiles is ``ceil(rows / 3)``: with ``pair_tiles`` pairs and
``tail_rows`` singles, ``2 * pair_tiles + tail_rows == rows`` and
``tail_rows <= pair_tiles`` is possible exactly when ``3 * pair_tiles >= rows``.
"""

from __future__ import annotations


def decode_schedule(rows: int, blocks: int) -> tuple[int, int]:
    """Return ``(pair_tiles, tail_rows)`` for ``rows`` rows over ``blocks``.

    ``rows`` and ``blocks`` must be Python integers; ``bool`` is rejected rather
    than treated as 0/1.  Non-integer inputs raise ``TypeError``; integer values
    outside the valid domain raise ``ValueError``.  No conversion or truncation
    is performed.

    The function is intentionally free of torch/tilelang imports so it can be
    exercised by a static mapping test without loading an NPU runtime.

    Raises:
        TypeError: If ``rows`` or ``blocks`` is not an integer or is a bool.
        ValueError: If ``rows < 2``, ``blocks <= 0``, or the derived pair/tail
            schedule is inconsistent.
    """
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError(f"decode_schedule rows must be an int, got {type(rows).__name__}")
    if isinstance(blocks, bool) or not isinstance(blocks, int):
        raise TypeError(f"decode_schedule blocks must be an int, got {type(blocks).__name__}")
    if rows < 2:
        raise ValueError(f"fused decode requires at least 2 rows, got {rows}")
    if blocks <= 0:
        raise ValueError(f"fused decode requires a positive block count, got {blocks}")

    max_pairs = rows // 2
    min_pairs = (rows + 2) // 3  # ceil(rows / 3), so tail_rows <= pair_tiles
    if min_pairs > max_pairs:
        raise ValueError(
            f"fused decode cannot schedule {rows} rows with pair/tail tiles: "
            f"min_pairs={min_pairs}, max_pairs={max_pairs}"
        )

    # Prefer the largest block-aligned pair count, but never below min_pairs
    # and never above the number of available row pairs.  On the 28-core
    # 950PR target this keeps the existing 28 pair + 8 tail mapping.
    aligned = (rows // 2) // blocks * blocks
    pair_tiles = max(min_pairs, min(aligned, max_pairs))
    tail_rows = rows - 2 * pair_tiles

    if tail_rows < 0 or tail_rows > pair_tiles:
        raise ValueError(
            f"invalid schedule for rows={rows}, blocks={blocks}: "
            f"pair_tiles={pair_tiles}, tail_rows={tail_rows}"
        )
    return pair_tiles, tail_rows
