"""Ascend pre-layer Manifold-Constrained Hyper-Connections (mHC) step.

Split-K design: the phi projection is cut into ``CHUNK``-wide slices and the partial
sums land in a workspace.  When the contraction divides evenly, each slice is one
Cube matrix multiply (``x`` tile times a transposed ``phi`` tile) with the vector unit
only casting ``x`` and folding ``sum(x^2)``; otherwise a vector-only path keeps the
same workspace contract.  A second kernel reduces the partials per batch row, builds
the gates and the Sinkhorn-normalised residual matrix, and mixes one ``MIX_TILE``-wide
column tile of the stream, so the mix also runs across cores.
"""

import functools
from typing import ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend._registry import register_kernel_type
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.sequence_modeling.mhc.call_spec import MHCPreCall, MHCPreFwdInterface

__all__ = ["AscendMHCPreKernel"]

# Elements of one vector reduce plane.
PROJ_TILE = 256
# Candidate C elements one vector-path block owns (each a multiple of PROJ_TILE).
CHUNK_CANDIDATES = (256, 512, 1024)
# Physical AI-vector cores the vector-path grid is sized against.
CORES = 224
# C elements one Cube matrix multiply contracts.
CUBE_CHUNK = 512
# Cube tile padding: 16 rows of A and a 16-multiple of columns of B.
CUBE_M = 16
# Stream columns one mix block owns.
MIX_TILE = 512
# Lanes per column used to fold the split partials in ``mix``.
SPLIT_GROUPS = 8


def _pick_chunk(x_dim: int, batch: int) -> int:
    """Smallest chunk whose (row, slice) grid still fits one core wave."""
    for chunk in CHUNK_CANDIDATES:
        if ((x_dim + chunk - 1) // chunk) * batch <= CORES:
            return chunk
    return CHUNK_CANDIDATES[-1]


def _pad(extent: int, step: int) -> int:
    return ((extent + step - 1) // step) * step


def _make_mhc_pre_kernels(
    batch: int,
    n_expand: int,
    c_x: int,
    x_dtype: str,
    alpha_pre: float,
    alpha_post: float,
    alpha_res: float,
    sinkhorn_repeat: int,
    sinkhorn_eps: float,
):
    x_dim = n_expand * c_x
    phi_dim = n_expand * n_expand + 2 * n_expand
    pad_m = max(CUBE_M, _pad(batch, CUBE_M))
    pad_n = max(16, _pad(phi_dim, 16))
    # The Cube path contracts one 256-wide slice per block; anything else (a ragged
    # last slice, or more rows than one Cube tile) stays on the vector path.
    use_cube = x_dim % CUBE_CHUNK == 0 and batch <= CUBE_M
    # Both paths bind these names; only the chosen one is traced.
    chunk = CUBE_CHUNK
    chunk_tiles = 1
    if use_cube:
        splits = x_dim // CUBE_CHUNK
    else:
        chunk = _pick_chunk(x_dim, batch)
        splits = (x_dim + chunk - 1) // chunk
        chunk_tiles = chunk // PROJ_TILE
    mix_tiles = (c_x + MIX_TILE - 1) // MIX_TILE

    @T.prim_func
    def cube_project(
        x: T.Tensor((batch, x_dim), x_dtype),
        phi: T.Tensor((x_dim, phi_dim), "float32"),
        proj: T.Tensor((splits, pad_m, pad_n), "float32"),
        part_sq: T.Tensor((batch, splits), "float32"),
    ):
        with T.Kernel(splits) as sp:
            x_ub = T.alloc_shared((CUBE_M, CUBE_CHUNK), "float32")
            a_l1 = T.alloc_l1((CUBE_M, CUBE_CHUNK), "float32")
            b_l1 = T.alloc_l1((pad_n, CUBE_CHUNK), "float32")
            c_l0 = T.alloc_l0c((CUBE_M, pad_n), "float32")
            c_ub = T.alloc_shared((CUBE_M // 2, pad_n), "float32")
            with T.SimtVF(threads=128):
                sqp = T.alloc_fragment((batch, CUBE_CHUNK), "float32")
                sqpart = T.alloc_fragment((batch,), "float32")
                # Cast this slice of x into the shared tile the matrix unit reads, and
                # fold sum(x^2) on the way through.
                for b, i in T.Parallel(batch, CUBE_CHUNK):
                    xv = T.cast(x[b, sp * CUBE_CHUNK + i], "float32")
                    x_ub[b, i] = xv
                    sqp[b, i] = xv * xv
                T.reduce_sum(sqp, sqpart, dim=1)
                for b in T.Parallel(batch):
                    part_sq[b, sp] = sqpart[b]
            T.copy(x_ub, a_l1)
            T.copy(
                phi[sp * CUBE_CHUNK : (sp + 1) * CUBE_CHUNK, 0:phi_dim],
                b_l1[0:phi_dim, :],
                transpose=True,
            )
            T.gemm(a_l1, b_l1, c_l0, transpose_B=True, clear_accum=True)
            T.dual_copy(c_l0, c_ub)
            T.dual_copy(c_ub, proj[sp, :, :])

    @T.prim_func
    def vector_project(
        x: T.Tensor((batch, x_dim), x_dtype),
        phi: T.Tensor((x_dim, phi_dim), "float32"),
        proj: T.Tensor((splits, pad_m, pad_n), "float32"),
        part_sq: T.Tensor((batch, splits), "float32"),
    ):
        with T.Kernel(batch * splits) as bb:
            bx = bb // splits
            sp = bb % splits
            with T.SimtVF(threads=128):
                prod = T.alloc_fragment((phi_dim, PROJ_TILE), "float32")
                part = T.alloc_fragment((phi_dim,), "float32")
                acc = T.alloc_fragment((phi_dim,), "float32")
                sqp = T.alloc_fragment((1, PROJ_TILE), "float32")
                sqpart = T.alloc_fragment((1,), "float32")
                sqacc = T.alloc_fragment((1,), "float32")
                T.clear(acc)
                for i in T.Parallel(1):
                    sqacc[i] = 0.0
                for t in T.serial(chunk_tiles):
                    for j, i in T.Parallel(phi_dim, PROJ_TILE):
                        idx = sp * chunk + t * PROJ_TILE + i
                        col = T.min(idx, x_dim - 1)
                        xv = T.if_then_else(idx < x_dim, T.cast(x[bx, col], "float32"), 0.0)
                        prod[j, i] = xv * phi[col, j]
                    T.reduce_sum(prod, part, dim=1)
                    for j in T.Parallel(phi_dim):
                        acc[j] = acc[j] + part[j]
                    for i in T.Parallel(PROJ_TILE):
                        idx = sp * chunk + t * PROJ_TILE + i
                        col = T.min(idx, x_dim - 1)
                        xv = T.if_then_else(idx < x_dim, T.cast(x[bx, col], "float32"), 0.0)
                        sqp[0, i] = xv * xv
                    T.reduce_sum(sqp, sqpart, dim=1)
                    for i in T.Parallel(1):
                        sqacc[i] = sqacc[i] + sqpart[i]
                for j in T.Parallel(phi_dim):
                    proj[sp, bx, j] = acc[j]
                for i in T.Parallel(1):
                    part_sq[bx, sp] = sqacc[i]

    @T.prim_func
    def mix(
        x: T.Tensor((batch, x_dim), x_dtype),
        b: T.Tensor((phi_dim,), "float32"),
        proj: T.Tensor((splits, pad_m, pad_n), "float32"),
        part_sq: T.Tensor((batch, splits), "float32"),
        x_res: T.Tensor((batch, x_dim), x_dtype),
        x_layer: T.Tensor((batch, c_x), x_dtype),
        h_post: T.Tensor((batch, n_expand), "float32"),
    ):
        with T.Kernel(batch * mix_tiles) as bb:
            bx = bb // mix_tiles
            mt = bb % mix_tiles
            with T.SimtVF(threads=256):
                toth = T.alloc_fragment((phi_dim,), "float32")
                sqacc = T.alloc_fragment((1,), "float32")
                h = T.alloc_shared((phi_dim,), "float32")
                hres = T.alloc_shared((n_expand, n_expand), "float32")
                hpre = T.alloc_shared((n_expand,), "float32")
                s2 = T.alloc_shared((1,), "float32")

                # Reduce the split partials in SPLIT_GROUPS lanes per column, then fold
                # the group results, so the cost grows with splits/groups, not splits.
                hp = T.alloc_fragment((phi_dim, SPLIT_GROUPS), "float32")
                sqg = T.alloc_fragment((SPLIT_GROUPS,), "float32")
                for j, g in T.Parallel(phi_dim, SPLIT_GROUPS):
                    gsum = T.alloc_var("float32")
                    gsum = 0.0
                    for k in T.serial((splits + SPLIT_GROUPS - 1) // SPLIT_GROUPS):
                        sp = k * SPLIT_GROUPS + g
                        gsum = gsum + T.if_then_else(sp < splits, proj[sp, bx, j], 0.0)
                    hp[j, g] = gsum
                for g in T.Parallel(SPLIT_GROUPS):
                    gsum = T.alloc_var("float32")
                    gsum = 0.0
                    for k in T.serial((splits + SPLIT_GROUPS - 1) // SPLIT_GROUPS):
                        sp = k * SPLIT_GROUPS + g
                        gsum = gsum + T.if_then_else(sp < splits, part_sq[bx, sp], 0.0)
                    sqg[g] = gsum
                for j in T.Parallel(phi_dim):
                    tot = T.alloc_var("float32")
                    tot = 0.0
                    for g in T.serial(SPLIT_GROUPS):
                        tot = tot + hp[j, g]
                    toth[j] = tot
                for i in T.Parallel(1):
                    totsq = T.alloc_var("float32")
                    totsq = 0.0
                    for g in T.serial(SPLIT_GROUPS):
                        totsq = totsq + sqg[g]
                    sqacc[i] = totsq
                for j in T.Parallel(phi_dim):
                    h[j] = toth[j]
                for i in T.Parallel(1):
                    s2[i] = sqacc[i]

                hr = T.alloc_fragment((n_expand, n_expand), "float32")
                rowsum = T.alloc_fragment((n_expand,), "float32")
                colsum = T.alloc_fragment((n_expand,), "float32")
                rowmax = T.alloc_fragment((n_expand,), "float32")
                inv_r = T.alloc_fragment((1,), "float32")
                inv_r[0] = 1.0 / (T.sqrt(s2[0]) / x_dim**0.5 + 0.0001)
                for j in T.Parallel(n_expand):
                    hpre[j] = 1.0 / (1.0 + T.exp(-(alpha_pre * inv_r[0] * h[j] + b[j])))
                    h_post[bx, j] = 2.0 / (
                        1.0 + T.exp(-(alpha_post * inv_r[0] * h[n_expand + j] + b[n_expand + j]))
                    )
                for i, k in T.Parallel(n_expand, n_expand):
                    hr[i, k] = (
                        alpha_res * inv_r[0] * h[2 * n_expand + i * n_expand + k]
                        + b[2 * n_expand + i * n_expand + k]
                    )
                T.reduce_max(hr, rowmax, dim=1)
                for i, k in T.Parallel(n_expand, n_expand):
                    hres[i, k] = T.exp(hr[i, k] - rowmax[i])
                for _ in T.serial(sinkhorn_repeat):
                    T.reduce_sum(hres, rowsum, dim=1)
                    for i, k in T.Parallel(n_expand, n_expand):
                        hres[i, k] = hres[i, k] / (rowsum[i] + sinkhorn_eps)
                    T.reduce_sum(hres, colsum, dim=0)
                    for i, k in T.Parallel(n_expand, n_expand):
                        hres[i, k] = hres[i, k] / (colsum[k] + sinkhorn_eps)

                # Mix this column tile; lanes past c_x clamp onto the last column and
                # rewrite it with the same value, so no guard is needed.
                for c in T.Parallel(MIX_TILE):
                    col = T.min(mt * MIX_TILE + c, c_x - 1)
                    layer = T.alloc_var("float32")
                    layer = 0.0
                    for j in T.serial(n_expand):
                        layer = layer + hpre[j] * T.cast(x[bx, j * c_x + col], "float32")
                    x_layer[bx, col] = T.cast(layer, x_dtype)
                    for i in T.serial(n_expand):
                        res = T.alloc_var("float32")
                        res = 0.0
                        for k in T.serial(n_expand):
                            res = res + hres[i, k] * T.cast(x[bx, k * c_x + col], "float32")
                        x_res[bx, i * c_x + col] = T.cast(res, x_dtype)

    project = cube_project if use_cube else vector_project
    return tilelang.compile(project, target="ascend"), tilelang.compile(mix, target="ascend"), (
        splits,
        pad_m,
        pad_n,
        use_cube,
    )


class AscendMHCPreKernel(Kernel, MHCPreFwdInterface):
    """Ascend mHC pre-layer step: split-K projection plus a column-tiled mix."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})

    @classmethod
    def refusal(cls, call: MHCPreCall) -> Optional[str]:
        if call.dtype != torch.bfloat16:
            return "requires bfloat16 inputs"
        if call.n_expand <= 0 or call.c_x <= 0 or call.batch <= 0:
            return "requires positive shapes"
        return None

    @classmethod
    def entry_for(cls, call: MHCPreCall):
        args = (
            call.batch,
            call.n_expand,
            call.c_x,
            call.alpha_pre,
            call.alpha_post,
            call.alpha_res,
            call.sinkhorn_repeat,
            call.sinkhorn_eps,
        )
        return (args, call.dtype), lambda: cls(*args, dtype=call.dtype)

    def __init__(
        self,
        batch: int,
        n_expand: int,
        c_x: int,
        alpha_pre: float,
        alpha_post: float,
        alpha_res: float,
        sinkhorn_repeat: int,
        sinkhorn_eps: float,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.batch = batch
        self.n_expand = n_expand
        self.c_x = c_x
        self.dtype = dtype
        self.alpha_pre = alpha_pre
        self.alpha_post = alpha_post
        self.alpha_res = alpha_res
        self.sinkhorn_repeat = sinkhorn_repeat
        self.sinkhorn_eps = sinkhorn_eps
        self._kernels = None
        self._plan = None

    def forward(self, phi, x, b, alpha_pre, alpha_post, alpha_res, sinkhorn_repeat, sinkhorn_eps):
        if self._kernels is None:
            self._kernels = _make_mhc_pre_kernels(
                self.batch,
                self.n_expand,
                self.c_x,
                "bfloat16" if self.dtype == torch.bfloat16 else "float16",
                self.alpha_pre,
                self.alpha_post,
                self.alpha_res,
                self.sinkhorn_repeat,
                self.sinkhorn_eps,
            )
        project, mix, plan = self._kernels
        splits, pad_m, pad_n, _ = plan
        proj = torch.empty((splits, pad_m, pad_n), device=x.device, dtype=torch.float32)
        part_sq = torch.empty((self.batch, splits), device=x.device, dtype=torch.float32)
        x_res = torch.empty_like(x)
        x_layer = torch.empty((self.batch, self.c_x), device=x.device, dtype=x.dtype)
        h_post = torch.empty((self.batch, self.n_expand), device=x.device, dtype=torch.float32)
        project(x, phi, proj, part_sq)
        mix(x, b, proj, part_sq, x_res, x_layer, h_post)
        return x_res, x_layer, h_post


register_kernel_type("MHCPreFwdOp", "ascend", AscendMHCPreKernel)
