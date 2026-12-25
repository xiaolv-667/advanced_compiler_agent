"""Mamba-2 end-to-end SSD forward operator.

Chains the five sub-ops in order:
  1. SSDChunkCumsumFwdOp        — dt preprocessing + dA cumulative sum
  2. SSDChunkCouplingFwdOp      — causal C@B coupling matrix per chunk and group
  3. SSDChunkStateFwdOp   — per-chunk SSM state computation
  4. SSDStatePassingFwdOp — inter-chunk recurrent state scan
  5. SSDChunkScanFwdOp    — final output scan

* SSDChunkStateFwdOp output is float32 with shape (B, C, H, P, N). It is
  reshaped to (B, C, H, P*N) so SSDStatePassingFwdOp scans the flattened state.

* cb holds only the C@B term; SSDChunkScanFwdKernel applies the decay
  exp(dA[l] - dA[s]) * dt[s] itself.

* All intermediate tensors remain on-device; no host syncs between sub-ops.
"""

import functools
import os
from typing import ClassVar, Mapping, Optional, Tuple

import torch

from tileops.backend import Target
from tileops.ops.mamba.ssd_chunk_coupling import SSDChunkCouplingFwdOp
from tileops.ops.mamba.ssd_chunk_cumsum import SSDChunkCumsumFwdOp
from tileops.ops.mamba.ssd_chunk_scan import SSDChunkScanFwdOp
from tileops.ops.mamba.ssd_chunk_state import SSDChunkStateFwdOp
from tileops.ops.mamba.ssd_state_passing import SSDStatePassingFwdOp
from tileops.ops.op_base import Op
from tileops.perf.profile import tensor_core_roof

__all__ = ["Mamba2FwdOp"]


def _direct_enabled() -> bool:
    """12-01 新路径（**默认开**，`TILEOPS_MAMBA2_DIRECT=0` 回退）。

    A/B/A（卡 3，read-flush，repeats 5）：1.1754 → **1.1332** → 1.1746 ms（−3.6%），
    两条路的 y / final_states **torch.equal 全等**（max abs diff 0.0），四例 + check 4/4 绿。
    """
    return os.environ.get("TILEOPS_MAMBA2_DIRECT", "1") not in ("0", "", "false", "False")


def _pipe_enabled() -> bool:
    """`passing` 的 chunk 循环软件流水（**默认关**：未达 lead 的 passing ≤140 µs / median ≤0.95 判据）。

    12-01 卡 5：生成码里旧版每 chunk 一条 `asc_sync_wait(PIPE_MTE2, PIPE_V)` 紧跟 `gm2ub`，
    DMA 与 vf 完全串行；双缓冲后 `gm2ub(chunk c+1)` 与 `vf(chunk c)` 重叠。
    """
    return os.environ.get("TILEOPS_MAMBA2_PIPE", "1") not in ("0", "", "false", "False")


def _direct_ok(dtype, n_groups: int, d_state: int, chunk_size: int) -> bool:
    """复刻 `AscendSSDChunkScanKernel._scan_fuse` 的门：dtype 16 位、G==1、d_state==128。"""
    from tileops.kernels.ascend.mamba.chunks_v2 import use_fuse, use_scan_fuse

    return (
        dtype in (torch.float16, torch.bfloat16)
        and n_groups == 1
        and d_state == 128
        and chunk_size % 128 == 0
        and use_fuse()
        and use_scan_fuse()
    )


_INIT_ZERO: dict = {}


def _zero_init(batch: int, width: int, device) -> torch.Tensor:
    """`initial_states is None` 时给 passing kernel 的哑参（kernel 在 initial=False 时不读它）。

    缓存一份，避免每次调用多一个 `ZerosLike`（实测 4.0 us device）。
    """
    key = (batch, width, str(device))
    tensor = _INIT_ZERO.get(key)
    if tensor is None:
        tensor = torch.zeros(batch, width, dtype=torch.float32, device=device)
        _INIT_ZERO[key] = tensor
    return tensor


def _noy_enabled() -> bool:
    """`passing` 不再产出 fp32 `Y`（`prev32` 无读者），fp16 cast 并进唯一的 vf。默认关（同上）。"""
    return os.environ.get("TILEOPS_MAMBA2_NOY", "1") not in ("0", "", "false", "False")


def _scan_u() -> int:
    """`scan_fused_v2` 的 w 现算里，`for r` 循环按几个 chunk 行展开（ILP 度）。

    12-02：w 循环早就是 `SimdVF`（14 条真向量指令/128 元素），但生成码是**一条无展开的
    `for (r=0; r<128; ++r)`**，每轮 14 条指令串成一条依赖链（UB 载入 → vcvt → vmul → vcvt →
    vor → vsts），实测 428 µs ≈ 39 cycles/迭代，而理想发射率只要 7 cycles/迭代（14/2 双发射）。
    展开成 u 条独立链把延迟藏掉。`TILEOPS_MAMBA2_SCAN_U`，默认 1（= 原实现）。
    """
    try:
        return max(1, int(os.environ.get("TILEOPS_MAMBA2_SCAN_U", "1")))
    except ValueError:
        return 1


def _simd_enabled() -> bool:
    """`passing` 的内层换成真 64-lane 向量（`T.SimdVF`）。**默认开**，`=0` 回退 SimtVF。"""
    return os.environ.get("TILEOPS_MAMBA2_SIMD", "1") not in ("0", "", "false", "False")


def _simd_u() -> int:
    """每个 `T.serial` 迭代里并行发几个 64-lane 组（ILP 度）。`TILEOPS_MAMBA2_SIMD_U`，默认 4。"""
    try:
        return max(1, int(os.environ.get("TILEOPS_MAMBA2_SIMD_U", "4")))
    except ValueError:
        return 4


def _u4_enabled() -> bool:
    """按 4 个 chunk 展开（`snap16` 4 版），把 anti-dep 距离拉到 2 个体。默认关，A/B 时置 1。"""
    return os.environ.get("TILEOPS_MAMBA2_U4", "0") not in ("0", "", "false", "False")


@functools.lru_cache(maxsize=8)
def _passing_dual(batch, chunks, heads, width, dtype_str, initial=False):
    """passing 内核直接产出低精度副本（省掉 op 层 `prev.to(dtype)` 的 66.6 µs + 67 MB 读）。

    `pipe=_pipe_enabled()`：chunk 循环的软件流水（`TILEOPS_MAMBA2_PIPE=0` 回退串行）。
    `drop_y=_noy_enabled()`：不再写 fp32 的 `Y`（返回 2 个张量而不是 3 个）。
    `unroll4=_u4_enabled()`：按 4 个 chunk 展开（`TILEOPS_MAMBA2_U4=1`）。
    `initial`：initial_states 是否生效。以前写死 False ⇒ 传进来的 init_arg 被忽略
    （2026-12-21 修复：调用方传 `initial=initial_states is not None`）。
    """
    from tileops.kernels.ascend.mamba.chunks_v2 import passing_v2_dual

    return passing_v2_dual(
        batch, chunks, heads, width, "float32", initial,
        out_dtype=dtype_str, pipe=_pipe_enabled(), drop_y=_noy_enabled(),
        unroll4=_u4_enabled(), simd=_simd_enabled(), simd_u=_simd_u(),
    )


def _cumsum3_enabled() -> bool:
    """cumsum 直出 chunk 末值（**默认开**，`TILEOPS_MAMBA2_CUMSUM3=0` 回退）。

    旧路径 `dA_cumsum[..., chunk-1].contiguous()` 是一次 torch 拷贝：按 1 KB 步长读 2 MB
    只取 1/256 的元素，profiler 段表实测 **7.7 µs device**（比它搬的 32 KB 数据贵 240 倍）。
    `cumsum_v3.cumsum3` 在 cumsum 内核里顺手写 `Last[b,h,c]`，逐位相同。
    """
    return os.environ.get("TILEOPS_MAMBA2_CUMSUM3", "1") not in ("0", "", "false", "False")


def _da_last_enabled() -> bool:
    """passing 的 dA 用 cumsum 内核直出的 `dA_last`（默认 1）；=0 则仍走跨步 slice。

    12-10 复核发现：给 passing 直出张量时 passing 段从 62 us 涨到 84 us（3/3 次复现），
    换成 slice 张量就回到 62 —— 疑与分配地址/L2 落点有关，故留开关做 A/B。
    """
    return os.environ.get("TILEOPS_MAMBA2_DALAST", "1") not in ("0", "", "false", "False")


@functools.lru_cache(maxsize=8)
def _cumsum3(batch, seqlen, heads, chunk, dtype_str, softplus, has_bias):
    """直接调 `cumsum_v3.cumsum3`（三输出：dt_out / dA_cumsum / Last）。"""
    from tileops.kernels.ascend.mamba.cumsum_v3 import cumsum3

    # tile_h=8 / blocks=56：12-10 单 kernel 扫参（卡 3，read-flush，各 3 样本）
    #   tile_h=16/blocks=64 **29.89** | tile_h=8/blocks=112 **18.82** | tile_h=8/blocks=224 19.97
    #   | tile_h=8/**blocks=56** **16.68** us（56 = AIV 数；softplus 只占 6 us，主因是并行度）
    return cumsum3(batch, seqlen, heads, chunk, dtype_str, has_bias, softplus,
                   0.0, float("inf"), 8, 56)


@functools.lru_cache(maxsize=8)
def _scan_direct(batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str):
    """直接调 scan_fused_v2（绕过 `SSDChunkScanFwdOp` 的 Op 层 dtype 校验）。"""
    if os.environ.get("TILEOPS_MAMBA2_SCAN_G2", "0") in ("1", "true", "True"):
        # 2-head 复用版（cb/Cp 的 fill 减半）。逐位与 scan_fused_v2(CW+TRI2) 相同。
        from tileops.kernels.ascend.mamba.chunks_g import scan_fused_grouped

        return scan_fused_grouped(
            batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str
        )
    from tileops.kernels.ascend.mamba.chunks_v2 import scan_fused_v2

    if os.environ.get("TILEOPS_MAMBA2_SCAN_TRI4", "1") in ("1", "true", "True"):
        # tri4（12-03 对抗性复核）：tri2 只把 w 的 r 循环变成零次，**CB/Dt/a_col 三条 DMA
        # 仍然无条件发出**（生成码证据）⇒ 运行期 if 把三条一起包住。实测 −10.6~−15.7 µs、
        # 逐位相同（torch.equal=True）。
        from tileops.kernels.ascend.mamba.chunks_tri4 import scan_fused_tri4

        return scan_fused_tri4(
            batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str,
            causal_masked=True, tri2=1, cw_simd=1,
        )

    # causal_masked=True：composite 的 cb 来自 coupling 的 `_causal_mask`（上三角严格为 0），
    # 于是 scan 里的 w 现算可以用 vmins 夹 exp 代替 6 条掩码指令（省 4 条/128 元素的向量指令）。
    return scan_fused_v2(
        batch, chunks, chunk, heads, groups, d_head, d_state, dtype_str,
        causal_masked=True, unroll=_scan_u(),
        abl=int(os.environ.get("TILEOPS_MAMBA2_SCAN_ABL", "0")),
        cw_simd=int(os.environ.get("TILEOPS_MAMBA2_SCAN_CW", "1")),
        cw_unroll=int(os.environ.get("TILEOPS_MAMBA2_SCAN_CWU", "1")),
        tri2=int(os.environ.get("TILEOPS_MAMBA2_SCAN_TRI2", "1")),
        bm=int(os.environ.get("TILEOPS_MAMBA2_SCAN_BM", "128")),
    )



class Mamba2FwdOp(Op):
    """Mamba-2 State-Space Dual (SSD) full forward pass operator.

    Combines SSDChunkCumsum → SSDChunkCoupling → SSDChunkState → SSDStatePassing → SSDChunkScan
    into a single callable whose interface matches mamba_chunk_scan_combined from
    the official mamba_ssm library, except that ``final_states`` is always returned.

    """

    delegate_types: ClassVar[Mapping[str, type[Op]]] = {
        "ssd_chunk_cumsum_float16": SSDChunkCumsumFwdOp,
        "ssd_chunk_cumsum_bfloat16": SSDChunkCumsumFwdOp,
        "ssd_chunk_coupling": SSDChunkCouplingFwdOp,
        "chunk_state": SSDChunkStateFwdOp,
        "state_passing": SSDStatePassingFwdOp,
        "chunk_scan": SSDChunkScanFwdOp,
    }

    def __init__(
        self,
        chunk_size: int = 256,
        dt_softplus: bool = True,
        *,
        target: Target = None,
    ):
        """Build the op and its sub-ops. Shapes and dtype are taken from each call.

        Args:
            chunk_size:         Tokens per chunk (default 256).
            dt_softplus:        Apply softplus to (dt + dt_bias) before use.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.chunk_size = chunk_size
        self.dt_softplus = dt_softplus
        super().__init__(target=target)
        # dt_out is stored in x's dtype, a construction parameter of SSDChunkCumsumFwdOp.
        self._ssd_chunk_cumsum_ops = {
            getattr(torch, name): self.delegate_for(
                f"ssd_chunk_cumsum_{name}",
                None,
                chunk_len=chunk_size,
                out_dtype=getattr(torch, name),
                dt_softplus=dt_softplus,
            )
            for name in ("float16", "bfloat16")
        }
        self._ssd_chunk_coupling_op = self.delegate_for(
            "ssd_chunk_coupling", None, chunk_len=chunk_size
        )
        self._chunk_state_op = self.delegate_for("chunk_state", None)
        self._state_passing_op = self.delegate_for("state_passing", None)
        self._chunk_scan_op = self.delegate_for("chunk_scan", None)

    def forward(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        dt_bias: Optional[torch.Tensor] = None,
        initial_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the full Mamba-2 SSD forward pass.

        Args:
            x:               (batch, seqlen, n_heads, d_head)          dtype
            dt:              (batch, seqlen, n_heads)                   float32
            A:               (n_heads,)                                 float32  (log-space, ≤ 0)
            B:               (batch, seqlen, n_groups, d_state)         dtype
            C:               (batch, seqlen, n_groups, d_state)         dtype
            dt_bias:         (n_heads,) float32, optional
            initial_states:  (batch, n_heads, d_head, d_state) float32, optional

        Returns:
            y:            (batch, seqlen, n_heads, d_head)   float32
            final_states: (batch, n_heads, d_head, d_state)  float32
        """
        batch, seqlen, n_heads, d_head = x.shape
        d_state = B.shape[3]
        n_groups = B.shape[2]
        chunk_size = self.chunk_size
        num_chunks = seqlen // chunk_size

        if os.environ.get("TILEOPS_MAMBA2_BAL", "1") in ("1", "true", "True"):
            # 12-03 对抗性复核：A5 只有 28 AIC / 56 AIV，但 `_contract` grid=min(32,…)、
            # `weighted_x_v2` grid=min(64,…) ⇒ 多出的 block 排第二波（4 个核做 2 倍步数）。
            # 只把 grid 改成核数整数倍，逐位相同。实测 state gemm 128.9→73.7、
            # weighted_x 117.2→99.6、coupling_gemm 11.5→6.5 µs，整算子 −61 µs。
            from tileops.kernels.ascend.mamba import chunks_bal

            # 2026-12-16: 2-head merged weighted_x. weighted_x reads X with a 128 B burst and an
            # 8 KB stride (1143 GB/s); merging 2 heads per block makes it 256 B (1468 GB/s).
            # Measured whole-op 0.62379 -> 0.62031 ms (-0.56%), bit-identical, gates 4 passed.
            # Env-gated; default on, set TILEOPS_MAMBA2_WX2=0 to fall back to the 1-head version.
            if os.environ.get("TILEOPS_MAMBA2_WX2", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_wx2
                chunks_wx2.install()
            chunks_bal.install(contract=True, wx=True)
            # 2026-12-16: fuse weighted_x + state_gemm -- Xw (67 MB fp16) is the only consumer
            # of weighted_x and is read by nothing else, so it can stay in UB -> L1 instead of
            # round-tripping through HBM (saves 134.2 MB).  Shape: 28 AIC + 56 AIV = the two
            # grids exactly.  Measured 0.6244 -> 0.5335 ms (-14.6%), MBU 21.32% -> 24.95%,
            # bit-identical, gates 4 passed + m2_bitwise + check_mamba2 4/4.
            # Env-gated, default on; TILEOPS_MAMBA2_WXG=0 falls back.
            os.environ.setdefault("TILEOPS_MAMBA2_WXG", "1")
            if os.environ.get("TILEOPS_MAMBA2_WXG", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_wxgemm
                chunks_wxgemm.install()
            # 2026-12-16: fuse the *fused* chunk_state with state_passing. chunk_states is
            # 67.1 MB fp32 and its only consumer is passing, so the whole round trip
            # (134.2 MB) can stay on chip.  Measured 0.5491 -> 0.5050 ms (-8.1%), bit-exact,
            # gates 4 passed + m2_bitwise + check_mamba2 4/4.
            # Env-gated, default on; TILEOPS_MAMBA2_WXP=0 falls back.
            os.environ.setdefault("TILEOPS_MAMBA2_WXP", "1")
            if os.environ.get("TILEOPS_MAMBA2_WXP", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_wxpass
                chunks_wxpass.install()
            # 2026-12-20: L1 -- the fused wx+state_gemm and chunk_state+passing paths now also
            # serve bfloat16 (previously float16-only) and the initial_states variant.
            # 8-case arithmetic-mean MBU 22.06% -> 25.98% (+3.83pp, bf16 0.234 -> 0.173 ms);
            # bit-exact (int32 bit compare 0 diff on 3 shapes), pytest 4 passed.
            # Default on; TILEOPS_MAMBA2_WXP_L1=0 reverts to the pre-12-20 paths.
            os.environ.setdefault("TILEOPS_MAMBA2_WXP_L1", "1")
            if os.environ.get("TILEOPS_MAMBA2_WXP_L1", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_wxpass_l1
                chunks_wxpass_l1.install()
            # 2026-12-22: WXP B shared across the 3 heads of a block (chunk-outer loop):
            # B GM->L1 134 -> ~57 MB; 8-case arithmetic-mean MBU 42.77 -> 46.19% (+3.41pp);
            # bit-exact 8/8, pytest 11 passed.  float16 only (2.7b bf16 regresses).
            # Default on; TILEOPS_MAMBA2_WXP_BS=0 reverts.
            os.environ.setdefault("TILEOPS_MAMBA2_WXP_BS", "1")
            if os.environ.get("TILEOPS_MAMBA2_WXP_BS", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_wxpass_bs
                chunks_wxpass_bs.install()
            # 2026-12-20: L2 -- G=2 scan (CB/Cp shared across 2 heads) with two w_ub buffers and
            # MixedKernel(sids=2) so both AIVs share the work (previously both AIVs ran the same
            # body).  8-case arithmetic-mean MBU 26.30 -> 35.07% (+8.7pp); scan 1.3b 351 -> 239 us,
            # 2.7b 122 -> 80 us; bit-exact; pytest 4 passed.
            # Default on; TILEOPS_MAMBA2_L2=0 reverts.
            os.environ.setdefault("TILEOPS_MAMBA2_L2", "1")
            if os.environ.get("TILEOPS_MAMBA2_L2", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_g2w
                chunks_g2w.install()
            # 2026-12-21: L3+L5 -- coupling fused into one blocked-128 kernel (contract+mask,
            # and the bf16 fp32 promote) + scan reads blocked CB with the zero upper-right
            # 64x64 of the diagonal tile skipped.  8-case arithmetic-mean MBU 35.07 -> 36.44%
            # (+1.41pp); coupling 1.3b 16.69 -> 10.44 us; bit-exact; pytest 4 passed.
            # Default on; TILEOPS_MAMBA2_L3=0 reverts.
            os.environ.setdefault("TILEOPS_MAMBA2_L3", "1")
            if os.environ.get("TILEOPS_MAMBA2_L3", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_g2w_l3b
                chunks_g2w_l3b.install()
            # 2026-12-22: fuse cumsum + coupling into one MixedKernel (AIC coupling GEMM
            # runs while AIV does C/B load + cumsum); bit-exact; 8-case median-paired
            # 46.17 -> 48.06% (+1.81pp); pytest 11 passed.  Default on; CCFUSE=0 reverts.
            os.environ.setdefault("TILEOPS_MAMBA2_CCFUSE", "1")
            if os.environ.get("TILEOPS_MAMBA2_CCFUSE", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_cumsum_coupling
                chunks_cumsum_coupling.install()
            # 2026-12-21: L6 -- scan on 28 blocks (one wave) instead of 56 (two waves);
            # L0 ping-pong is a free precondition.  8-case arithmetic-mean MBU 36.35 -> 38.86%
            # (+2.49pp); bit-exact; pytest 4 passed.  Default on; TILEOPS_MAMBA2_L6=0 reverts.
            os.environ.setdefault("TILEOPS_MAMBA2_L6", "1")
            if os.environ.get("TILEOPS_MAMBA2_L6", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_g2w_l6
                chunks_g2w_l6.install()
            # 2026-12-21: L7/L8 -- scan AIV staging double-buffered (annotate_buffer_versions +
            # T.Pipelined); L8 makes the intra loads unconditional so cb/a_col/dt version too.
            # 8-case arithmetic-mean MBU 39.01 (L6) -> 41.98 (L7) -> 42.97 (L8); bit-exact;
            # pytest 4 passed.  Default on; TILEOPS_MAMBA2_L8=0 -> L7, L7=0 -> L6.
            os.environ.setdefault("TILEOPS_MAMBA2_L8", "1")
            if os.environ.get("TILEOPS_MAMBA2_L8", "1") in ("1", "true", "True"):
                from tileops.kernels.ascend.mamba import chunks_g2w_l8
                chunks_g2w_l8.install()
                # 2026-12-23: L9 = L8 + x_l1/p_l1 2-version.  Whole-op ffts A/B/A
                # (5 arms, 8 case x 5 repeats, read-flush): 1.3b 51.31 -> 52.32%
                # (-4.8..-7.7 us), 2.7b neutral; 8-case 48.97 -> 49.31% (+0.34/+0.45pp
                # vs the two neighbouring default arms; median +0.58pp).  bit-exact 8/8;
                # pytest 11 passed.  File keeps its historical _neg name.
                # Default on; TILEOPS_MAMBA2_L9=0 reverts to L8.
                os.environ.setdefault("TILEOPS_MAMBA2_L9", "1")
                if os.environ.get("TILEOPS_MAMBA2_L9", "1") in ("1", "true", "True"):
                    from tileops.kernels.ascend.mamba import chunks_g2w_l9_neg
                    chunks_g2w_l9_neg.install()
                # 2026-12-24: L14 -- scan L9 + l2 cache control 4 (NOTALLOC_KEEP) on the
                # one-read X (dn2nz) and Pv (nd2nz) loads.  CB/Cp/A/Dt stay mode 0
                # (CB/Cp are shared across the heads of a chunk); Y store stays 0 (base 0).
                # 1.3b Y fp32 134 MB > L2 128 MB while X+Pv stream 101 MB; load4 leaves L2
                # to the Y write stream.  Clean-paired 8-case 49.30 -> 52.74% (+3.45pp);
                # 1.3b +7~8.6pp, 2.7b neutral.  bit-exact 8/8; pytest 11 passed.
                # Default on; TILEOPS_MAMBA2_L14_L2=0 reverts to L9.
                os.environ.setdefault("M2L14_XL2", "4")
                os.environ.setdefault("M2L14_PVL2", "4")
                os.environ.setdefault("TILEOPS_MAMBA2_L14_L2", "1")
                if os.environ.get("TILEOPS_MAMBA2_L14_L2", "1") in ("1", "true", "True"):
                    from tileops.kernels.ascend.mamba import chunks_g2w_l14_l2
                    chunks_g2w_l14_l2.install()
            # 2026-12-22: CCFUSE2 -- cumsum softplus SimtVF -> SimdVF (vgather2 transpose +
                # vmins/vexp/vadds/vln/vcmps/vsel, same sequence as selective_scan_v4js);
                # bit-exact 8/8; same-window A/B/A 48.34 -> 48.88% (+0.64pp); pytest 11 passed.
                # Default on; TILEOPS_MAMBA2_CCFUSE2=0 reverts to the SimtVF-softplus fused kernel.
                os.environ.setdefault("TILEOPS_MAMBA2_CCFUSE2", "1")
                if os.environ.get("TILEOPS_MAMBA2_CCFUSE2", "1") in ("1", "true", "True"):
                    from tileops.kernels.ascend.mamba import chunks_cumsum_coupling2
                    chunks_cumsum_coupling2.install()
                # 2026-12-24: CCFUSE2_L2 -- dt_out/dA_cumsum stores 4 (NOTALLOC_CI) -> 0
                # (NORMAL_FV); 8/8 bit-exact; two-window A/B/A: median +0.24/+0.58pp,
                # clean +0.52/+0.26pp (2.7b +0.56pp, 1.3b neutral).  Default on;
                # TILEOPS_MAMBA2_CCFUSE2_L2=0 reverts to the store-4 CCFUSE2 kernel.
                os.environ.setdefault("TILEOPS_MAMBA2_CCFUSE2_L2", "1")
                if os.environ.get("TILEOPS_MAMBA2_CCFUSE2_L2", "1") in ("1", "true", "True"):
                    from tileops.kernels.ascend.mamba import chunks_cumsum_coupling2_l2
                    chunks_cumsum_coupling2_l2.install()

        # dt_out: (B, H, C, Q) in x's dtype; dA_cumsum: (B, H, C, Q) float32.
        # 12-10：三输出版 cumsum 顺手给出每个 chunk 的末值 `dA_last`（B,H,C），
        # 省掉 `dA_cumsum[..., chunk_size-1].contiguous()`（torch 拷贝，7.7 µs device）。
        dA_last = None
        if (
            _cumsum3_enabled()
            and x.dtype in (torch.float16, torch.bfloat16)
            and dt.dtype == torch.float32
        ):
            dt_c, a_c = dt.contiguous(), A.contiguous()
            dt_out, dA_cumsum, dA_last = _cumsum3(
                batch,
                seqlen,
                n_heads,
                chunk_size,
                "float16" if x.dtype == torch.float16 else "bfloat16",
                self.dt_softplus,
                dt_bias is not None,
            )(dt_c, a_c, a_c if dt_bias is None else dt_bias.contiguous())
        else:
            dt_out, dA_cumsum = self._ssd_chunk_cumsum_ops[x.dtype](dt, A, dt_bias)

        # cb[b,c,g,l,s] = C[b,c*Q+l,g,:] @ B[b,c*Q+s,g,:]^T for s <= l, else 0.
        cb = self._ssd_chunk_coupling_op(C, B)

        # No seq_idx: this composite does not segment a chunk, so the kernel is
        # built without that branch.
        chunk_states = self._chunk_state_op(x, B, dt_out, dA_cumsum)  # (B, C, H, P, N) float32

        # The state scan runs over the flattened P * N state.
        chunk_states_flat = chunk_states.reshape(batch, num_chunks, n_heads, d_head * d_state)
        # Last dA value per chunk (cumsum_v3 已经直接给出；旧路径要跨步拷贝）。
        dA_chunk_cumsum = (
            dA_last
            if (dA_last is not None and _da_last_enabled())
            else dA_cumsum[..., chunk_size - 1].contiguous()
        )  # (B, H, C)
        init_flat = (
            None
            if initial_states is None
            else initial_states.reshape(batch, n_heads, d_head * d_state)
        )
        if _direct_enabled() and _direct_ok(x.dtype, n_groups, d_state, chunk_size):
            # 12-01 新路径：passing 顺手写一份低精度副本、scan 内核直接吃它（不经过两个子 op）。
            dtype_str = "float16" if x.dtype == torch.float16 else "bfloat16"
            init_arg = (
                _zero_init(batch, n_heads * d_head * d_state, x.device)
                if init_flat is None
                else init_flat.reshape(batch, n_heads * d_head * d_state)
            )
            _pres = _passing_dual(
                batch, num_chunks, n_heads, d_head * d_state, dtype_str,
                initial=initial_states is not None,
            )(
                chunk_states_flat.view(batch, num_chunks, n_heads * d_head * d_state),
                dA_chunk_cumsum,
                init_arg,
            )
            # drop_y 版只返回 (Final, Yh)；旧的 fp32 `prev32` 本来就没有读者。
            if len(_pres) == 3:
                _prev32, final_states_flat, prev16 = _pres
            else:
                final_states_flat, prev16 = _pres
            cp = (
                C.view(batch, num_chunks, chunk_size, n_groups, d_state)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(batch * num_chunks * n_groups, chunk_size, d_state)
            )
            y = _scan_direct(
                batch, num_chunks, chunk_size, n_heads, n_groups, d_head, d_state, dtype_str
            )(
                cb,
                dA_cumsum,
                dt_out,
                x,
                cp,
                prev16.view(batch * num_chunks * n_heads, d_head, d_state),
            )
            return y, final_states_flat.reshape(batch, n_heads, d_head, d_state)

        prev_states_flat, final_states_flat = self._state_passing_op(
            chunk_states_flat, dA_chunk_cumsum, init_flat
        )
        prev_states = prev_states_flat.reshape(batch, num_chunks, n_heads, d_head, d_state)

        y = self._chunk_scan_op(x, cb, dA_cumsum, C, prev_states, dt_out)  # (B, S, H, P) float32
        return y, final_states_flat.reshape(batch, n_heads, d_head, d_state)

    def roof_key(self) -> str:
        """FLOPs are matmul contractions; priced on tensor cores."""
        return tensor_core_roof(self.last_call.tensors["x"][1])
