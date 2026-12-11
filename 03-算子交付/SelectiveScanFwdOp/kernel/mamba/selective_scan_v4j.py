"""Ascend 950 selective scan v4b: state in the lane dimension (64 lanes = 16 states x 4 ch).

The v4 body vectorizes over channels, which forces the state to be 16 separate 64-lane
registers *and* every per-(token,state) gating value to arrive as a scalar operand -- 12.7
cycles each on this part, 32 per token, 38% of the body; and the 16 state + 16 A registers
saturate the 6144 B (24 slot) vf stack so no cheaper form fits (see the note's slot table).

v4b turns the layout around: a lane is a (state, channel) pair, c*16 + n, so
  * the whole state of a block is ONE 64-lane register (and A is one more),
  * ``dt``/``u``/``z`` (per channel) and ``B``/``C`` (per state) both become ordinary vector
    operands -- no scalar operand, no broadcast, no 24-slot wall,
  * the readout ``y[c] = sum_n s[c,n] C[c,n]`` becomes a 4-step pairwise-add tree over the
    contiguous 16-lane groups (``vcpadd``), leaving the four channel sums in lanes 0..3,
  * a block therefore owns 4 channels, so there are dim/4 = 1280 blocks on the manifest case.

The per-channel operands are replicated across the 16 state lanes with a ``vgather2`` whose
index vector is built once per block (one instruction per tensor per token), which is how the
16x replication costs UB traffic instead of 16x HBM traffic.
"""

import functools
import os

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba.call_spec import SelectiveScanFwdInterface

__all__ = ["AscendSelectiveScanV4jKernel"]

# Channels per block: 64 lanes = states x channels, and dstate <= 16 keeps the 16-lane groups
# inside one vector register so vcpadd's four halvings land the four sums in lanes 0..3.
_CH = 4
_TOKEN_TILE = 128
_SIMT_THREADS = 256


def _legacy_forced() -> bool:
    return os.environ.get("TILEOPS_SS_LEGACY", "0") not in ("", "0", "false", "False")


def _v4g_disabled() -> bool:
    """``TILEOPS_SS_NO_V4G=1`` keeps v4b serving, for the A/B measurement."""
    return os.environ.get("TILEOPS_SS_NO_V4G", "0") not in ("", "0", "false", "False")


def _v4b_disabled() -> bool:
    """``TILEOPS_SS_NO_V4B=1`` keeps the earlier v4 path serving, for the A/B measurement."""
    return os.environ.get("TILEOPS_SS_NO_V4B", "0") not in ("", "0", "false", "False")


@functools.lru_cache(maxsize=64)
def _scan(dim, length, states, groups, dtype, skip, gate, bias, segmented, initial, softplus):
    batch = T.dynamic("batch")
    ch = _CH
    tile = _TOKEN_TILE
    lanes = _CH * states
    blocks = dim // ch
    per_group = dim // groups
    windows = length // tile
    wide = dtype == "float32"
    idx_dtype = "uint32" if wide else "uint16"
    idx = tuple(range(states))
    # 16-lane groups need log2(states) halvings to reach one sum per group, and the y staging
    # store always writes a full 64-lane vector.
    nsteps = states.bit_length() - 1
    # states=16 -> vcgadd(8-lane groups) + vcpadd(adjacent pairs) == the four 16-lane sums
    cg_first = states >= 16
    assert 1 << nsteps == states, "v4b needs a power-of-two dstate"
    ystride = 64

    @T.prim_func
    def main(
        U: T.Tensor((batch, dim, length), dtype),
        Delta: T.Tensor((batch, dim, length), dtype),
        A: T.Tensor((dim, states), "float32"),
        B_in: T.Tensor((batch, groups, length, states), dtype),
        C_in: T.Tensor((batch, groups, length, states), dtype),
        D: T.Tensor((dim,), "float32"),
        Z: T.Tensor((batch, dim, length), dtype),
        Bias: T.Tensor((dim,), "float32"),
        Seq: T.Tensor((batch, length), "int32"),
        Init: T.Tensor((batch, dim, states), "float32"),
        Y: T.Tensor((batch, dim, length), dtype),
        Final: T.Tensor((batch, dim, states), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            d0 = bx * ch
            g = d0 // per_group
            u_st = T.alloc_shared((ch, tile), dtype)
            d_st = T.alloc_shared((ch, tile), dtype)
            z_st = T.alloc_shared((ch, tile), dtype)
            b_st = T.alloc_shared((tile, states), dtype)
            c_st = T.alloc_shared((tile, states), dtype)
            b32 = T.alloc_shared((tile + 4, states), "float32")
            c32 = T.alloc_shared((tile + 4, states), "float32")
            # Replicated over the state lanes: lane c*states+n holds B/C[t, n] for all four
            # channels.  Built with one vector op per token, read by the body as one vld.
            # One 64-lane vector per per-channel constant, replicated over the state lanes.
            a_rep = T.alloc_shared((ystride,), "float32")
            bias_rep = T.alloc_shared((ystride,), "float32")
            d_rep = T.alloc_shared((ystride,), "float32")
            state_ub = T.alloc_shared((ystride,), "float32")
            # Per-token channel sums land in lanes 0..3 of a 64-lane store; this buffer keeps
            # them at tk*64 so the SimtVF pass can pick the four live lanes.
            y4 = T.alloc_shared((tile * ystride,), "float32")
            dtp = T.alloc_shared((ch, tile), "float32")
            gp = T.alloc_shared((ch, tile), "float32")
            dup = T.alloc_shared((ch, tile), "float32")
            bias_c = T.alloc_shared((ch,), "float32")
            d_c = T.alloc_shared((ch,), "float32")
            y_tr = T.alloc_shared((ch, tile), dtype)
            y_dm = T.alloc_shared((2, ch, tile), dtype)
            idx_u = T.alloc_shared((ystride,) if wide else (2 * ystride,), idx_dtype)
            idx_bc = T.alloc_shared((ystride,), "uint32")
            idx_pat = T.alloc_shared((ystride,), "uint32")
            # lane c -> lane (= n=0) of channel c: the group sums end up in lanes 0.._CH-1
            idx_sel = T.alloc_shared((ystride,), "uint32")
            idx_u32 = T.alloc_shared((ystride,), "uint32")

            with T.SimtVF(threads=_SIMT_THREADS):
                for i in T.Parallel(ystride):
                    c = i // states
                    n = i % states
                    # lanes past _CH*states carry no data and must not read past the block
                    if i < lanes:
                        a_rep[i] = A[d0 + c, n]
                        if bias:
                            bias_rep[i] = Bias[d0 + c]
                    if skip:
                        # lanes 0.._CH-1 carry the per-channel skip, matching where the
                        # group sums land
                        d_rep[i] = D[d0 + (i % _CH)]
                    if i < _CH:
                        # v4g reads bias_c here but never writes it; the per-channel copies
                        # are what the hoisted dtp/dup/y stages consume.
                        if bias:
                            bias_c[i] = Bias[d0 + i]
                        if skip:
                            d_c[i] = D[d0 + i]
                    idx_bc[i] = T.cast(n, "uint32")
                    idx_sel[i] = T.cast((i % _CH) * states, "uint32")
                    idx_u32[i] = T.cast((i // states) * tile, "uint32")
                    idx_pat[i] = T.cast(i % states, "uint32")
                # u/delta/z are read as channel c's token row, replicated over the state lanes.
                if wide:
                    for i in T.Parallel(ystride):
                        idx_u[i] = T.cast((i // states) * tile, "uint32")
                else:
                    for i in T.Parallel(2 * ystride):
                        idx_u[i] = T.cast((i // (2 * states)) * tile, "uint16")

            for b in T.serial(batch):
                with T.SimtVF(threads=_SIMT_THREADS):
                    for i in T.Parallel(ystride):
                        state_ub[i] = 0.0
                        if initial:
                            state_ub[i] = Init[b, d0 + i // states, i % states]

                for win in T.serial(windows):
                    tok = win * tile
                    T.copy(U[b, d0 : d0 + ch, tok : tok + tile], u_st)
                    T.copy(Delta[b, d0 : d0 + ch, tok : tok + tile], d_st)
                    if gate:
                        T.copy(Z[b, d0 : d0 + ch, tok : tok + tile], z_st)
                    T.copy(B_in[b, g, tok : tok + tile, 0:states], b_st)
                    T.copy(C_in[b, g, tok : tok + tile, 0:states], c_st)

                    with T.SimdVF():
                        m32 = T.simd.pset(32)
                        for i in range(tile * states // 64):
                            if wide:
                                T.simd.vsts(
                                    b32[i * (64 // states), 0],
                                    T.simd.vld(b_st[i * (64 // states), 0]),
                                    m32,
                                )
                                T.simd.vsts(
                                    c32[i * (64 // states), 0],
                                    T.simd.vld(c_st[i * (64 // states), 0]),
                                    m32,
                                )
                            else:
                                T.simd.vsts(
                                    b32[i * (64 // states), 0],
                                    T.simd.vcvt(
                                        T.simd.vld(b_st[i * (64 // states), 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    ),
                                    m32,
                                )
                                T.simd.vsts(
                                    c32[i * (64 // states), 0],
                                    T.simd.vcvt(
                                        T.simd.vld(c_st[i * (64 // states), 0], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    ),
                                    m32,
                                )

                    with T.SimtVF(threads=_SIMT_THREADS):
                        for c, i in T.Parallel(ch, tile):
                            v = T.cast(d_st[c, i], "float32")
                            if bias:
                                v = v + bias_c[c]
                            if softplus:
                                v = T.if_then_else(v > 20, v, T.log(1 + T.exp(T.min(v, 20))))
                            dtp[c, i] = v
                        # dt*u is per-channel; folding it here turns two per-token gathers
                        # plus a vcvt plus a vmul into a single gather in the body.
                        for c, i in T.Parallel(ch, tile):
                            dup[c, i] = dtp[c, i] * T.cast(u_st[c, i], "float32")
                        if gate:
                            for c, i in T.Parallel(ch, tile):
                                gz = T.cast(z_st[c, i], "float32")
                                gp[c, i] = gz / (1 + T.exp(-gz))

                    with T.SimdVF():
                        full = T.simd.pset(32)
                        iu = T.simd.alloc_local(1, idx_dtype)
                        iu32 = T.simd.alloc_local(1, "uint32")
                        ib = T.simd.alloc_local(1, "uint32")
                        acc = T.simd.alloc_local(1, "float32")
                        uv = T.simd.alloc_local(1, "float32")
                        dtv = T.simd.alloc_local(1, "float32")
                        dtu = T.simd.alloc_local(1, "float32")
                        t1 = T.simd.alloc_local(1, "float32")
                        t2 = T.simd.alloc_local(1, "float32")
                        st = T.simd.alloc_local(1, "float32")
                        isv = T.simd.alloc_local(1, "uint32")
                        av = T.simd.alloc_local(1, "float32")
                        biasv = T.simd.alloc_local(1, "float32")
                        dv = T.simd.alloc_local(1, "float32")
                        iu[0] = T.simd.vld(idx_u[0])
                        ipat = T.simd.alloc_local(1, "uint32")
                        braw = T.simd.alloc_local(1, "float32")
                        craw = T.simd.alloc_local(1, "float32")
                        ipat[0] = T.simd.vld(idx_pat[0])
                        isv[0] = T.simd.vld(idx_sel[0])
                        iu32[0] = T.simd.vld(idx_u32[0])
                        st[0] = T.simd.vld(state_ub[0])
                        av[0] = T.simd.vld(a_rep[0])
                        if bias:
                            biasv[0] = T.simd.vld(bias_rep[0])
                        if skip:
                            dv[0] = T.simd.vld(d_rep[0])
                        for tk in T.serial(tile):
                            # dt (= softplus(delta+bias)) and dt*u both arrive replicated
                            # over the 16 state lanes as one fp32 gather each.
                            dtv[0] = T.simd.vgather2(dtp[0, tk], iu32[0])
                            dtu[0] = T.simd.vgather2(dup[0, tk], iu32[0])
                            braw[0] = T.simd.vld(b32[tk, 0])
                            craw[0] = T.simd.vld(c32[tk, 0])
                            t1[0] = T.simd.vselr(braw[0], ipat[0])
                            t2[0] = T.simd.vselr(craw[0], ipat[0])
                            # s = s * exp(dt*A) + dt*u*B
                            st[0] = T.simd.vadd(
                                T.simd.vmul(
                                    T.simd.vexp(T.simd.vmul(dtv[0], av[0], full), full),
                                    st[0],
                                    full,
                                ),
                                T.simd.vmul(dtu[0], t1[0], full),
                                full,
                            )
                            acc[0] = T.simd.vmul(st[0], t2[0], full)
                            if cg_first:
                                acc[0] = T.simd.vcgadd(acc[0], full)
                                acc[0] = T.simd.vcpadd(acc[0], full)
                            else:
                                for _ in range(nsteps):
                                    acc[0] = T.simd.vcpadd(acc[0], full)
                            T.simd.vsts(y4[tk * ystride], acc[0], full)
                        T.simd.vsts(state_ub[0], st[0], full)

                    with T.SimtVF(threads=_SIMT_THREADS):
                        # Channel-major, matching Y's [B, D, S] layout: the four sums of token
                        # tk sit in lanes 0..3 of that token's 64-lane store.
                        for c, i in T.Parallel(ch, tile):
                            v = y4[i * ystride + c]
                            if skip:
                                v = v + d_c[c] * T.cast(u_st[c, i], "float32")
                            if gate:
                                v = v * gp[c, i]
                            y_tr[c, i] = T.cast(v, dtype)
                    T.copy(y_tr[0:ch, 0:tile], Y[b, d0 : d0 + ch, tok : tok + tile])

                with T.SimtVF(threads=_SIMT_THREADS):
                    for i in T.Parallel(lanes):
                        Final[b, d0 + i // states, i % states] = state_ub[i]

    return tilelang.compile(main, target="ascend", out_idx=[10, 11])


class AscendSelectiveScanV4jKernel(Kernel, SelectiveScanFwdInterface):
    """v4j: v4g with the per-token softplus/skip/gate chains hoisted out of the token loop.

    The census of v4g's generated token loop is 33 vector instructions and *four* gathers,
    not the 28/three the previous note claims: the `dt` softplus chain (bias add + vmins,
    vexp, vadds, vln, vcmps, vsel) was still recomputed per token although the preprocessing
    pass writes `dtp` (it was dead code), plus a leftover `vcvt(vgather2(z_st))` whose result
    is overwritten by the gate gather one line later.  This version reads the preprocessed
    `dtp` / `dup = dtp*u` with one gather each, and moves the `D*u` skip and the `silu`
    gate into the existing per-window y pass, leaving 15 instructions / 2 gathers per token.
    """

    devices = frozenset({"npu"})
    preferred_over = frozenset({"ascend", "ascend-v2", "ascend-v4", "ascend-v4b", "ascend-v4g"})

    @classmethod
    def refusal(cls, call):
        if _legacy_forced():
            return "TILEOPS_SS_LEGACY forces the pre-v4 path"
        if _v4g_disabled():
            return "TILEOPS_SS_NO_V4G keeps v4b for the A/B"
        if _v4b_disabled():
            return "TILEOPS_SS_NO_V4B keeps the earlier v4 path for the A/B"
        if call.has_seq_idx:
            return "v4b's packed-sequence reset is unverified; v2 serves it"
        if not call.softplus:
            return "v4b's no-softplus path is unverified; v2 serves it"
        if call.dstate > 16:
            return f"v4b packs states x {_CH} channels into 64 lanes, got dstate={call.dstate}"
        if call.seqlen % _TOKEN_TILE:
            return f"v4b walks {_TOKEN_TILE} tokens per DMA window, got seqlen={call.seqlen}"
        if call.dim % _CH:
            return f"v4b keeps {_CH} channels per block, got dim={call.dim}"
        if (call.dim // call.groups) % _CH:
            return f"v4b keeps a block inside one state group, got {call.dim // call.groups}"
        return super().refusal(call)

    def __init__(self, call):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index)
        self._run = _scan(
            call.dim,
            call.seqlen,
            call.dstate,
            call.groups,
            self.dtype_to_str(call.dtype),
            call.has_skip,
            call.has_gate,
            call.has_bias,
            call.has_seq_idx,
            call.has_init,
            call.softplus,
        )
        self._dim, self._states = call.dim, call.dstate
        self._float = torch.empty(call.dim, dtype=torch.float32, device=call.device)

    def forward(
        self,
        u,
        delta,
        A,
        B_in,
        C_in,
        D_in=None,
        z=None,
        delta_bias=None,
        seq_idx=None,
        initial_states=None,
    ):
        if seq_idx is None:
            seq_idx = torch.empty((u.shape[0], u.shape[2]), dtype=torch.int32, device=u.device)
        if initial_states is None:
            initial_states = torch.empty(
                (u.shape[0], self._dim, self._states), dtype=torch.float32, device=u.device
            )
        b_tok = B_in.permute(0, 1, 3, 2).contiguous()
        c_tok = C_in.permute(0, 1, 3, 2).contiguous()
        return self._run(
            u,
            delta,
            A,
            b_tok,
            c_tok,
            self._float if D_in is None else D_in,
            u if z is None else z,
            self._float if delta_bias is None else delta_bias,
            seq_idx,
            initial_states,
        )


register_kernel_type("SelectiveScanFwdOp", "ascend-v4j", AscendSelectiveScanV4jKernel)
