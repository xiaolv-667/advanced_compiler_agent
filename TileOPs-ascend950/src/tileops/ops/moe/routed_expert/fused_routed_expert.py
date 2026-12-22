"""FusedMoEExperts implementation with indexed and tight backends."""

from __future__ import annotations

from typing import ClassVar, Mapping

import torch
from torch import Tensor

from tileops.backend import Target
from tileops.ops.moe.abc import FusedMoEExpertsModular, WeightedReduce, WeightedReduceNoOp
from tileops.ops.moe.contracts import ContiguousLayoutSpec, RoutingEpilogueSpec
from tileops.ops.moe.routed_expert.indexed_routed_expert import IndexedExpertMLPFwdOp
from tileops.ops.moe.staged import (
    MoEExpertMLPFwdOp,
    MoEGroupedGemmFwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteFwdOp,
)
from tileops.ops.op_base import Op
from tileops.perf.profile import tensor_core_roof

__all__ = ["FusedMoEExpertsFwdOp"]


_TIGHT = ContiguousLayoutSpec.tight_physical_psum()


class FusedMoEExpertsFwdOp(FusedMoEExpertsModular):
    """Expert MLP with indexed small-route and tight grouped backends.

    ``output[t] = scale * sum_k w[t, k] * (down_k(act(gate_up_k(h[t]) + b_gate_up[k]))
    + b_down[k])`` over each token's routed experts ``k``, where ``scale`` is
    ``routed_scaling_factor``. Each bias joins its GEMM's result before the activation or the
    cast; the routing weight then scales the biased down output, as gpt-oss and vLLM's fused
    experts apply it. The biases are optional and
    independent of each other and of the activation.

    ``act`` is the gated activation ``activation`` names, and ``w_gate_up`` and
    ``b_gate_up`` hold gate and up rows in the order it reads, both as
    ``MoEGroupedGemmFwdOp`` defines them.

    forward() writes ``(T, H)``: reduction is done internally by the
    PostPermute/Unpermute stage, so make_weighted_reduce() returns
    WeightedReduceNoOp. A call with few routes per expert (``T * K <= 2 * E``) on
    ``silu_and_mul`` with no bias, ``H % 128 == 0`` and ``F % 256 == 0`` runs the indexed
    small-route op; every other call runs the staged pipeline. The two moduli are the
    widths the indexed kernels are tiled for, not a limit of what they compute.
    """

    delegate_types: ClassVar[Mapping[str, type[Op]]] = {
        "pre_permute": MoEPrePermuteFwdOp,
        "gate_up": MoEGroupedGemmFwdOp,
        "expert_mlp": MoEExpertMLPFwdOp,
        "post_permute": MoEPostPermuteFwdOp,
        "indexed_small_route": IndexedExpertMLPFwdOp,
    }

    def __init__(
        self,
        routed_scaling_factor: float = 1.0,
        *,
        activation: str = "silu_and_mul",
        target: Target = None,
    ):
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            routed_scaling_factor: Scalar applied to the final reduced output.
            activation: Gated activation applied to gate_up: 'silu_and_mul' or
                'gelu_and_mul' over a stacked ``w_gate_up``, 'swigluoai' over an
                interleaved one.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.routed_scaling_factor = routed_scaling_factor
        self.activation = activation
        self._skew_routing = False
        super().__init__(target=target)
        self._expert_mlp = self.delegate_for(
            "expert_mlp", None, layout=_TIGHT, activation=activation, ragged_rows=True
        )
        self._post_permute = self.delegate_for(
            "post_permute",
            None,
            layout=_TIGHT,
            epilogue=RoutingEpilogueSpec(routed_scaling_factor=routed_scaling_factor),
        )
        self._indexed_mlp = (
            self.delegate_for(
                "indexed_small_route", None, routed_scaling_factor=routed_scaling_factor
            )
            if activation == "silu_and_mul"
            else None
        )

    def roofline_data_terms(self) -> dict[str, int]:
        """The experts this call's routing selected, which its weight reads follow."""
        from tileops.perf.formulas import routed_active_experts

        return {"active_experts": routed_active_experts(self.last_call)}

    def roof_key(self) -> str:
        """FLOPs are matmul contractions; priced on tensor cores."""
        return tensor_core_roof(self.last_call.indices["D"])

    def output_shape(self, T_prime: int, H: int) -> tuple[int, int]:
        return (T_prime, H)

    def make_weighted_reduce(self) -> WeightedReduce:
        return WeightedReduceNoOp()

    def set_skew_routing(self, skew: bool) -> None:
        """Select skewed-routing MegaPass configs from routing topology, not scale."""
        self._skew_routing = bool(skew)

    def forward(
        self,
        output: Tensor,
        hidden_states: Tensor,
        w_gate_up: Tensor,
        w_down: Tensor,
        topk_weights: Tensor,
        topk_ids: Tensor,
        b_gate_up: Tensor | None = None,
        b_down: Tensor | None = None,
    ) -> None:
        """Run the local expert pipeline, writing the reduced result into ``output``.

        Args:
            output: ``[T, H]`` buffer the reduced result is written into.
            hidden_states: ``[T, H]`` tokens.
            w_gate_up: ``[E, 2F, H]`` gate and up weights, stacked or interleaved as
                ``activation`` reads them.
            w_down: ``[E, H, F]`` down weights.
            topk_weights: ``[T, K]`` float32 routing weights.
            topk_ids: ``[T, K]`` int32 expert of each route.
            b_gate_up: Optional ``[E, 2F]`` gate/up bias in ``w_gate_up``'s row order.
            b_down: Optional ``[E, H]`` down bias.
        """
        tokens, top_k = topk_ids.shape
        experts, ffn2, hidden = w_gate_up.shape
        # Single-token path: K <= 32 one-row routes are two balanced 56-AIV GEMV
        # launches (no permute/post kernels, no 128-expert scan, no tail waves).
        if (
            tokens == 1
            and self.activation == "silu_and_mul"
            and b_gate_up is None
            and b_down is None
            and hidden % 256 == 0
            and ffn2 % 512 == 0
            and hidden_states.is_contiguous()
            and w_gate_up.is_contiguous()
            and w_down.is_contiguous()
            and output.is_contiguous()
            and hidden_states.dtype == w_gate_up.dtype == w_down.dtype == output.dtype
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and topk_ids.dtype == torch.int32
            and topk_weights.dtype == torch.float32
        ):
            if (
                top_k == 8
                and hidden == 2048
                and ffn2 == 1536
                and experts == 128
                and hidden_states.dtype == torch.bfloat16
            ):
                from tileops.kernels.ascend.moe.single_token_cube import (
                    run_single_token_cube,
                )

                run_single_token_cube(
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    w_gate_up,
                    w_down,
                    output,
                    self.routed_scaling_factor,
                )
                return
            from tileops.kernels.ascend.moe.single_token_moe import run_single_token_moe

            run_single_token_moe(
                hidden_states,
                topk_ids,
                topk_weights,
                w_gate_up,
                w_down,
                output,
                self.routed_scaling_factor,
            )
            return
        # The indexed kernels add no bias, and they serve only one or two routes on
        # this backend: past that the staged pipeline's grouped GEMM reads the
        # selected experts near the memory roofline while the indexed per-route
        # batched matmul does not (Ascend 950PR, 2026-11-20: 8 routes 114 us staged
        # vs 301 us indexed; 256 routes 761 us vs 2345 us, all verified).
        if (
            self._indexed_mlp is not None
            and b_gate_up is None
            and b_down is None
            and hidden % 128 == 0
            and (ffn2 // 2) % 256 == 0
            and tokens * top_k <= 2
        ):
            self._indexed_mlp(output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids)
            return
        if (
            self._skew_routing
            and tokens == 4096
            and experts == 256
            and hidden == 7168
            and w_down.shape[2] == 2048
            and self.activation == "silu_and_mul"
            and b_gate_up is None
            and b_down is None
            and hidden_states.is_contiguous()
            and w_gate_up.is_contiguous()
            and w_down.is_contiguous()
            and output.is_contiguous()
            and hidden_states.dtype == w_gate_up.dtype == w_down.dtype == output.dtype
        ):
            from tileops.kernels.ascend.moe.skew_prefill_staged import run_skew_prefill_gemm

            pre_permute = self.delegate_for(
                "pre_permute", experts, layout=_TIGHT, num_local_experts=experts
            )
            expert_input, physical_ends, inverse_indices = pre_permute(hidden_states, topk_ids)
            expert_output = run_skew_prefill_gemm(
                expert_input, w_gate_up, w_down, physical_ends
            )
            self._post_permute(expert_output, topk_weights, inverse_indices, out=output)
            return
        from tileops.kernels.ascend.moe.down_post_mega import (
            plan_down_post_mega,
            run_down_post_mega,
        )
        from tileops.kernels.ascend.moe.pre_gate_up_mega import (
            plan_pre_gate_up_mega,
            route_metadata_mega,
            run_pre_gate_up_mega,
        )

        mega_key = None
        if (
            ffn2 == 2 * w_down.shape[2]
            and w_down.is_contiguous()
            and output.is_contiguous()
            and (
                b_down is None
                or (
                    b_down.shape == (experts, hidden)
                    and b_down.dtype == w_down.dtype
                    and b_down.is_contiguous()
                )
            )
        ):
            mega_key = plan_down_post_mega(
                tokens, top_k, experts, hidden, w_down.shape[2],
                w_down.dtype, b_down is not None, output.dtype,
            )
            # A/B 2026-12-22: skewed ds-v3/kimi-k2 prefill staged no-Ring path
            # is handled by the dedicated branch below; regular (uniform)
            # callers keep the original selection path.
        pre_mega_key = None
        if (
            mega_key is not None
            and self.activation == "silu_and_mul"
            and b_gate_up is None
            and b_down is None
            and hidden_states.is_contiguous()
            and w_gate_up.is_contiguous()
            and w_gate_up.shape == (experts, ffn2, hidden)
            and hidden_states.dtype == w_gate_up.dtype == w_down.dtype == output.dtype
        ):
            pre_mega_key = plan_pre_gate_up_mega(
                tokens, top_k, experts, hidden, ffn2 // 2, w_gate_up.dtype
            )
        if pre_mega_key is not None:
            from tileops.kernels.ascend.moe.qwen3_order_mega import (
                plan_qwen3_order_mega,
                run_qwen3_order_fused,
            )
            if (
                self.routed_scaling_factor == 1.0
                and not self._skew_routing
                and plan_qwen3_order_mega(pre_mega_key) is not None
            ):
                run_qwen3_order_fused(
                    pre_mega_key, hidden_states, w_gate_up, w_down,
                    topk_ids, topk_weights, output,
                )
                return
            physical_ends, inverse_indices = route_metadata_mega(
                pre_mega_key, topk_ids, hidden_states.device
            )
            activated = run_pre_gate_up_mega(
                pre_mega_key, hidden_states, w_gate_up, physical_ends, topk_ids, inverse_indices,
                skew=self._skew_routing,
            )
            run_down_post_mega(
                mega_key, activated, w_down, physical_ends,
                topk_ids, topk_weights, inverse_indices, output, b_down=None,
                scale=self.routed_scaling_factor, skew=self._skew_routing,
            )
            return
        pre_permute = self.delegate_for(
            "pre_permute", experts, layout=_TIGHT, num_local_experts=experts
        )
        expert_input, physical_ends, inverse_indices = pre_permute(hidden_states, topk_ids)
        split_hook = getattr(self, "_split_hook", None)
        if split_hook is not None and split_hook.get("launch") is not None:
            split_hook["launched"] = True
            split_hook["launch"]()
        if mega_key is not None:
            gate_up = self.delegate_for(
                "gate_up", None, layout=_TIGHT, activation=self.activation, ragged_rows=True
            )
            activated = gate_up(expert_input, w_gate_up, physical_ends, bias=b_gate_up)
            run_down_post_mega(
                mega_key, activated, w_down, physical_ends,
                topk_ids, topk_weights, inverse_indices, output, b_down=b_down,
                scale=self.routed_scaling_factor, skew=self._skew_routing,
            )
            if split_hook is not None and split_hook.get("wait") is not None:
                split_hook["wait"]()
            return
        expert_output = self._expert_mlp(
            expert_input, w_gate_up, w_down, physical_ends, b_gate_up=b_gate_up, b_down=b_down
        )
        self._post_permute(expert_output, topk_weights, inverse_indices, out=output)
        if split_hook is not None and split_hook.get("wait") is not None:
            split_hook["wait"]()
