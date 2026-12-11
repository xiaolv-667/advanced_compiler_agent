"""Ascend implementations of attention kernel interfaces."""

from tileops.kernels.ascend.attention.dsa_decode import AscendDSADecodeKernel
from tileops.kernels.ascend.attention.fp8_lightning_indexer import AscendFP8LightningIndexerKernel
from tileops.kernels.ascend.attention.gqa_bwd import (
    AscendGQABwdKernel,
    AscendGQAPreprocessKernel,
)
from tileops.kernels.ascend.attention.gqa_dense_bwd import AscendGQADenseBwdKernel
from tileops.kernels.ascend.attention.gqa_lse import AscendGQADenseWithLSEKernel
from tileops.kernels.ascend.attention.mla_decode import AscendMLADecodeKernel
from tileops.kernels.ascend.attention.nsa_compressed_varlen import (
    AscendNSACompressedFwdVarlenKernel,
)
from tileops.kernels.ascend.attention.nsa_topk_varlen import AscendNSATopKVarlenKernel
from tileops.kernels.ascend.attention.nsa_varlen_unified import AscendNSAFwdVarlenKernel
from tileops.kernels.ascend.attention.paged_cache_write import AscendPagedKVCacheWriteKernel
from tileops.kernels.ascend.attention.gqa_dense import AscendGQADenseKernel
from tileops.kernels.ascend.attention.mla_varlen_fwd import AscendMLAVarlenFwdKernel

__all__ = [
    "AscendDSADecodeKernel",
    "AscendFP8LightningIndexerKernel",
    "AscendGQABwdKernel",
    "AscendGQADenseBwdKernel",
    "AscendGQADenseWithLSEKernel",
    "AscendGQAPreprocessKernel",
    "AscendMLADecodeKernel",
    "AscendNSACompressedFwdVarlenKernel",
    "AscendNSAFwdVarlenKernel",
    "AscendNSATopKVarlenKernel",
    "AscendPagedKVCacheWriteKernel",
    "AscendGQADenseKernel",
    "AscendMLAVarlenFwdKernel",
]
