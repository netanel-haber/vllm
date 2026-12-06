# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA caches of Nemotron Shortcut in its block-outer KV cache.

The KV cache is block-outer (`BLHNC`), as Kimi K3's: each block is one row
that holds every SDSA layer's core page, then every indexer page, and a GDP
group's block holds several GDP states at their own size in the same row. An
SDSA layer's core and indexer caches share its KV cache group (one block
table), so the indexer maps the keys it selects to core cache slots.
"""

from dataclasses import dataclass, fields
from typing import Self

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MLAAttentionSpec,
    get_kv_quant_mode,
)

# Suffixes of an SDSA layer's cache names (SdsaAttention's prefix + suffix).
SDSA_CORE_SUFFIX = ".core"
SDSA_INDEXER_SUFFIX = ".indexer"
SDSA_INDEXER_CACHE_SUFFIX = f"{SDSA_INDEXER_SUFFIX}.cache"


class SelfAddressed:
    """An SDSA cache written at slots that already address its kernel pages,
    as Kimi K3's indexer cache: its metadata builder derives them from the
    block table (`SdsaPagesMetadataBuilder`), so vLLM computes none, and may
    split a packed block row into the 64-token pages the SDSA kernels take."""

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @classmethod
    def from_spec(cls, spec: AttentionSpec) -> Self:
        return cls(**{f.name: getattr(spec, f.name) for f in fields(spec) if f.init})


@dataclass(frozen=True, kw_only=True)
class SdsaCoreSpec(SelfAddressed, AttentionSpec):
    """The SDSA core's K/V cache."""


@dataclass(frozen=True, kw_only=True)
class SdsaIndexerSpec(SelfAddressed, MLAAttentionSpec):
    """The SDSA indexer's key cache."""


# Layer types (`layer_types` in the text config) by the cache they hold.
SDSA_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")


def num_mtp_sdsa_layers(vllm_config: VllmConfig) -> int:
    """SDSA layers of a Nemotron Shortcut MTP draft head, which share the
    target's attention group: one block, or one per predict step."""
    spec_config = vllm_config.speculative_config
    draft = spec_config.draft_model_config if spec_config is not None else None
    if draft is None or draft.hf_config.model_type != "nemotron_shortcut_mtp":
        return 0
    config = draft.hf_text_config
    if getattr(config, "mtp_use_repeated_layer", False):
        return 1
    return getattr(config, "num_nextn_predict_layers", 1)


def num_sdsa_and_gdp_layers(vllm_config: VllmConfig) -> tuple[int, int]:
    """The whole model's SDSA and GDP layer counts, on every PP stage alike."""
    config = vllm_config.model_config.hf_text_config
    layer_types = list(getattr(config, "layer_types", None) or ())
    num_gdp = sum(t in GDP_LAYER_TYPES for t in layer_types)
    if getattr(config, "index_topk", None) is None:
        # Without SDSA, the attention layers are plain full attention.
        return 0, num_gdp
    num_sdsa = sum(t in SDSA_LAYER_TYPES for t in layer_types)
    return num_sdsa + num_mtp_sdsa_layers(vllm_config), num_gdp


def sdsa_core_cache_dtypes(vllm_config: VllmConfig) -> tuple[str, ...]:
    """The KV cache dtypes of the model's SDSA cores: the target's, then an
    MTP head's if it has its own (`speculative_config.kv_cache_dtype`)."""
    target = vllm_config.cache_config.cache_dtype
    spec_config = vllm_config.speculative_config
    draft = spec_config.kv_cache_dtype if spec_config is not None else None
    return (target,) if draft is None or draft == target else (target, draft)


def packed_block_size(
    num_sdsa: int,
    num_gdp: int,
    core_bytes_per_token: int,
    indexer_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
    num_draft_sdsa: int = 0,
    draft_core_bytes_per_token: int | None = None,
) -> int:
    """The smallest block whose SDSA row holds a GDP group's states.

    As Kimi K3's `packed_dsa_block_size`, a row holds
    `cdiv(num_gdp, cdiv(num_gdp, num_sdsa))` states: the fewest GDP groups
    that SDSA rows can hold, with their layers spread evenly (8 states for 32
    GDP layers and 8 or 9 SDSA layers). The planner (`_get_packed_kv_cache_groups`)
    caps a GDP group at the states the unpadded row holds, so the unpadded row
    must hold them. The block is a multiple of `alignment`, which the
    platform makes whole kernel pages of every attention backend; the planner
    pads the row to whole core and indexer kernel pages (each spec's
    `block_stride_alignment`). `num_draft_sdsa` of the SDSA layers (an MTP
    head's) may hold their core K/V in another format.
    """
    states_per_row = cdiv(num_gdp, cdiv(num_gdp, num_sdsa))
    if draft_core_bytes_per_token is None:
        draft_core_bytes_per_token = core_bytes_per_token
    row_bytes_per_token = (
        num_sdsa * indexer_bytes_per_token
        + (num_sdsa - num_draft_sdsa) * core_bytes_per_token
        + num_draft_sdsa * draft_core_bytes_per_token
    )
    return alignment * cdiv(
        states_per_row * state_bytes, alignment * row_bytes_per_token
    )


def indexer_bytes_per_token(vllm_config: VllmConfig) -> int:
    """Bytes per key the block is sized for: the smallest indexer format of
    the model, so the row holds its GDP states whatever each layer uses.

    The format follows `get_sdsa_config`, which needs the indexer's key
    projection for "auto", so it is read from this worker's SDSA layers. These
    may differ (e.g. an MTP head the quantization skips keeps BF16 keys), and
    the planner pads the row to every format's kernel page. Without any (no
    SDSA layer built in this process), it takes the config's explicit
    `sdsa_indexer_dtype`, else the smallest format SDSA has.
    """
    from vllm.config.vllm import get_layers_from_vllm_config
    from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaIndexerCache
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import INDEXER_FORMATS

    dtypes = {
        layer.sdsa_config.indexer_dtype
        for layer in get_layers_from_vllm_config(vllm_config, SdsaIndexerCache).values()
    }
    if not dtypes:
        config = vllm_config.model_config.hf_text_config
        dtypes = {getattr(config, "sdsa_indexer_dtype", "auto")}
    if "auto" in dtypes:
        dtypes = set(INDEXER_FORMATS)
    return min(sum(INDEXER_FORMATS[dtype][1:]) for dtype in dtypes)


def sdsa_core_bytes_per_token(vllm_config: VllmConfig, cache_dtype: str) -> int:
    """Bytes per token of an SDSA core cache in `cache_dtype`, as the
    platform sizes the target's (`Platform._align_hybrid_block_size`)."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
        SdsaAttentionBackend,
    )

    model_config = vllm_config.model_config
    spec = AttentionSpec(
        block_size=1,
        num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
        head_size=model_config.get_head_size(),
        dtype=(
            model_config.dtype
            if cache_dtype == "auto"
            else STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
        ),
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    return SdsaAttentionBackend.customize_spec(spec).page_size_bytes


def packed_sdsa_block_size(
    vllm_config: VllmConfig,
    core_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """`get_packed_hybrid_block_size` of Nemotron Shortcut, as Kimi K3's
    `packed_dsa_block_size`: the block of a row that holds GDP states, or None
    without both SDSA and GDP layers (the platform then sets the block size).

    `state_bytes` is this TP rank's GDP state, so the block shrinks with TP:
    the SDSA caches (one replicated K/V head, and the indexer) do not shard.
    `core_bytes_per_token` is the target's; an MTP head with its own KV cache
    dtype (e.g. NVFP4 next to an fp8 target) holds its core in that format.
    """
    num_sdsa, num_gdp = num_sdsa_and_gdp_layers(vllm_config)
    if not (num_sdsa and num_gdp):
        return None
    core_dtypes = sdsa_core_cache_dtypes(vllm_config)
    draft_core = None
    if len(core_dtypes) > 1:
        draft_core = sdsa_core_bytes_per_token(vllm_config, core_dtypes[1])
    return packed_block_size(
        num_sdsa,
        num_gdp,
        core_bytes_per_token,
        indexer_bytes_per_token(vllm_config),
        state_bytes,
        alignment,
        num_draft_sdsa=num_mtp_sdsa_layers(vllm_config),
        draft_core_bytes_per_token=draft_core,
    )
