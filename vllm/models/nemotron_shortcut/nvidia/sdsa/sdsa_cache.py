# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA caches of Nemotron Shortcut: their names, and the model's SDSA
and GDP layers that hold them and the GDP states."""

from dataclasses import dataclass, fields
from typing import Self

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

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
