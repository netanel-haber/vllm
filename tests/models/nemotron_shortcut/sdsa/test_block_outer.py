# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The block-outer (BLHNC) KV cache of Nemotron Shortcut, on CPU: the
deployments the model refuses, its block size and KV cache groups, the prefill
plan of an NVFP4 MTP head, and the core's own pages."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer, mamba_layer
from vllm.config import CacheConfig, KVTransferConfig
from vllm.models.nemotron_shortcut.nvidia.gdp import gdp_state_dtype, gdp_state_shape
from vllm.models.nemotron_shortcut.nvidia.model import (
    NemotronShortcutForCausalLM,
    check_supported,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa import backend
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    SdsaConfig,
    SdsaPrefillPlan,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
    sdsa_core_cache_dtypes,
)
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from ..utils import make_config

# A Nemotron Shortcut model: 8 SDSA layers (9 with the MTP head), 32 GDP layers
# and 4 MLP layers; fp8 core K/V (one 256-dim head: 512 B per token) and BF16
# indexer keys (256 B per token).
MODEL_LAYERS = ["linear_attention"] + ["shortcut_moe_gdp"] * 3 + ["shortcut_moe_attn"]
MODEL_LAYERS = MODEL_LAYERS * 8 + ["mlp"] * 4
MODEL_GDP = dict(
    gdp_num_heads=24,
    gdp_num_groups=24,
    gdp_head_dim=64,
    gdp_key_head_dim=128,
    gdp_num_householder=3,
    gdp_conv_kernel=4,
)
MTP = 7
CORE_BYTES = 512
INDEXER_BYTES = 256
GDP_SHAPES = gdp_state_shape(
    1,
    MODEL_GDP["gdp_num_groups"],
    MODEL_GDP["gdp_num_heads"],
    MODEL_GDP["gdp_key_head_dim"],
    MODEL_GDP["gdp_head_dim"],
    MODEL_GDP["gdp_conv_kernel"],
    MODEL_GDP["gdp_num_householder"],
    MTP,
)
GDP_DTYPES = gdp_state_dtype(torch.bfloat16, "auto")


def vllm_config(
    *,
    draft_cache_dtype: str | None = None,
    kv_connector: str | None = None,
    pp: int = 1,
    hisparse: bool = False,
) -> SimpleNamespace:
    """A stand-in vLLM config, with an MTP head, holding the fields the model
    and the planner read."""
    text_config = make_config(
        layer_types=MODEL_LAYERS,
        index_topk=2048,
        head_dim=256,
        sdsa_indexer_dtype="bf16",
        **MODEL_GDP,
    )
    cache_config = CacheConfig(
        block_size=64, cache_dtype="fp8", enable_prefix_caching=True
    )
    cache_config.kv_cache_layout = "BLHNC"
    draft = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="nemotron_shortcut_mtp"),
        hf_text_config=SimpleNamespace(mtp_use_repeated_layer=True),
        use_mla=False,
        get_num_kv_heads=lambda _: 1,
        get_head_size=lambda: 256,
    )
    transfer = None
    if kv_connector is not None:
        transfer = KVTransferConfig(kv_connector=kv_connector, kv_role="kv_both")
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            architecture="NemotronShortcutForCausalLM",
            dtype=torch.bfloat16,
            use_mla=False,
            # As ModelConfig reads them from the text config.
            get_num_kv_heads=lambda _: text_config.num_key_value_heads,
            get_head_size=lambda: text_config.head_dim,
        ),
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=draft,
            draft_parallel_config=None,
            num_speculative_tokens=MTP,
            kv_cache_dtype=draft_cache_dtype,
        ),
        num_speculative_tokens=MTP,
        kv_transfer_config=transfer,
        attention_config=SimpleNamespace(
            hisparse_config=object() if hisparse else None
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
        use_flashinfer_replayssm=False,
    )


@pytest.fixture(autouse=True)
def default_layout(monkeypatch):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(hisparse=True), "HiSparse is not supported yet"),
        (dict(pp=2), "PP is not supported yet"),
        # An NVFP4 MTP head next to an fp8 target is NVFP4 SDSA K/V too.
        (
            dict(draft_cache_dtype="nvfp4", kv_connector="NixlConnector"),
            "NVFP4 SDSA K/V with a KV connector",
        ),
    ],
)
def test_refuses_unsupported(change, reason):
    """The model refuses what it does not support yet when it is built, before
    KV cache planning."""
    with pytest.raises(ValueError, match=reason):
        check_supported(vllm_config(**change))


def test_nvfp4_mtp_head_takes_the_token_prefill_core():
    """Regression: an NVFP4 MTP head next to an fp8 target shares the step's
    prefill plan, which must take the token core, the one NVFP4 converts by key
    position on (the head's first prefill failed when the plan followed the
    target's fp8)."""
    dtypes = sdsa_core_cache_dtypes(vllm_config(draft_cache_dtype="nvfp4"))
    assert dtypes == ("fp8", "nvfp4")
    core = SdsaConfig().prefill(
        heads=32, context=4096, rows=4096, kv_cache_dtype="nvfp4"
    )
    assert core == "token"


def layer_configs(block_size: int) -> dict:
    """Every SDSA core and indexer cache, and every GDP state, in layer order
    (each indexer right after its core), as the workers report them. The
    attention specs take whole 64-token kernel blocks, as
    `customize_attention_spec` sets for the SDSA backends; the MTP head's core
    is NVFP4 (144 B per token for K and for V)."""
    core = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.uint8,
        block_stride_alignment=MultipleOf(64),
    )
    index = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=INDEXER_BYTES,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
        block_stride_alignment=MultipleOf(64),
    )
    gdp = MambaSpec(
        block_size=block_size,
        shapes=GDP_SHAPES,
        dtypes=GDP_DTYPES,
        block_stride_alignment=1,
    )
    mtp_core = replace(core, head_size=144, head_size_v=144)
    configs = {}
    for i, layer_type in enumerate(MODEL_LAYERS + ["shortcut_moe_attn"]):
        prefix = f"model.layers.{i}"
        if layer_type == "shortcut_moe_attn":
            is_mtp = i == len(MODEL_LAYERS)
            configs[f"{prefix}.self_attn.attn.core"] = full_layer(
                mtp_core if is_mtp else core
            )
            configs[f"{prefix}.self_attn.attn.indexer.cache"] = full_layer(index)
        elif layer_type != "mlp":
            configs[f"{prefix}.mixer"] = mamba_layer(
                gdp, enable_prefix_caching=True, num_speculative_blocks=MTP
            )
    return configs


def test_block_outer_row():
    """The planner packs the block the model sizes: each SDSA indexer cache in
    its core's group, and each of the 4 GDP groups 8 states. An NVFP4 MTP head
    next to an fp8 target holds its core in 288 B per token, not 512, and the
    block is sized for that row."""
    config = vllm_config(draft_cache_dtype="nvfp4")
    state_bytes = sum(
        math.prod(shape) * dtype.itemsize
        for shape, dtype in zip(GDP_SHAPES, GDP_DTYPES, strict=True)
    )
    hook = NemotronShortcutForCausalLM.get_packed_hybrid_block_size
    block_size = hook(config, CORE_BYTES, state_bytes, 64)
    configs = layer_configs(block_size)
    groups = get_kv_cache_groups(config, configs)
    sdsa = [g for g in groups if any(n.endswith(".core") for n in g.layer_names)]
    assert len(sdsa) == 1
    cores = [name for name in sdsa[0].layer_names if name.endswith(".core")]
    assert len(cores) == 9
    assert sorted(sdsa[0].layer_names) == sorted(
        cores + [name.removesuffix(".core") + ".indexer.cache" for name in cores]
    )
    gdp_groups = [g for g in groups if g is not sdsa[0]]
    assert [len(group.layer_names) for group in gdp_groups] == [8] * 4


def test_core_reads_its_own_pages() -> None:
    """The core reads its K/V through its own block table, never the
    indexer's: the decode rows' (one per request, or the flattened tokens'
    requests) and the prefill requests' rows of it."""
    core_table = torch.arange(12, dtype=torch.int32).view(4, 3) + 100
    indexer_table = torch.arange(12, dtype=torch.int32).view(4, 3)
    core = SimpleNamespace(block_table=core_table)
    decodes = SimpleNamespace(
        block_table=indexer_table[:2], num_decodes=2, table_rows=None
    )
    rows = torch.tensor([0, 0, 1])  # unequal decodes flattened to tokens
    flattened = SimpleNamespace(
        block_table=indexer_table[rows], num_decodes=3, table_rows=rows
    )
    for indexer, own_rows in ((decodes, core_table[:2]), (flattened, core_table[rows])):
        assert torch.equal(backend.core_decode_table(core, indexer), own_rows)
    plan = SimpleNamespace(block_table=indexer_table[2:4], table_rows=slice(2, 4))
    pages = SdsaPrefillPlan.core_pages(plan, core_table)
    assert torch.equal(pages, core_table[2:4])
