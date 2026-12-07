# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The MTP draft's first step through ``QSAMonokernelLayer`` and the real
kernels: the prefix launch over the requests' verified rows and the live
rows' decode launch leave the caches and the live rows' outputs of each
request's own one-row decode steps. Random weights at the Qwen4-35B-A3B
dimensions; stand-ins hold the caches and tables that a served model's cache
pool and backends own. Runs where a platform has the monokernel."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    prepare_qwen4_exp_qsa_layer,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle import (  # noqa: E402
    AcceptedPrefixPublisher,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (  # noqa: E402
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer  # noqa: E402
from tokenspeed.runtime.models.qwen4_exp_monokernel import (  # noqa: E402
    MAX_ROWS,
    PREFIX_MAX_ROWS,
    QSAMonokernelLayer,
    Qwen4ExpMonokernelState,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Qwen4-35B-A3B's layer dimensions.
HIDDEN, LOWRANK, EXPERTS, TOP_K, INTER, HEADS, KV_HEADS = 2048, 256, 256, 8, 512, 16, 2
STREAMS = 4
WIDTH = STREAMS * HIDDEN
CHAIN = 4  # verified rows per request (3 draft tokens + 1)
PAGE, MAX_POS = 256, 4096
COMPRESS, RECENT_PAGE, COMPRESSED_PAGE = 4, 64, 256


def _weight(g, *shape, scale: float = 0.02) -> torch.Tensor:
    return (torch.randn(*shape, generator=g) * scale).bfloat16().cuda()


def _mixer(g) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random hyper-connection mixer as ``GatedResidualSimple`` holds it:
    the norm weight, the low-rank and inject rows (padded to whole 8-row
    groups) and the up projection."""
    inject = _weight(g, 4, WIDTH, scale=0.01)
    down = torch.cat([_weight(g, LOWRANK, WIDTH, scale=0.01), inject, inject * 0])
    return _weight(g, WIDTH, scale=0.1), down, _weight(g, WIDTH, LOWRANK, scale=0.05)


def _layer_tensors(g) -> dict:
    """A random QSA layer with BF16 experts (the MTP draft layer's format in
    the Quark checkpoint) and the model's final mixer."""
    norm_w, down, up = _mixer(g)
    return {
        "attn_mixer": _mixer(g),
        "qkv": _weight(g, (2 * HEADS + 2 * KV_HEADS) * 256, HIDDEN),
        "index_qk": _weight(g, 640, HIDDEN),
        "q_norm_w": _weight(g, 256, scale=0.1),
        "k_norm_w": _weight(g, 256, scale=0.1),
        "iq_norm_w": _weight(g, 128, scale=0.1),
        "ik_norm_w": _weight(g, 128, scale=0.1),
        "index_compress": COMPRESS,
        "index_topk_blocks": 512,
        "index_max_positions": 262144,
        "out": _weight(g, HIDDEN, HEADS * 256),
        "mlp_mixer": _mixer(g),
        "router_w": _weight(g, EXPERTS, HIDDEN),
        "shared_gate_w": _weight(g, 1, HIDDEN),
        "experts": "bf16",
        "top_k": TOP_K,
        "w13": _weight(g, EXPERTS, 2 * INTER, HIDDEN),
        "w2": _weight(g, EXPERTS, HIDDEN, INTER, scale=0.04),
        "shared_gu": _weight(g, 2 * INTER, HIDDEN),
        "shared_dn": _weight(g, HIDDEN, INTER, scale=0.04),
        "final_mixer": (norm_w, down[:LOWRANK], up),
    }


def _cos_sin() -> torch.Tensor:
    """The rotary cache: FP32 ``[MAX_POS, 64]`` = ``[cos | sin]``."""
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    freqs = torch.arange(MAX_POS, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], -1).cuda()


class _Rotary:
    def __init__(self) -> None:
        self.cos_sin_cache = _cos_sin()


class _Indexer:
    """The layer's QSA indexer without its projections: the cache fields of
    the pool, and ``QSAIndexer``'s own draft scratch."""

    compress_ratio = COMPRESS
    index_head_dim = 128
    draft_scratch = QSAIndexer.draft_scratch
    reset_draft_tags = QSAIndexer.reset_draft_tags

    def __init__(self) -> None:
        self._draft_scratch = {}

    def cache_fields(self, pool):
        return pool.raw_key, pool.compressed, pool.rope_position


class _RegularLayer(torch.nn.Module):
    """The regular layer's place in the bases: no forward of this test may
    reach it."""

    def forward(self, **kwargs):
        raise AssertionError("the forward took the regular layer's code")


class _Layer(QSAMonokernelLayer, _RegularLayer):
    """A packed last QSA layer: the launch also runs the final mixer."""

    def __init__(self, fused) -> None:
        super().__init__()
        self.layer_id = 0
        self.ple = None
        self.hidden_size, self.hc_count = HIDDEN, STREAMS
        self.rotary_emb = _Rotary()
        self.indexer = _Indexer()
        self.fused = fused
        self.folds_final_mixer = True
        self.monokernel_state = Qwen4ExpMonokernelState(
            torch.device("cuda"), fused.scratch_pairs, layers=1
        )


class _Pool:
    """The cache pool's fields of the layer (clones of ``fields``)."""

    def __init__(self, fields: dict) -> None:
        for name, value in fields.items():
            setattr(self, name, value.clone())

    def get_kv_buffer(self, layer_id: int):
        assert layer_id == 0
        return self.k_cache, self.v_cache


@dataclass
class _PageView:
    page_table: torch.Tensor
    kernel_page_size: int


@dataclass
class _Metadata:
    seq_lens: torch.Tensor
    qsa_block_table: torch.Tensor
    recent_block_table: torch.Tensor


class _Attention:
    """The full-attention backend: the requests' K / V page table."""

    def __init__(self, page_table: torch.Tensor) -> None:
        self.page_table = page_table

    def group_view(self, group_id, bs):
        return _PageView(self.page_table[:bs], PAGE)

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        del seq_lens


class _IndexerBackend:
    """The QSA indexer backend: the requests' lengths and index tables.
    Publishing the accepted lengths writes the lengths buffer, as
    ``QSAIndexerBackend`` does."""

    def __init__(self, is_draft: bool, metadata: _Metadata, attention) -> None:
        self.is_draft = is_draft
        self.metadata = metadata
        self.full_attn_backend = attention

    def metadata_for(self, forward_mode):
        return self.metadata

    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        self.metadata.seq_lens[: seq_lens.shape[0]].copy_(seq_lens)


def _backend(is_draft: bool, seq_lens, tables) -> Qwen4ExpBackend:
    """The model's composite backend over the stand-ins, for requests of
    lengths ``seq_lens`` with ``tables`` (full, QSA and recent pages)."""
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=PAGE,
        context_len=MAX_POS,
        max_bs=MAX_ROWS,
        max_resident_requests=MAX_ROWS,
        pd_disaggregation_enabled=False,
        speculative_num_steps=CHAIN - 1,
        speculative_num_draft_tokens=CHAIN,
        is_draft=is_draft,
        draft_block_decode=False,
        components=(
            MHAConfig(
                backend_name="qsa",
                num_attention_heads=HEADS,
                num_kv_heads=KV_HEADS,
                head_dim=256,
                attn_tp_size=1,
                cache_layer_types=("full_attention",),
                sliding_window_tokens=None,
            ),
        ),
    )
    attention = _Attention(tables[0])
    metadata = _Metadata(seq_lens.int().cuda(), tables[1], tables[2])
    indexer = _IndexerBackend(is_draft, metadata, attention)
    return Qwen4ExpBackend(config, attention, None, indexer)


def _forward(layer, backend, pool, hidden, positions, narrowing=None, live=None):
    """One forward of the model's last layer: ``(output streams, LM head
    input)``."""
    bs = backend.indexer_backend.metadata.seq_lens.shape[0]
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=bs,
        num_extends=0,
        input_num_tokens=hidden.shape[0],
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
        gather_ids=live,
        draft_narrowing=narrowing,
    )
    state = layer.monokernel_state
    state.start_step()
    out, residual = layer(
        positions=positions.cuda(),
        hidden_states=hidden,
        residual=None,
        ctx=ctx,
        input_ids=None,
    )
    assert residual is None
    lm_head_input = state.finish_step()
    torch.cuda.synchronize()
    return out, lm_head_input


@pytest.mark.parametrize(
    ("accepted", "padded"),
    [
        pytest.param((1, 4, 2, 3), 0, id="4_requests"),
        pytest.param((2, 4, 1), 1, id="3_requests_in_the_graph_of_4"),
    ],
)
def test_draft_first_step_of_16_verified_rows_equals_decode_steps(accepted, padded):
    """4 requests' first draft step (16 verified rows, 4 live rows), and 3
    requests' in the decode graph of 4 (the fourth request is the graph's
    padding: length 1, no pages, position 0).

    Each request's K / V are those of one-row decode steps over all its
    verified rows, its index keys those of decode steps over its accepted
    rows, and its live row's output streams and LM head input those of the
    decode step of its last accepted token: bit for bit. The padded request
    changes only page 0, which no request owns."""
    g = torch.Generator().manual_seed(11 + padded)
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=MAX_ROWS, tensors=_layer_tensors(g), dense_tiled=False
    )
    if fused is None:
        pytest.skip("no Qwen4-Exp monokernel on this platform")
    layer = _Layer(fused)
    live_requests = len(accepted)
    requests = live_requests + padded
    rows = requests * CHAIN
    assert MAX_ROWS < rows == PREFIX_MAX_ROWS
    # Each request's first verified position.
    starts = (997, 1502, 64, 2051)[:live_requests]
    hidden = (torch.randn(rows, WIDTH, generator=g) * 3).bfloat16().cuda()

    def table(pages: int) -> torch.Tensor:
        """Each live request's own pages; the padded request has page 0."""
        owned = torch.randperm(live_requests * pages, generator=g) + 1
        owned = owned.view(live_requests, pages)
        return torch.cat([owned, owned.new_zeros(padded, pages)]).int().cuda()

    tables = (
        table(MAX_POS // PAGE),
        table(MAX_POS // COMPRESSED_PAGE),
        table(MAX_POS // RECENT_PAGE),
    )
    slots = (live_requests * (MAX_POS // PAGE) + 1) * PAGE
    ring_pages = live_requests * (MAX_POS // RECENT_PAGE) + 1
    compressed_pages = live_requests * (MAX_POS // COMPRESSED_PAGE) + 1
    fields = {
        "k_cache": torch.randn(slots, KV_HEADS, 256, generator=g).bfloat16().cuda(),
        "v_cache": torch.randn(slots, KV_HEADS, 256, generator=g).bfloat16().cuda(),
        "compressed": (torch.randn(compressed_pages, 64, 1, 128, generator=g) * 0.1)
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, COMPRESS, 1, 128, generator=g)
        .bfloat16()
        .cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device="cuda"),
    }
    for r, start in enumerate(starts):
        ring = int(tables[2][r, start // RECENT_PAGE])
        fields["rope_position"][ring] = (start // COMPRESS) * COMPRESS

    # The first step: the verified rows end at each request's length; the
    # step publishes the accepted lengths. The padded request has length 1.
    lengths = torch.tensor([s + CHAIN for s in starts] + [1] * padded)
    frontier = torch.tensor([s + a for s, a in zip(starts, accepted)] + [1] * padded)
    positions = torch.tensor(
        [s + t for s in starts for t in range(CHAIN)] + [0] * (padded * CHAIN)
    )
    live = torch.tensor(
        [r * CHAIN + a - 1 for r, a in enumerate(accepted)]
        + [r * CHAIN for r in range(live_requests, requests)]
    ).cuda()
    draft = _backend(True, lengths, tables)
    first_step = _Pool(fields)
    out, lm_head_input = _forward(
        layer,
        draft,
        first_step,
        hidden,
        positions,
        narrowing=AcceptedPrefixPublisher(draft, frontier.int().cuda()),
        live=live,
    )
    assert out.shape == (requests, WIDTH)
    assert lm_head_input.shape == (requests, HIDDEN)
    assert draft.indexer_backend.metadata.seq_lens.tolist() == frontier.tolist()

    # Each request's own decode steps, one token a forward.
    every_step, accepted_steps = _Pool(fields), _Pool(fields)
    for r, a in enumerate(accepted):
        request_tables = tuple(t[r : r + 1].contiguous() for t in tables)
        for t in range(CHAIN):
            row = r * CHAIN + t
            position = torch.tensor([starts[r] + t])
            target = _backend(False, position + 1, request_tables)
            step = _forward(layer, target, every_step, hidden[row : row + 1], position)
            if t == a - 1:
                assert torch.equal(out[r], step[0][0])
                assert torch.equal(lm_head_input[r], step[1][0])
            if t < a:
                _forward(layer, target, accepted_steps, hidden[row : row + 1], position)
    # Page 0 is no request's.
    for name in ("k_cache", "v_cache"):
        ours, theirs = getattr(first_step, name), getattr(every_step, name)
        assert torch.equal(ours[PAGE:], theirs[PAGE:]), name
    for name in ("compressed", "raw_key", "rope_position"):
        ours, theirs = getattr(first_step, name), getattr(accepted_steps, name)
        assert torch.equal(ours[1:], theirs[1:]), name
    # The steps wrote: the comparison is not of untouched caches.
    assert not torch.equal(first_step.k_cache[PAGE:], fields["k_cache"][PAGE:])
    assert not torch.equal(first_step.raw_key[1:], fields["raw_key"][1:])
