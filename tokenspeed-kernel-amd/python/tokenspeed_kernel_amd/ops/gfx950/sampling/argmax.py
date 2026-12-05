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

"""Gluon argmax kernels optimized for AMD GFX950 sampling."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "launch_gluon_argmax_gfx950",
]

cdna4 = gl.amd.cdna4

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_OUT_DTYPES = (torch.int32, torch.int64)
_MIN_GLUON_VOCAB_SIZE = 4096
_INT32_MAX = gl.constexpr(2**31 - 1)
_scratch_cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


@gluon.jit
def _argmax_combine(value1, index1, value2, index2):
    take1 = (value1 > value2) | ((value1 == value2) & (index1 < index2))
    value = gl.where(take1, value1, value2)
    index = gl.where(take1, index1, index2)
    return value, index


@gluon.jit
def _normalize_argmax_sentinel(value, index):
    return gl.where((index == _INT32_MAX) | (value != value), -1, index)


# Logits a thread loads per loop pass of a split: 16 in 512 threads is an
# 8192-wide tile. Wider tiles and fewer threads were slower at 1-256 rows.
_TILE_ELEMS_PER_THREAD = 16
_NUM_WARPS = 8
_TILE = _TILE_ELEMS_PER_THREAD * 64 * _NUM_WARPS


@gluon.jit
def gluon_argmax_gfx950(
    logits,
    partial_values,
    partial_indices,
    out,
    stride_m: gl.constexpr,
    out_stride: gl.constexpr,
    N: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    SPLIT: gl.constexpr,
    TILE: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    """The best ``(value, index)`` of columns ``SPLIT split ..`` of one row.

    Each thread keeps the best of its own columns while the tiles stream by
    (an earlier column wins a tie, since columns only grow), and the threads
    reduce once at the end. A row of one split stores its index; otherwise
    ``gluon_argmax_reduce_gfx950`` reduces the row's splits.
    """
    row = gl.program_id(0)
    split = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout([LOAD_ELEMS], [64], [gl.num_warps()], [0])
    offs = gl.arange(0, TILE, layout=layout)
    best_val = gl.full([TILE], -float("inf"), gl.float32, layout)
    best_idx = gl.full([TILE], _INT32_MAX, gl.int32, layout)
    begin = split * SPLIT
    end = gl.minimum(begin + SPLIT, N)
    for start in range(begin, end, TILE):
        cols = start + offs
        mask = cols < end
        vals = cdna4.buffer_load(
            logits,
            row * stride_m + cols,
            mask=mask,
            other=-float("inf"),
            # Each logit is read once: non-temporal (`nt`) loads, 10-30% faster
            # at 32-256 rows of a 248320-wide vocabulary on MI350X.
            cache=".cg",
        ).to(gl.float32)
        # NaNs never win. A thread's first number wins even at -inf, so only
        # a thread without numbers keeps the sentinel index.
        valid = mask & (vals == vals)
        take = valid & ((vals > best_val) | (best_idx == _INT32_MAX))
        best_val = gl.where(take, vals, best_val)
        best_idx = gl.where(take, cols.to(gl.int32), best_idx)
    best_val, best_idx = gl.reduce(
        (best_val, best_idx), axis=0, combine_fn=_argmax_combine
    )
    if NUM_SPLITS == 1:
        best_idx = _normalize_argmax_sentinel(best_val, best_idx)
        gl.store(out + row * out_stride, best_idx.to(out.dtype.element_ty))
    else:
        partial_offset = row * NUM_SPLITS + split
        gl.store(partial_values + partial_offset, best_val)
        gl.store(partial_indices + partial_offset, best_idx)


# The row count varies per batch: one compiled variant serves all.
@gluon.jit(do_not_specialize=("rows",))
def gluon_argmax_reduce_gfx950(
    partial_values,
    partial_indices,
    out,
    rows,
    out_stride: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
):
    """Reduce each row's ``NUM_SPLITS`` partial results: one lane per row, 64
    rows per one-wave program."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    row = gl.program_id(0) * 64 + gl.arange(0, 64, layout=layout)
    live = row < rows
    best_val = gl.full([64], -float("inf"), gl.float32, layout)
    best_idx = gl.full([64], _INT32_MAX, gl.int32, layout)
    for split in gl.static_range(NUM_SPLITS):
        offset = row * NUM_SPLITS + split
        value = gl.load(partial_values + offset, mask=live, other=-float("inf"))
        index = gl.load(partial_indices + offset, mask=live, other=_INT32_MAX)
        best_val, best_idx = _argmax_combine(best_val, best_idx, value, index)
    best_idx = _normalize_argmax_sentinel(best_val, best_idx)
    gl.store(out + row * out_stride, best_idx.to(out.dtype.element_ty), mask=live)


def _validate_argmax_out(logits: torch.Tensor, out: torch.Tensor) -> None:
    if out.shape != (logits.shape[0],):
        raise ValueError(
            f"out must have shape (M,)={(logits.shape[0],)}, got {tuple(out.shape)}"
        )
    if out.dtype not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"out must be int32 or int64; got {out.dtype}")
    if out.device != logits.device:
        raise ValueError("out must be on the same device as logits")


def _argmax_torch_fallback(
    logits: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        _validate_argmax_out(logits, out)
    result = torch.argmax(logits, dim=-1)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _supports_gluon(logits: torch.Tensor) -> bool:
    if logits.dim() != 2 or not logits.is_cuda:
        return False
    if logits.dtype not in _SUPPORTED_DTYPES:
        return False
    if logits.shape[1] < _MIN_GLUON_VOCAB_SIZE:
        return False
    if logits.stride(1) != 1:
        return False
    return True


def _get_split_scratch(
    M: int, num_splits: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    stream = triton.runtime.driver.active.get_current_stream(device.index)
    key = (device.index, stream, M, num_splits)
    scratch = _scratch_cache.get(key)
    if scratch is None:
        partial_values = torch.empty(
            (M, num_splits), dtype=torch.float32, device=device
        )
        partial_indices = torch.empty((M, num_splits), dtype=torch.int32, device=device)
        scratch = (partial_values, partial_indices)
        # Never retain allocations from a graph-private pool for eager reuse.
        if not torch.cuda.is_current_stream_capturing():
            _scratch_cache[key] = scratch
    return scratch


def _select_config(M: int, N: int) -> int:
    """The number of splits of each row of ``M x N`` logits.

    A split is one program, and the launch is as long as its longest program:
    few rows take short splits, and more rows take longer ones so that the
    programs do not outnumber what runs at once. Measured on MI350X at 248320
    columns, where 16, 8 and 4 splits serve up to 32, 64 and more rows.
    """
    split_columns = 16384 if M <= 32 else 32768 if M <= 64 else 65536
    return triton.cdiv(N, split_columns)


# One row count per distinct :func:`_select_config` outcome, which changes at
# 33 and 65 rows; startup warmup compiles each.
_SELECT_TIER_ROWS = (1, 33, 65)


def _argmax_launch(
    logits: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    scratch: tuple[torch.Tensor, torch.Tensor],
) -> tuple:
    """The split kernel's grid and launch arguments of ``rows`` rows of ``logits``."""
    N = logits.shape[1]
    num_splits = scratch[0].shape[1]
    return (
        (rows, num_splits),
        (logits, *scratch, out),
        dict(
            stride_m=logits.stride(0),
            out_stride=out.stride(0),
            N=N,
            NUM_SPLITS=num_splits,
            # Whole tiles, so only a row's last split ends inside one.
            SPLIT=triton.cdiv(triton.cdiv(N, num_splits), _TILE) * _TILE,
            TILE=_TILE,
            LOAD_ELEMS=_TILE_ELEMS_PER_THREAD,
            num_warps=_NUM_WARPS,
        ),
    )


def _reduce_launch(
    out: torch.Tensor, rows: int, scratch: tuple[torch.Tensor, torch.Tensor]
) -> tuple:
    """The reduce kernel's grid and launch arguments after :func:`_argmax_launch`."""
    return (
        (triton.cdiv(rows, 64),),
        (*scratch, out, rows),
        dict(out_stride=out.stride(0), NUM_SPLITS=scratch[0].shape[1], num_warps=1),
    )


def _warm_argmax_variants(logits: torch.Tensor) -> None:
    """Compile what any row count and either output dtype launch for ``logits``.

    The row count picks the split count, and the sampler's buffer (int32) and
    the default output (int64) are different signatures, so a server's first
    batch of a new size would compile on the forward thread.
    """
    N = logits.shape[1]
    for rows in _SELECT_TIER_ROWS:
        splits = _select_config(rows, N)
        scratch = (
            torch.empty((rows, splits), dtype=torch.float32, device=logits.device),
            torch.empty((rows, splits), dtype=torch.int32, device=logits.device),
        )
        for dtype in _SUPPORTED_OUT_DTYPES:
            out = torch.empty((rows,), dtype=dtype, device=logits.device)
            _, args, kwargs = _argmax_launch(logits, out, rows, scratch)
            gluon_argmax_gfx950.warmup(*args, **kwargs, grid=(1,))._init_handles()
            if splits > 1:
                _, args, kwargs = _reduce_launch(out, rows, scratch)
                gluon_argmax_reduce_gfx950.warmup(
                    *args, **kwargs, grid=(1,)
                )._init_handles()


def launch_gluon_argmax_gfx950(
    logits: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    warm_variants: bool = False,
) -> torch.Tensor:
    """Row-wise argmax of ``logits`` into ``out`` (int32 or int64).

    ``warm_variants`` also compiles, without launching, every kernel and tile
    that other row counts and the other output dtype select
    (:func:`_warm_argmax_variants`).
    """
    if out is not None:
        _validate_argmax_out(logits, out)

    if not _supports_gluon(logits):
        return _argmax_torch_fallback(logits, out=out)

    M, N = logits.shape
    if out is None:
        out = torch.empty((M,), dtype=torch.int64, device=logits.device)
    if M == 0:
        return out

    if warm_variants:
        _warm_argmax_variants(logits)
    scratch = _get_split_scratch(M, _select_config(M, N), logits.device)
    grid, args, kwargs = _argmax_launch(logits, out, M, scratch)
    gluon_argmax_gfx950[grid](*args, **kwargs)
    if scratch[0].shape[1] > 1:
        grid, args, kwargs = _reduce_launch(out, M, scratch)
        gluon_argmax_reduce_gfx950[grid](*args, **kwargs)
    return out
