"""The arithmetic of litetune's int4: GPTQ on the grid litert-quantizer stores, and the readback.

numpy only, and nothing of litetune: `int4_gptq` copies this file beside the scripts it runs
inside the export environment, and the tests import it with the host interpreter. litetune's
own modules never import it, so litetune itself does not depend on numpy.

The grid is the one the quantizer's blockwise int4 writes (litert-quantizer
0.12.0): signed 4-bit integers in [-8, 7] (`uniform_quantize_tensor.py:37-45`),
one scale per row and 32 input columns, symmetric, no zero point; the scale rounded to a bf16
mantissa and stored as fp16 (`transformations/quantize_tensor.py:131-136`,
`uniform_quantize_tensor.py:601-606`).

A float checkpoint whose weights are exactly `q * s` on that grid is read back by the
quantizer's `dequantized_weight_recovery` (`algorithms/uniform_quantize/
dequantized_weight_recovery.py`): the scale of a block is the least non-zero gap between its
absolute values with 0 included, and the integers are the values over that scale. Version
0.12.0 also re-derives the scale of a block that gap reads wrong (`_repair_sparse_groups`).
`readable` re-does that reading, storage rounding included, and `make_recoverable` changes the
few blocks it would read wrong, so that the bundle holds exactly the integers computed here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

QMIN, QMAX = -8, 7
GROUP = 32
# Clip ratios tried per group: the scale is (ratio * max |w|) / 7 with the least squared
# error of the rounded group. 1.0 alone is round-to-nearest min-max.
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
DAMP = 0.01
BLOCKSIZE = 128
# The quantizer's floor for a scale (`uniform_quantize_tensor.py`,
# `dequantized_weight_recovery.py`).
MIN_SCALE = np.float32(1e-9)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))) & np.uint64(
        0xFFFF0000
    )
    return rounded.astype(np.uint32).view(np.float32)


def stored_scale(s: np.ndarray) -> np.ndarray:
    """What a blockwise scale becomes in the file: a bf16 mantissa, stored as fp16."""
    return bf16_round(np.asarray(s, dtype=np.float32)).astype(np.float16).astype(np.float32)


def _round(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Integers of `w` (rows, k) at per-row scale `s` (rows,), in [QMIN, QMAX]."""
    safe = np.where(s > 0, s, np.float32(1.0))
    q = np.rint(w / safe[:, None])
    return np.clip(np.where(s[:, None] > 0, q, 0), QMIN, QMAX).astype(np.int8)


def group_scale(w: np.ndarray, clip: bool = True) -> np.ndarray:
    """One stored scale per row of a (rows, GROUP) group: the clip ratio of least error."""
    w = np.asarray(w, dtype=np.float32)
    amax = np.maximum(np.abs(w).max(axis=1), MIN_SCALE)
    ratios = CLIP_RATIOS if clip else (1.0,)
    best = best_err = None
    for r in ratios:
        s = stored_scale(amax * np.float32(r) / np.float32(QMAX))
        err = ((_round(w, s).astype(np.float32) * s[:, None] - w) ** 2).sum(axis=1)
        if best is None or best_err is None:
            best, best_err = s, err
        else:
            better = err < best_err
            best = np.where(better, s, best)
            best_err = np.where(better, err, best_err)
    assert best is not None
    return best.astype(np.float32)


def check_shape(w: np.ndarray) -> None:
    if w.ndim != 2 or w.shape[1] % GROUP:
        raise ValueError(f"a weight of shape {w.shape} has no whole blocks of {GROUP} columns")


def rtn(w: np.ndarray, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Round to nearest on the grid: (integers (rows, cols) int8, scales (rows, cols/32))."""
    w = np.asarray(w, dtype=np.float32)
    check_shape(w)
    rows, cols = w.shape
    q = np.empty((rows, cols), dtype=np.int8)
    scales = np.empty((rows, cols // GROUP), dtype=np.float32)
    for g in range(cols // GROUP):
        block = w[:, g * GROUP : (g + 1) * GROUP]
        s = group_scale(block, clip)
        scales[:, g] = s
        q[:, g * GROUP : (g + 1) * GROUP] = _round(block, s)
    return q, scales


def inverse_factor(h: np.ndarray, damp: float = DAMP) -> np.ndarray:
    """The upper Cholesky factor of the damped inverse Hessian GPTQ updates with.

    Weights that share an input (q, k and v; gate and up) share it: computed once per input.
    """
    return _inverse_cholesky_upper(h, damp)


def _inverse_cholesky_upper(h: np.ndarray, damp: float) -> np.ndarray:
    h = np.array(h, dtype=np.float64)
    diag = np.diag(h).copy()
    dead = diag == 0
    diag[dead] = 1.0
    diag += damp * float(np.mean(diag))
    np.fill_diagonal(h, diag)
    hinv = np.linalg.inv(np.linalg.cholesky(h))
    hinv = hinv.T @ hinv  # H^-1
    return np.linalg.cholesky(hinv).T.astype(np.float32)


def gptq(
    w: np.ndarray,
    h: np.ndarray,
    damp: float = DAMP,
    blocksize: int = BLOCKSIZE,
    clip: bool = True,
    hinv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GPTQ (Frantar et al., 2022) of `w` (rows, cols) given the input Hessian `h` (cols, cols).

    Columns are quantised in order; each one's rounding error is spread over the columns not
    yet quantised through the inverse Hessian's Cholesky factor. A group's scale is taken from
    the updated weights when its first column is reached. Columns whose input never varied
    (zero diagonal) are set to zero. Returns (integers, scales) as `rtn` does.
    """
    w = np.array(w, dtype=np.float32)
    check_shape(w)
    rows, cols = w.shape
    if h.shape != (cols, cols):
        raise ValueError(f"a Hessian of shape {h.shape} for a weight of shape {w.shape}")
    if blocksize % GROUP:
        raise ValueError(f"blocksize {blocksize} is not a multiple of {GROUP}")
    w[:, np.diag(h) == 0] = 0
    if hinv is None:
        hinv = _inverse_cholesky_upper(h, damp)
    q = np.zeros((rows, cols), dtype=np.int8)
    scales = np.zeros((rows, cols // GROUP), dtype=np.float32)
    s = np.zeros(rows, dtype=np.float32)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        w1 = w[:, i1:i2].copy()
        e1 = np.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % GROUP == 0:
                s = group_scale(w1[:, i : i + GROUP], clip)
                scales[:, col // GROUP] = s
            column = w1[:, i]
            qi = _round(column[:, None], s)[:, 0]
            q[:, col] = qi
            err = (column - qi.astype(np.float32) * s) / hinv1[i, i]
            w1[:, i:] -= np.outer(err, hinv1[i, i:])
            e1[:, i] = err
        w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
    return q, scales


# int4 with one scale a row (channelwise): the grid litert-quantizer's min-max channelwise int4
# writes (litert-quantizer 0.12.0, `uniform_quantize_tensor.py`, `tensor_zp_scale_from_min_max`
# and `uniform_quantize`): symmetric, the scale max |row| / 7 kept as float32 (floored at 1e-9,
# not rounded as a block's is), the integers the row over it, rounded and clipped to [-8, 7].
# Over its own scale no value of a row passes 7, so the grid is [-7, 7]. GPTQ's row scale is
# rounded to a bf16 mantissa: then 7 * s, and that over 7, are exact in float32, and a row whose
# largest |integer| is 7 is read by the quantizer back to the same scale and the same integers
# (`minmax_rows`, `readable_rows`).
ROW_QMAX = 7


def _round_rows(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Integers of `w` (rows, k) at per-row scale `s` (rows,), in [-ROW_QMAX, ROW_QMAX]."""
    return np.clip(_round(w, s), -ROW_QMAX, ROW_QMAX).astype(np.int8)


def row_scale(w: np.ndarray, clip: bool = True) -> np.ndarray:
    """One scale per row of `w` (rows, k): bf16 of (ratio * max |row|) / 7 for the clip ratio of
    least squared error (`CLIP_RATIOS`). A row whose 7 * scale would fall under the quantizer's
    1e-9 floor gets 0: its integers are all 0, the values the quantizer reads it to."""
    w = np.asarray(w, dtype=np.float32)
    amax = np.abs(w).max(axis=1) if w.size else np.zeros(w.shape[0], np.float32)
    ratios = CLIP_RATIOS if clip else (1.0,)
    best = best_err = None
    for r in ratios:
        s = bf16_round(amax * np.float32(r) / np.float32(ROW_QMAX))
        s = np.where(s * np.float32(ROW_QMAX) >= MIN_SCALE, s, np.float32(0)).astype(np.float32)
        err = ((_round_rows(w, s).astype(np.float32) * s[:, None] - w) ** 2).sum(axis=1)
        if best is None or best_err is None:
            best, best_err = s, err
        else:
            better = err < best_err
            best = np.where(better, s, best)
            best_err = np.where(better, err, best_err)
    assert best is not None
    return best.astype(np.float32)


def rtn_rows(w: np.ndarray, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Round to nearest on the channelwise grid: (integers (rows, cols) int8, scales (rows,))."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"a weight of shape {w.shape} is not 2-D")
    s = row_scale(w, clip)
    return _round_rows(w, s), s


def gptq_rows(
    w: np.ndarray,
    h: np.ndarray,
    damp: float = DAMP,
    blocksize: int = BLOCKSIZE,
    clip: bool = True,
    hinv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GPTQ of `w` (rows, cols) onto the channelwise grid, as `gptq` does onto blocks: each
    row's scale is taken once, from the weight before any column is quantised (`row_scale`),
    and each column's rounding error is spread over the columns after it. Any input width.
    Returns (integers, scales (rows,)) as `rtn_rows` does."""
    w = np.array(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"a weight of shape {w.shape} is not 2-D")
    rows, cols = w.shape
    if h.shape != (cols, cols):
        raise ValueError(f"a Hessian of shape {h.shape} for a weight of shape {w.shape}")
    w[:, np.diag(h) == 0] = 0
    if hinv is None:
        hinv = _inverse_cholesky_upper(h, damp)
    s = row_scale(w, clip)
    q = np.zeros((rows, cols), dtype=np.int8)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        w1 = w[:, i1:i2].copy()
        e1 = np.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            column = w1[:, i]
            qi = _round_rows(column[:, None], s)[:, 0]
            q[:, i1 + i] = qi
            err = (column - qi.astype(np.float32) * s) / hinv1[i, i]
            w1[:, i:] -= np.outer(err, hinv1[i, i:])
            e1[:, i] = err
        w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
    return q, s


def dequantize_rows(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The float weights the channelwise grid stands for: q * s, in float32."""
    return q.astype(np.float32) * np.asarray(s, np.float32)[:, None]


def minmax_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the quantizer's min-max channelwise int4 stores for float `values` (rows, cols):
    per row the scale max |row| / 7 (at least 1e-9 / 7) in float32, and the row over it,
    rounded and clipped to [-8, 7]. Returns (integers, scales (rows,))."""
    v = np.asarray(values, dtype=np.float32)
    bound = np.maximum(np.abs(v).max(axis=1), MIN_SCALE)
    s = (bound / np.float32(ROW_QMAX)).astype(np.float32)
    return np.clip(np.rint(v / s[:, None]), QMIN, QMAX).astype(np.int8), s


def readable_rows(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per row: True where the quantizer's min-max reading of q * s gives back exactly q * s."""
    values = dequantize_rows(q, s)
    q2, s2 = minmax_rows(values)
    return np.asarray((dequantize_rows(q2, s2) == values).all(axis=1))


def make_recoverable_rows(
    q: np.ndarray, s: np.ndarray, w: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Change the rows the min-max reading would not give back exactly; return (q, s, rows
    changed). Such a row has no integer of magnitude 7, so the quantizer would read it with a
    smaller scale: its element nearest to 7 -- by its float value in `w` over the scale, else by
    its integer -- is set to +-7, with its sign. A row whose integers are all 0 is given scale 0."""
    q = np.array(q, dtype=np.int8)
    s = np.array(s, dtype=np.float32)
    changed = 0
    for r in np.flatnonzero(~readable_rows(q, s)):
        row = q[r]
        if not row.any() or s[r] == 0:
            q[r], s[r] = 0, 0
        else:
            pull = np.asarray(w[r], np.float32) / s[r] if w is not None else row.astype(np.float32)
            j = int(np.argmax(np.abs(pull)))
            row[j] = -ROW_QMAX if pull[j] < 0 else ROW_QMAX
        changed += 1
    if not readable_rows(q, s).all():
        raise ValueError("rows remain that the quantizer's min-max reading would not give back")
    return q, s, changed


# The clip ratios `affine_scale` tries: 1, 0.975, ... 0.6.
AFFINE_RATIOS = tuple(1.0 - i / 40 for i in range(17))


def affine_scale(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One scale and one 4-bit zero point per row of a (rows, block) group, for codes 0..15 that
    stand for (code - zero point) * scale: the range of least squared error among the group's own
    (0 included, so 0 is always a value) with either end or both clipped by `AFFINE_RATIOS`."""
    w = np.asarray(w, dtype=np.float32)
    low = np.minimum(w.min(axis=1), np.float32(0))
    high = np.maximum(w.max(axis=1), np.float32(0))
    best_s = best_z = best_err = None
    for ratio in AFFINE_RATIOS:
        r = np.float32(ratio)
        ends = (
            ((low, high),)
            if ratio == 1.0
            else ((low * r, high * r), (low * r, high), (low, high * r))
        )
        for lo, hi in ends:
            s = np.maximum(hi - lo, MIN_SCALE) / np.float32(15)
            z = np.rint(-lo / s).astype(np.float32)  # in 0..15: 0 is between lo and hi
            q = np.clip(np.rint(w / s[:, None]) + z[:, None], 0, 15)
            err = (((q - z[:, None]) * s[:, None] - w) ** 2).sum(axis=1)
            if best_s is None or best_z is None or best_err is None:
                best_s, best_z, best_err = s, z, err
            else:
                better = err < best_err
                best_s = np.where(better, s, best_s)
                best_z = np.where(better, z, best_z)
                best_err = np.where(better, err, best_err)
    assert best_s is not None and best_z is not None
    return best_s.astype(np.float32), best_z.astype(np.float32)


def gptq_affine(
    w: np.ndarray, h: np.ndarray, block: int, hinv: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPTQ, as `gptq`, on the grid ONNX's MatMulNBits holds with zero points: codes 0..15, one
    float32 scale and one zero point per row and `block` columns. Returns (codes (rows, cols)
    uint8, scales, zero points (rows, cols/block) uint8)."""
    w = np.array(w, dtype=np.float32)
    rows, cols = w.shape
    if cols % block or BLOCKSIZE % block:
        raise ValueError(f"a weight of shape {w.shape} has no whole blocks of {block} columns")
    if h.shape != (cols, cols):
        raise ValueError(f"a Hessian of shape {h.shape} for a weight of shape {w.shape}")
    w[:, np.diag(h) == 0] = 0
    if hinv is None:
        hinv = inverse_factor(h)
    codes = np.zeros((rows, cols), dtype=np.uint8)
    scales = np.zeros((rows, cols // block), dtype=np.float32)
    zeros = np.zeros((rows, cols // block), dtype=np.uint8)
    s = z = np.zeros(rows, dtype=np.float32)
    for i1 in range(0, cols, BLOCKSIZE):
        i2 = min(i1 + BLOCKSIZE, cols)
        w1 = w[:, i1:i2].copy()
        e1 = np.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % block == 0:
                s, z = affine_scale(w1[:, i : i + block])
                scales[:, col // block], zeros[:, col // block] = s, z
            q = np.clip(np.rint(w1[:, i] / s) + z, 0, 15)
            codes[:, col] = q
            err = (w1[:, i] - (q - z) * s) / hinv1[i, i]
            w1[:, i:] -= np.outer(err, hinv1[i, i:])
            e1[:, i] = err
        w[:, i2:] -= e1 @ hinv[i1:i2, i2:]
    return codes, scales, zeros


def rtn_affine(w: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Round to nearest on `gptq_affine`'s grid, each block's range by `affine_scale`."""
    w = np.asarray(w, dtype=np.float32)
    rows, cols = w.shape
    if cols % block:
        raise ValueError(f"a weight of shape {w.shape} has no whole blocks of {block} columns")
    codes = np.zeros((rows, cols), dtype=np.uint8)
    scales = np.zeros((rows, cols // block), dtype=np.float32)
    zeros = np.zeros((rows, cols // block), dtype=np.uint8)
    for g in range(cols // block):
        part = w[:, g * block : (g + 1) * block]
        s, z = affine_scale(part)
        scales[:, g], zeros[:, g] = s, z
        codes[:, g * block : (g + 1) * block] = np.clip(
            np.rint(part / s[:, None]) + z[:, None], 0, 15
        )
    return codes, scales, zeros


def dequantize_affine(codes: np.ndarray, scales: np.ndarray, zeros: np.ndarray) -> np.ndarray:
    """The float weights `gptq_affine`'s grid stands for: (code - zero point) * scale."""
    rows, cols = codes.shape
    shifted = codes.reshape(rows, scales.shape[1], -1).astype(np.float32) - zeros[..., None].astype(
        np.float32
    )
    return (shifted * scales[..., None].astype(np.float32)).reshape(rows, cols)


def dequantize(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The float weights the grid stands for: q * s, in float32."""
    return q.astype(np.float32) * np.repeat(scales.astype(np.float32), GROUP, axis=1)


def weighted_error(w: np.ndarray, wq: np.ndarray, h: np.ndarray) -> float:
    """sum over rows of (w - wq) H (w - wq)^T: the output error the Hessian weighs."""
    d = np.asarray(w, np.float64) - np.asarray(wq, np.float64)
    return float(((d @ np.asarray(h, np.float64)) * d).sum())


def readback(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What `dequantized_weight_recovery` stores for float `values` (rows, cols).

    Per block of 32: the scale is the least gap above 1e-9 between the sorted absolute values
    with 0 appended (at least 1e-9), the integers are the values over it rounded and clipped,
    and the scale is then stored as `stored_scale` does. Returns (integers, stored scales).
    """
    v = np.asarray(values, dtype=np.float32)
    check_shape(v)
    rows, cols = v.shape
    blocks = v.reshape(rows, cols // GROUP, GROUP)
    a = np.concatenate([np.abs(blocks), np.zeros((rows, cols // GROUP, 1), np.float32)], axis=2)
    gaps = np.diff(np.sort(a, axis=2), axis=2)
    gaps = np.where(gaps > 1e-9, gaps, np.inf).min(axis=2)
    r = np.where(np.isinf(gaps), MIN_SCALE, np.maximum(gaps, MIN_SCALE)).astype(np.float32)
    q = np.clip(np.rint(blocks / r[..., None]), QMIN, QMAX).astype(np.int8)
    return q.reshape(rows, cols), stored_scale(r)


def readable(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Per block (rows, cols/32): True where the readback gives back exactly q * s."""
    values = dequantize(q, scales)
    q2, s2 = readback(values)
    back = dequantize(q2, s2)
    rows, cols = values.shape
    same = back.reshape(rows, cols // GROUP, GROUP) == values.reshape(rows, cols // GROUP, GROUP)
    return np.asarray(same.all(axis=2))


def make_recoverable(
    q: np.ndarray, scales: np.ndarray, w: np.ndarray | None = None
) -> tuple[np.ndarray, int]:
    """Change the blocks the readback would not give back exactly; return (q, blocks changed).

    Such a block has no one-step gap between its levels (|q| in {2, 5}, say), or a single
    non-zero value whose own magnitude would become the scale and lose bits in storage. One
    one-step gap fixes both: a zero element is set to +-1 -- the one whose float value in `w`
    lies nearest to rounding away from zero, with its sign -- or, in a block with no zeros, the
    element of least |q| is set to +-1.
    """
    q = np.array(q, dtype=np.int8)
    scales = np.asarray(scales, dtype=np.float32)
    rows, cols = q.shape
    changed = 0
    for _ in range(3):
        bad = np.argwhere(~readable(q, scales))
        if not len(bad):
            return q, changed
        for r, b in bad:
            lo, hi = b * GROUP, (b + 1) * GROUP
            block = q[r, lo:hi]
            zeros = np.flatnonzero(block == 0)
            if len(zeros):
                if w is not None and scales[r, b] > 0:
                    pull = np.asarray(w[r, lo:hi], np.float32)[zeros] / scales[r, b]
                    k = int(np.argmax(np.abs(pull)))
                    block[zeros[k]] = -1 if pull[k] < 0 else 1
                else:
                    block[zeros[0]] = 1
            else:
                j = int(np.argmin(np.abs(block.astype(np.int16))))
                block[j] = -1 if block[j] < 0 else 1
            changed += 1
    if not readable(q, scales).all():
        raise ValueError("blocks remain that the quantizer's readback would not give back")
    return q, changed


# float16's least normal value: the scale a block whose codes are all 0 is given where its
# weight has no positive scale to lend it (`int4_scales`). Any positive scale gives back 0.
LEAST_NORMAL_FP16 = np.float16(2.0**-14)


def zero_scale_blocks(
    scales: np.ndarray, codes: np.ndarray, block: int
) -> tuple[np.ndarray, np.ndarray, np.float16]:
    """A blockwise int4 weight's blocks stored with a scale of 0, of them the ones whose every
    code is 0, and the scale those can be given: (zero, silent zero, scale).

    `scales` is the weight's (rows, cols / block) float16 scales and `codes` its INT4 data as
    the file packs it, (rows, cols / 2) bytes, two codes a byte: a block's codes are block / 2
    bytes of its row, all 0 exactly when its codes are. The scale is the least positive one
    of the weight, `LEAST_NORMAL_FP16` where it has none.
    """
    scales = np.asarray(scales)
    rows, count = scales.shape
    held = np.asarray(codes, dtype=np.uint8).reshape(rows, count, block // 2)
    zero = scales == 0
    silent = ~(held != 0).any(axis=2)
    positive = scales[scales > 0]
    fill = np.float16(positive.min()) if positive.size else LEAST_NORMAL_FP16
    return zero, zero & silent, fill


def unpack_int4(raw: np.ndarray, count: int) -> np.ndarray:
    """INT4 tensor data as the file packs it: two per byte, the low nibble first."""
    raw = np.asarray(raw, dtype=np.uint8)
    lo = (raw & 0x0F).astype(np.int8)
    hi = (raw >> 4).astype(np.int8)
    lo = np.where(lo > 7, lo - 16, lo)
    hi = np.where(hi > 7, hi - 16, hi)
    return np.stack([lo, hi], axis=1).reshape(-1)[:count].astype(np.int8)


def match_exact(
    shipped: Iterable[tuple[str, np.ndarray]],
    checkpoint: Mapping[str, np.ndarray],
    folds: Sequence[Mapping] = (),
) -> dict:
    """Pair the shipped weights with the checkpoint's one to one, value for value.

    `shipped` are the dequantised int4 weights read out of the bundle; `checkpoint` the float
    weights the GPTQ step put on the grid. Each shipped weight takes a checkpoint weight it
    equals that no other has taken. One with none left that is byte-identical to a shipped
    weight already seen (the exporter storing one weight twice) is counted under
    `duplicates`. One that equals none is tried as weights the exporter fused, row after row
    (Gemma 3's authored-model builder stores q, k and v as one weight): it matches when its rows
    are, in order, whole checkpoint weights of its width no other has taken, each equal value
    for value (`fused`). One that is none of those is tried, where the checkpoint's config
    declares a constant a converter folds into some weights (`folds`, `declared_folds`), as one
    of those weights multiplied by that constant (`scaled`, `scaled_match`); no other weight and
    no other constant. Any other is `unmatched`. A checkpoint
    weight no shipped one took is `absent`: GPTQ wrote it and the bundle does not hold it.
    """
    by_shape: dict[tuple[int, ...], list[str]] = {}
    for name, arr in checkpoint.items():
        by_shape.setdefault(tuple(arr.shape), []).append(name)
    used: set[str] = set()
    seen: dict[tuple[tuple[int, ...], bytes], str] = {}
    pairs: list[dict] = []
    unmatched: list[dict] = []
    duplicates: list[dict] = []
    fused: list[dict] = []
    scaled: list[dict] = []
    read_back: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, arr in shipped:
        digest = (tuple(arr.shape), hashlib.sha256(np.ascontiguousarray(arr).tobytes()).digest())
        hit = None
        for name in by_shape.get(tuple(arr.shape), []):
            ref = checkpoint[name]
            if name not in used and np.array_equal(ref, arr):
                hit = name
                break
        if hit is None and digest in seen:
            # As many equal checkpoint weights as there are are matched first; a copy beyond
            # them is the exporter storing one weight twice.
            duplicates.append({"tensor": label, "same_as": seen[digest]})
            continue
        seen.setdefault(digest, label)
        parts = _fused_parts(arr, checkpoint, used) if hit is None else None
        if parts:
            used.update(parts)
            fused.append({"tensor": label, "weights": parts})
            continue
        if hit is None and folds and arr.ndim == 2 and arr.shape[1] % GROUP == 0:
            found = _scaled_of(
                arr, by_shape.get(tuple(arr.shape), []), checkpoint, used, read_back, folds
            )
            if found is not None:
                used.add(found[0])
                scaled.append({"tensor": label, "weight": found[0], "factor": found[1]})
                continue
        if hit is None:
            closest = None
            for name in by_shape.get(tuple(arr.shape), []):
                diff = float(np.abs(checkpoint[name] - arr).max())
                if closest is None or diff < closest[1]:
                    closest = (name, diff)
            unmatched.append(
                {
                    "tensor": label,
                    "shape": list(arr.shape),
                    "closest": closest[0] if closest else None,
                    "max_abs_diff": closest[1] if closest else None,
                }
            )
        else:
            used.add(hit)
            pairs.append({"tensor": label, "weight": hit})
    return {
        "shipped": len(pairs) + len(fused) + len(scaled) + len(unmatched),
        "equal": len(pairs) + len(fused) + len(scaled),
        "written_matched": len(pairs) + sum(len(f["weights"]) for f in fused) + len(scaled),
        "unmatched": unmatched,
        "duplicates": duplicates,
        "fused": fused,
        "scaled": scaled,
        "absent": sorted(set(checkpoint) - used),
        "pairs": pairs,
    }


def _scaled_of(
    arr: np.ndarray,
    names: list[str],
    checkpoint: Mapping[str, np.ndarray],
    used: set[str],
    read_back: dict[str, tuple[np.ndarray, np.ndarray]],
    folds: Sequence[Mapping],
) -> tuple[str, float] | None:
    """The untaken checkpoint weight `arr` is a declared fold of, and the constant measured."""
    mine = readback(arr)
    for name in names:
        if name in used:
            continue
        expected = [f["factor"] for f in folds if _module_of(name) in f["modules"]]
        if not expected:
            continue
        if name not in read_back:
            read_back[name] = readback(checkpoint[name])
        for factor in expected:
            measured = scaled_match(mine, read_back[name], factor)
            if measured is not None:
                return name, measured
    return None


def _module_of(name: str) -> str:
    """`model.layers.3.self_attn.o_proj.weight` -> `o_proj`: the module a weight belongs to."""
    parts = name.split(".")
    return parts[-2] if len(parts) > 1 and parts[-1] == "weight" else parts[-1]


# The constants a config declares that a converter folds into the weights of named modules,
# and which: measured on Granite 4.1, whose `residual_multiplier` (0.22) the exporter folded
# into o_proj and down_proj, where the readback read GPTQ's integers at scales 0.22 times GPTQ's.
KNOWN_FOLDS: Mapping[str, tuple[str, ...]] = {"residual_multiplier": ("o_proj", "down_proj")}


def declared_folds(config: Mapping) -> list[dict]:
    """The folds a checkpoint's `config.json` declares (`KNOWN_FOLDS`), in it or its
    `text_config`: each constant, with the modules it goes into. A constant of 1 (or within
    `SCALE_FACTOR_TOLERANCE` of it) folds nothing; a missing or non-numeric one is none."""
    found: list[dict] = []
    for block in (config, config.get("text_config")):
        if not isinstance(block, Mapping):
            continue
        for key, modules in KNOWN_FOLDS.items():
            value = block.get(key)
            if not isinstance(value, int | float):  # True is 1 and False 0: neither folds
                continue
            if value > 0 and abs(float(value) - 1.0) > SCALE_FACTOR_TOLERANCE:
                fold = {"key": key, "factor": float(value), "modules": list(modules)}
                if fold not in found:
                    found.append(fold)
    return found


# A constant within this of 1 is no constant folded in: scales that differ from GPTQ's by
# their storage rounding alone are a readback gone wrong, never accepted as scaled.
SCALE_FACTOR_TOLERANCE = 2.0**-7
# Room for the float32 arithmetic between the converter's product and the readback's scale.
_SCALE_SLACK = 1e-6


def _bf16_interval(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The values bf16 rounding (to nearest) takes to each of `s`, positive bf16 values."""
    s = np.asarray(s, np.float64)
    e = np.floor(np.log2(s))
    above = np.exp2(e - 7)  # spacing of bf16's 8-bit significand in [2^e, 2^(e+1))
    below = np.where(s == np.exp2(e), above / 2, above)  # the binade below is twice as fine
    return s - below / 2, s + above / 2


def scaled_match(
    shipped: tuple[np.ndarray, np.ndarray],
    written: tuple[np.ndarray, np.ndarray],
    expected: float,
) -> float | None:
    """Whether a shipped weight is a GPTQ weight multiplied by the `expected` constant.

    Both are given as `readback` reads them: (integers, stored scales). A converter that folds a
    constant into a weight hands the readback rules `c * q * s`, which they read back as GPTQ's
    integers `q` at scales `stored_scale(c * s)` (measured: Granite 4.1, its o_proj and
    down_proj at 0.22 times GPTQ's). So: the integers equal, value for value, and `expected`
    is among the constants that take every block's GPTQ scale, times the constant and rounded
    to bf16 as a stored scale is, to the shipped scale -- of the blocks whose integers are not
    all zero, which say nothing of their scale. Returns the middle of those constants, the one
    measured; None where `expected` is not among them, where the integers differ, or where the
    constant is within `SCALE_FACTOR_TOLERANCE` of 1.
    """
    q, s = shipped
    rq, rs = written
    if q.shape != rq.shape or s.shape != rs.shape or not np.array_equal(q, rq):
        return None
    rows, cols = q.shape
    live = np.any(q.reshape(rows, cols // GROUP, GROUP) != 0, axis=2)
    if not live.any():
        return None
    mine = s[live].astype(np.float64)
    theirs = rs[live].astype(np.float64)
    if np.any(mine <= 0) or np.any(theirs <= 0) or not np.all(np.isfinite(mine / theirs)):
        return None
    lo, hi = _bf16_interval(mine)
    low = float(np.max(lo * (1 - _SCALE_SLACK) / theirs))
    high = float(np.min(hi * (1 + _SCALE_SLACK) / theirs))
    if low > high or not low <= expected <= high:
        return None
    factor = (low + high) / 2
    if abs(factor - 1.0) <= SCALE_FACTOR_TOLERANCE:
        return None
    return factor


def _fused_parts(
    arr: np.ndarray, checkpoint: Mapping[str, np.ndarray], used: set[str]
) -> list[str] | None:
    """The checkpoint weights `arr` holds row after row, each whole and untaken; None if not."""
    if arr.ndim != 2:
        return None
    parts: list[str] = []
    offset = 0
    while offset < arr.shape[0]:
        hit = None
        for name, ref in checkpoint.items():
            if name in used or name in parts or ref.ndim != 2 or ref.shape[1] != arr.shape[1]:
                continue
            end = offset + ref.shape[0]
            if end <= arr.shape[0] and np.array_equal(arr[offset:end], ref):
                hit = name
                break
        if hit is None:
            return None
        parts.append(hit)
        offset += checkpoint[hit].shape[0]
    # One part alone is a weight equal to a checkpoint weight, which the pairing above takes.
    return parts or None


def tied_table_report(
    tied: list[tuple[str, np.ndarray]], table: np.ndarray | None, key: str
) -> dict:
    """Whether the output projection the exporter kept tied to the embedding table is that table
    rounded to nearest on the grid (min-max, the quantizer's own rounding): exactly one such
    weight, equal value for value."""
    if table is None:
        return {"key": key, "equal": False, "detail": f"{key} is not in the GPTQ checkpoint"}
    if len(tied) != 1:
        return {
            "key": key,
            "equal": False,
            "detail": f"{len(tied)} fully connected weights in the bundle read an embedding table, "
            "where the GPTQ step left exactly one output projection tied to it",
        }
    name, values = tied[0]
    q, s = rtn(table, clip=False)
    expected = dequantize(q, s)
    if expected.shape != values.shape:
        return {
            "key": key,
            "tensor": name,
            "equal": False,
            "detail": f"{name} has shape {list(values.shape)}, "
            f"the table {list(expected.shape)}",
        }
    diff = float(np.abs(expected - values).max())
    return {
        "key": key,
        "tensor": name,
        "equal": diff == 0.0,
        "max_abs_diff": diff,
        "detail": (
            f"{name} is {key} rounded to nearest on the grid"
            if diff == 0.0
            else f"{name} is not {key} rounded to nearest on the grid (max |diff| {diff})"
        ),
    }


def within(name: str, owner: str) -> bool:
    """Whether module `name` is `owner` or inside it; every module is inside the root ("")."""
    return not owner or name == owner or name.startswith(owner + ".")


def language_model_weights(
    names: Iterable[str], owner: str, head: str | None
) -> tuple[set[str], int]:
    """The fully connected weights GPTQ takes, and how many it leaves out.

    `names` are every fully connected module's; `owner` the module holding the decoder stack;
    `head` the output projection's name, kept wherever it sits (`lm_head` is beside the decoder,
    not inside it, on most families).
    """
    every = list(names)
    kept = {n for n in every if within(n, owner) or n == head}
    return kept, len(every) - len(kept)


def in_groups(order: list[str], inputs: Mapping[str, object]) -> list[list[str]]:
    """Weights in the order the forward reached them, consecutive ones that read the same
    input tensor (q, k and v; gate and up) in one group."""
    groups: list[list[str]] = []
    for name in order:
        if groups and inputs[groups[-1][0]] == inputs[name]:
            groups[-1].append(name)
        else:
            groups.append([name])
    return groups


def sequential(groups: list[list[str]], measure, quantise) -> None:
    """GPTQ within a layer, in order: each group's input is measured only after every group
    before it is quantised, so o_proj sees the quantised q, k and v, and down_proj the
    quantised gate and up. `measure(names)` returns the group's Hessian; `quantise(names, h)`
    puts the group on the grid."""
    for names in groups:
        quantise(names, measure(names))


def shared_end(name: str, key: str) -> int:
    """How many dotted parts module `name` and saved `key` share from the end, the key's own
    last part (`weight`, `bias`) left off: `model.layers.1.input_layernorm` and
    `model.language_model.layers.1.input_layernorm.weight` share 3."""
    a, b = name.split("."), key.split(".")[:-1]
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def key_of_each(
    wanted: Mapping[str, str], saved: Iterable[tuple[str, str]]
) -> tuple[dict[str, str], list[str]]:
    """The key each module's tensor was saved under, found by its values.

    `wanted` maps each module to the digest of its tensor's values; `saved` is (key, digest) of
    each tensor on file. Returns ({module: key}, modules not placed). A module whose values are
    on one key takes it. Where several keys hold the same values (two norms still at their
    initial ones, two zero biases), the one whose name ends as the module's does is taken, and
    where that does not single one out, or two modules come to one key, those modules are not
    placed: which tensor is whose is then not known, and a guess would write one module's
    values over another's.
    """
    keys_of: dict[str, list[str]] = {}
    for key, value in saved:
        keys_of.setdefault(value, []).append(key)
    found: dict[str, str] = {}
    unplaced: list[str] = []
    for name, value in wanted.items():
        candidates = keys_of.get(value, [])
        if len(candidates) == 1:
            found[name] = candidates[0]
            continue
        scored = sorted(((shared_end(name, k), k) for k in candidates), reverse=True)
        if not scored or (len(scored) > 1 and scored[0][0] == scored[1][0]):
            unplaced.append(name)
        else:
            found[name] = scored[0][1]
    users: dict[str, list[str]] = {}
    for name, key in found.items():
        users.setdefault(key, []).append(name)
    for names in users.values():
        if len(names) > 1:
            for name in names:
                del found[name]
                unplaced.append(name)
    return found, sorted(unplaced)


def keys_by_value(grid: Mapping[str, str], saved: Iterable[tuple[str, str]]) -> tuple[list, list]:
    """The keys the on-grid weights were saved under, found by digest.

    `grid` maps each weight GPTQ wrote to the digest of its values; `saved` is (key, digest)
    of each tensor on file. Returns (keys found, weights not found). transformers saves some
    weights under other names than the modules hold them (Qwen3.5's under
    `model.language_model`), so a name says nothing and the values say which is which.
    """
    wanted: dict[str, list[str]] = {}
    for name, value in grid.items():
        wanted.setdefault(value, []).append(name)
    keys = []
    for key, value in saved:
        names = wanted.get(value)
        if names:
            names.pop()
            keys.append(key)
    missing = sorted(n for names in wanted.values() for n in names)
    return keys, missing
