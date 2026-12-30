"""`gptq_core`'s per-channel int4 grid: GPTQ and the exhaustive search the audio encoder's
subsampling convolutions are rounded with, and that the quantizer reads their integers back."""

from __future__ import annotations

from typing import Any

import pytest

np = pytest.importorskip("numpy")

from litetune import gptq_core as core  # noqa: E402


def _quantizer_reads(values: Any) -> tuple[Any, Any]:
    """What litert-quantizer 0.12.0's symmetric int4 CHANNELWISE min_max writes for `values`:
    a row's scale max |v| / 7 (`uniform_quantize_tensor.py:577-588`), the integers rounded and
    clipped to [-8, 7]."""
    scale = np.maximum(np.abs(values).max(axis=1), 1e-9) / 7
    return np.clip(np.rint(values / scale[:, None]), -8, 7), scale


def _problem(rows: int, cols: int, seed: int) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(cols, cols))
    x = rng.normal(size=(4000, cols)) @ mix  # inputs that are correlated, as a conv's patches
    return rng.normal(size=(rows, cols)).astype(np.float32), x.T @ x


def _nearest(w: Any) -> Any:
    s = np.abs(w).max(axis=1) / 7
    return np.clip(np.rint(w / s[:, None]), -7, 7) * s[:, None]


@pytest.mark.parametrize(
    ("method", "cols"), [(core.channel_search, 9), (core.channel_gptq, 9), (core.channel_gptq, 64)]
)
def test_the_quantizer_reads_back_the_integers_each_method_writes(method, cols):
    w, h = _problem(16, cols, 0)
    q, scales = method(w, h)
    assert q.dtype == np.int8 and scales.shape == (16,)
    assert int(np.abs(q).max()) <= 7
    # Every row holds a +-7, so the quantizer derives the same scale and the same integers.
    assert (np.abs(q).max(axis=1) == 7).all()
    read, read_scale = _quantizer_reads(core.channel_values(q, scales))
    assert np.array_equal(read, q)
    np.testing.assert_allclose(read_scale, scales, rtol=1e-6)


@pytest.mark.parametrize(
    ("method", "cols"), [(core.channel_search, 9), (core.channel_gptq, 9), (core.channel_gptq, 64)]
)
def test_each_method_errs_less_on_the_output_than_rounding_to_nearest(method, cols):
    w, h = _problem(16, cols, 1)
    q, scales = method(w, h)
    mine = core.weighted_error(w, core.channel_values(q, scales), h)
    assert mine < core.weighted_error(w, _nearest(w), h)


def test_the_search_finds_no_worse_a_row_than_gptq():
    w, h = _problem(16, 9, 2)
    searched = core.weighted_error(w, core.channel_values(*core.channel_search(w, h)), h)
    assert searched <= core.weighted_error(w, core.channel_values(*core.channel_gptq(w, h)), h)


def test_the_search_tries_each_scale_factor_and_each_rounding():
    # One row whose best integers are not the nearest ones under this Hessian: the search finds
    # the exact least among every rounding down or up at every factor.
    w, h = _problem(1, 4, 3)
    q, scales = core.channel_search(w, h)
    best = np.inf
    for factor in core.SEARCH_FACTORS:
        s = np.float32(np.abs(w[0]).max() / 7 * factor)
        for bits in range(16):
            ups = np.array([(bits >> i) & 1 for i in range(4)])
            codes = np.clip(np.floor(w[0] / s) + ups, -7, 7)
            if np.abs(codes).max() == 7:
                d = w[0] - codes * s
                best = min(best, float(d @ h @ d))
    got = w[0] - q[0] * scales[0]
    assert float(got @ h @ got) == pytest.approx(best, rel=1e-5)


def test_a_row_of_zeros_stays_zero():
    w, h = _problem(3, 9, 4)
    w[1] = 0
    for method in (core.channel_search, core.channel_gptq):
        q, scales = method(w, h)
        assert not q[1].any()
        assert not core.channel_values(q, scales)[1].any()


def test_the_search_refuses_a_row_too_wide_to_try_every_rounding():
    w, h = _problem(2, core.SEARCH_COLUMNS + 1, 5)
    with pytest.raises(ValueError, match="wider than"):
        core.channel_search(w, h)


@pytest.mark.parametrize("method", [core.channel_search, core.channel_gptq])
def test_a_hessian_of_another_size_is_refused(method):
    w, h = _problem(2, 9, 6)
    with pytest.raises(ValueError, match="a Hessian of shape"):
        method(w, h[:8, :8])


def test_gptq_keeps_every_code_within_seven_where_its_updates_push_one_past():
    # A -8 would make the quantizer's max |v| / 7 another scale than the row's, and every
    # integer of the row another one; the updates do push some weights that far.
    for seed in range(20):
        w, h = _problem(16, 9, seed)
        q, scales = core.channel_gptq(w, h)
        assert int(q.min()) >= -7, seed
        assert np.array_equal(_quantizer_reads(core.channel_values(q, scales))[0], q), seed
