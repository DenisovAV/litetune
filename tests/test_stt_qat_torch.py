"""Whisper's int4 QAT (`stt_litert.TUNE_SOURCE`'s `qat_int4`) on a small random Whisper, with torch
on the CPU.

`test_stt_litert` fakes the export script's answer and runs its torch-free parts. Here the parts
that compute run: the grid QAT trains through against the converter's own rounding
(`gptq_core.rtn`), the int8 inputs against XNNPACK's dynamic int8 written out apart from them, the
step QAT keeps, its stop, and the weights it leaves behind. They skip without torch and
transformers; the CI job `int4-tuning-on-small-models` runs them, and a skip there fails it.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import importlib.util
import json
import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from litetune import int4_gptq, stt_litert

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")


@pytest.fixture
def script(tmp_path, monkeypatch):
    folder = tmp_path / "script"
    folder.mkdir()
    path = folder / stt_litert.SCRIPT_NAME
    path.write_text(stt_litert._EXPORT_SCRIPT.split("\nmain()\n")[0], encoding="utf-8")
    (folder / int4_gptq.CORE_FILE.name).write_bytes(int4_gptq.CORE_FILE.read_bytes())
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    namespace: dict[str, Any] = {"__name__": "stt_export_script", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.fixture
def core(script):
    # The gptq_core the script imports, from the script's own folder.
    path = Path(script["__file__"]).with_name(int4_gptq.CORE_FILE.name)
    spec = importlib.util.spec_from_file_location("gptq_core", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the grid and the inputs ----------------------------------------------------------------------


def test_fake_int8_head_is_the_files_output_projection_grid_and_passes_the_gradient(script, core):
    torch.manual_seed(0)
    w = torch.randn(6, 64) * 0.05
    w[2] = 0.0  # a row of zeros
    w[3, :5] = torch.tensor([1.27, -1.27, 0.005, -0.005, 0.015])  # codes 127, -127 and ties
    w.requires_grad_(True)
    got = script["fake_int8_head"](torch, w)
    q, s = script["head_grid"](w.detach().numpy())
    want = script["grid_values"](core, "proj_out", q, s)
    np.testing.assert_allclose(got.detach().numpy(), want, rtol=0, atol=1e-7)
    assert int(np.abs(q).max()) == 127
    upstream = torch.randn(6, 64)
    (got * upstream).sum().backward()
    torch.testing.assert_close(w.grad, upstream, rtol=0, atol=0)


def test_fake_int4_is_the_converters_grid_and_passes_the_gradient(script, core):
    torch.manual_seed(0)
    w = torch.randn(6, 96)
    w[0, :32] = 0.0  # a block of zeros
    w[1, 32:64] *= 1e-12  # a block whose scale is under float16's least value
    w[2, 64:96] = torch.linspace(-7, 7, 32)  # integers on the grid, ties included
    w.requires_grad_(True)
    got = script["fake_int4"](torch, core, w)
    q, s = core.rtn(w.detach().numpy(), clip=False)
    np.testing.assert_array_equal(got.detach().numpy(), core.dequantize(q, s))
    upstream = torch.randn(6, 96)
    (got * upstream).sum().backward()
    torch.testing.assert_close(w.grad, upstream, rtol=0, atol=0)


def _xnnpack_int8(x: Any, axis: Any) -> Any:
    """XNNPACK's dynamic int8 (`xnn_qd8_asymmetric_quantization_params`): the range with 0 in it
    over 255 levels, the zero point rounded and clamped."""
    lo = np.minimum(x.min(axis, keepdims=True), 0)
    hi = np.maximum(x.max(axis, keepdims=True), 0)
    scale = (hi - lo) / 255
    zero = np.clip(np.rint(-128 - lo / scale), -128, 127)
    return (np.clip(np.rint(x / scale) + zero, -128, 127) - zero) * scale


def test_an_input_goes_through_int8_as_xnnpack_computes_it(script):
    torch.manual_seed(1)
    x = torch.randn(2, 5, 64) * 3
    x[0, 0] = torch.rand(64) + 0.5  # a row of positive values only: the range is widened to 0
    x.requires_grad_(True)
    got = script["int8_input"](torch, x)
    expected = _xnnpack_int8(x.detach().double().numpy(), -1)
    np.testing.assert_allclose(got.detach().numpy(), expected, rtol=0, atol=1e-5)
    upstream = torch.randn(2, 5, 64)
    (got * upstream).sum().backward()
    torch.testing.assert_close(x.grad, upstream, rtol=0, atol=0)


# -- QAT on a small random Whisper ----------------------------------------------------------------


class _Tokenizer:
    """The two calls the script makes: a special token's id and a transcript's ids."""

    def convert_tokens_to_ids(self, token: str) -> int:
        return 1 if token == "<|endoftext|>" else 2 + sum(map(ord, token)) % 10

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [12 + ord(c) % 80 for c in text][:12]


def _clips(tmp_path: Path, count: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(0)
    clips = []
    for i in range(count):
        path = tmp_path / "audio" / f"{i}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(16000)
            clip.writeframes((rng.normal(0, 3000, 8000)).astype("<i2").tobytes())
        clips.append(
            {
                "audio": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "completion": f"habari ya {i} asubuhi",
                "language": "sw",
            }
        )
    return clips


def _whisper(script):
    torch.manual_seed(0)
    config = transformers.WhisperConfig(
        vocab_size=96,
        d_model=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        num_mel_bins=80,
        max_source_positions=1500,
        max_target_positions=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        decoder_start_token_id=1,
    )
    model = transformers.WhisperForConditionalGeneration(config).eval()
    enc, dec = script["wrappers"](model)
    script["fold_norms"](torch, enc, dec)
    int4 = script["int4_modules"](torch, enc, dec)
    return enc, dec, copy.deepcopy(dec).eval(), copy.deepcopy(enc).eval(), int4


FC1 = "decoder.layers.0.fc1"

QAT = {
    "lr": 1e-3,
    "batch": 4,
    "ce": 0.2,
    "check_every": 1,
    "patience": 100,
    "epochs": 2,
    "min_train_rows": 4,
    "seed": 3,
}


def _qat(script, core, tmp_path, train: int, choose: int, model: Any = None, **settings: Any):
    enc, dec, teacher, teacher_enc, int4 = model or _whisper(script)
    floats = {n: m.weight.detach().clone() for n, m in int4.items()}
    clips = _clips(tmp_path, train + choose)
    tuning = {"min_choose_rows": 2, "train": clips[:train], "choose": clips[train:]}
    processor = SimpleProcessor()
    grids, report = script["qat_int4"](
        torch, core, enc, dec, teacher_enc, teacher, processor, _Tokenizer(), int4, tuning,
        {**QAT, **settings}, "sw", lambda r: None,
    )  # fmt: skip
    return grids, report, dec, int4, floats


class SimpleProcessor:
    feature_extractor = transformers.WhisperFeatureExtractor()


def _grids_of(script, core, int4) -> dict[str, Any]:
    out = {}
    for n, m in int4.items():
        w = m.weight.detach().float().numpy()
        if n == "proj_out":
            out[n] = script["head_grid"](w)
            continue
        q, s = core.rtn(w, clip=False)
        out[n] = (core.make_recoverable(q, s, w)[0], s)
    return out


def test_qat_keeps_the_step_of_the_lowest_held_back_kl_and_its_grid(script, core, tmp_path):
    model = _whisper(script)
    grids, report, dec, int4, floats = _qat(script, core, tmp_path, 8, 2, model, lr=1e-4, ce=0.0)
    steps, kls = zip(*report["history"], strict=True)
    assert steps == tuple(range(len(steps)))  # a check after every step, step 0 included
    assert report["kl_kept"] == min(kls) < report["kl_before"] == kls[0]
    # The lowest is not the last check: the weights kept are that step's, not the last ones.
    assert 0 < report["step_kept"] == steps[kls.index(min(kls))] < steps[-1]
    again = _qat(script, core, tmp_path, 8, 2, model, lr=0.0, patience=1)[1]
    assert again["kl_before"] == pytest.approx(report["kl_kept"], rel=1e-5)
    assert report["trained"] is True and report["stopped"] == "epochs"
    assert report["steps"] == 2 * (8 // QAT["batch"])  # two epochs of two batches
    # The grids are the converter's rounding of the weights left in the modules, which moved.
    for n, (q, s) in _grids_of(script, core, int4).items():
        np.testing.assert_array_equal(grids[n][0], q)
        np.testing.assert_array_equal(grids[n][1], s)
    assert any(not torch.equal(int4[n].weight, floats[n]) for n in int4)
    # The table and the projection are one tensor again, a parameter that trains no more.
    assert dec.d.embed_tokens.weight is dec.proj.weight
    assert not dec.proj.weight.requires_grad
    assert all(not m.bias.requires_grad for m in int4.values() if m.bias is not None)


def test_qat_stops_after_patience_checks_without_a_lower_kl(script, core, tmp_path):
    grids, report, dec, int4, floats = _qat(
        script, core, tmp_path, 8, 2, lr=0.0, patience=2, epochs=5
    )
    # The learning rate is 0: no check is lower than step 0, and the third check is not reached.
    assert report["stopped"] == "patience" and report["steps"] == 2
    assert report["step_kept"] == 0 and report["trained"] is False
    assert report["kl_kept"] == report["kl_before"]
    assert report["reason"] == "no check brought the held-back KL below the untrained grid's"
    for n in int4:
        torch.testing.assert_close(int4[n].weight, floats[n], rtol=0, atol=0)


def test_qat_stops_at_max_steps_and_says_so(script, core, tmp_path):
    report = _qat(script, core, tmp_path, 8, 2, lr=1e-4, ce=0.0, epochs=5, max_steps=3)[1]
    # Five epochs of two batches would be ten steps; the cap ends the training at the third.
    assert report["stopped"] == "max_steps" and report["max_steps"] == 3
    assert report["steps"] == 3 and [s for s, _ in report["history"]] == [0, 1, 2, 3]
    # A check every second step: the last step is still checked after the loop.
    late = _qat(
        script, core, tmp_path, 8, 2, lr=1e-4, ce=0.0, epochs=5, max_steps=3, check_every=2
    )[1]
    assert late["stopped"] == "max_steps" and late["steps"] == 3
    assert [s for s, _ in late["history"]] == [0, 2, 3]
    # Without a cap the epochs end it, and the report names no cap.
    free = _qat(script, core, tmp_path, 8, 2, lr=1e-4, ce=0.0, epochs=2)[1]
    assert free["stopped"] == "epochs" and free["steps"] == 4 and "max_steps" not in free


class _RecordingTorch:
    """`torch` whose Adam records every trainable tensor's gradient at each step."""

    def __init__(self, grads: list[list[Any]]):
        adam: Any = torch.optim.Adam

        class Adam(adam):
            def step(self, *args: Any, **kwargs: Any) -> Any:
                grads.append(
                    [
                        None if p.grad is None else p.grad.detach().clone()
                        for g in self.param_groups
                        for p in g["params"]
                    ]
                )
                return super().step(*args, **kwargs)

        self.optim = type("optim", (), {"Adam": Adam})

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)


def _recorded_qat(
    script,
    core,
    tmp_path,
    monkeypatch,
    model,
    grid,
    tokenizer=None,
    processor=None,
    **settings: Any,
):
    """`qat_int4` with `grid` as its `Int4Grid`, recording every step's gradients and every loss
    it calls `backward` on."""
    enc, dec, teacher, teacher_enc, int4 = model
    clips = _clips(tmp_path, 10)
    tuning = {"min_choose_rows": 2, "train": clips[:8], "choose": clips[8:]}
    grads: list[list[Any]] = []
    losses: list[Any] = []
    backward = torch.Tensor.backward

    def recorded(self: Any, *args: Any, **kwargs: Any) -> Any:
        losses.append(self.detach().clone())
        return backward(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(script, "Int4Grid", grid)
        patch.setattr(torch.Tensor, "backward", recorded)
        grids, report = script["qat_int4"](
            _RecordingTorch(grads), core, enc, dec, teacher_enc, teacher,
            processor or SimpleProcessor(), tokenizer or _Tokenizer(), int4, tuning,
            {**QAT, **settings}, "sw", lambda r: None,
        )  # fmt: skip
    return grids, report, grads, losses, int4


def _no_cache(script):
    class NoCache(script["Int4Grid"]):
        # The grid as QAT built it before the cache: computed again for every clip.
        def of(self, name, w):
            return script["int4_values"](self.torch, self.core, w)

    return NoCache


def _checking(script, log: dict[str, Any]):
    grid: Any = script["Int4Grid"]

    class Checking(grid):
        # Every value handed out is the one the weights have now; counts the computations and
        # the states whose values differ from the previous ones.
        def of(self, name, w):
            fresh = name not in self.values
            got = super().of(name, w)
            assert torch.equal(got, script["int4_values"](self.torch, self.core, w)), name
            if fresh:
                log["computed"][name] = log["computed"].get(name, 0) + 1
                if name in log["last"] and not torch.equal(log["last"][name], got):
                    log["moved"] += 1
                log["last"][name] = got
            return got

    return Checking


def assert_qat_grid_cache_changes_nothing(script, core, tmp_path, monkeypatch, build, **kw: Any):
    model = build()
    twin = copy.deepcopy(model)
    settings = {"lr": 1e-3, "epochs": 2, "check_every": 1, **kw.pop("settings", {})}
    cached = _recorded_qat(
        script, core, tmp_path, monkeypatch, model, script["Int4Grid"], **kw, **settings
    )
    plain = _recorded_qat(
        script, core, tmp_path / "plain", monkeypatch, twin, _no_cache(script), **kw, **settings
    )
    (g1, r1, d1, l1, m1), (g2, r2, d2, l2, m2) = cached, plain
    assert r1["steps"] == r2["steps"] >= 3 and len(d1) == len(d2) == r1["steps"]
    assert r1["history"] == r2["history"] and r1["kl_kept"] == r2["kl_kept"]
    assert len(l1) == len(l2) > 0
    for a, b in zip(l1, l2, strict=True):
        assert torch.equal(a, b)
    for step_a, step_b in zip(d1, d2, strict=True):
        assert any(a is not None for a in step_a)
        for a, b in zip(step_a, step_b, strict=True):
            assert (a is None and b is None) or torch.equal(a, b)
    for n in m1:
        assert torch.equal(m1[n].weight, m2[n].weight), n
        np.testing.assert_array_equal(g1[n][0], g2[n][0])
        np.testing.assert_array_equal(g1[n][1], g2[n][1])
    return r1


def test_qat_grid_cache_gives_bit_for_bit_the_training_without_it(
    script, core, tmp_path, monkeypatch
):
    # Same losses, gradients at every step, held-back checks, kept weights, codes and scales.
    assert_qat_grid_cache_changes_nothing(
        script, core, tmp_path, monkeypatch, lambda: _whisper(script)
    )
    assert_qat_grid_cache_changes_nothing(
        script, core, tmp_path / "two", monkeypatch, lambda: _whisper(script),
        settings={"check_every": 2},
    )  # fmt: skip


@pytest.mark.parametrize("check_every", [1, 2])
def test_qat_computes_the_grid_once_for_each_state_of_the_weights(
    script, core, tmp_path, monkeypatch, check_every
):
    log: dict[str, Any] = {"computed": {}, "last": {}, "moved": 0}
    report = _recorded_qat(
        script, core, tmp_path, monkeypatch, _whisper(script), _checking(script, log),
        lr=1e-3, epochs=2, check_every=check_every,
    )[1]  # fmt: skip
    steps = report["steps"]
    # Once before the first step (the step-0 check and the first step's clips share it), then once
    # after every optimizer step, whether a held-back check or the next step's clips ask first.
    int4_names = [n for n in log["computed"]]
    assert int4_names and all(log["computed"][n] == 1 + steps for n in int4_names)
    assert log["moved"] > 0  # the steps change codes, so a stale grid would show


@pytest.mark.parametrize(("train", "choose"), [(3, 2), (8, 1)])
def test_qat_declines_too_few_clips_and_rounds_the_float_weights(
    script, core, tmp_path, train, choose
):
    grids, report, dec, int4, floats = _qat(script, core, tmp_path, train, choose)
    assert report["trained"] is False
    assert report["reason"] == (
        f"{train} clips to train on and {choose} to choose the step by; QAT takes at least "
        f"{QAT['min_train_rows']} and 2"
    )
    for n, (q, s) in _grids_of(script, core, int4).items():
        torch.testing.assert_close(int4[n].weight, floats[n], rtol=0, atol=0)
        np.testing.assert_array_equal(grids[n][0], q)
        np.testing.assert_array_equal(grids[n][1], s)


def test_tuned_grids_runs_qat_then_the_tuning_and_leaves_the_model_on_the_cpu(
    script, core, tmp_path, monkeypatch
):
    # On the CPU, as `_qat` below runs: its first KL is compared to this one's, and the same
    # sums on another device differ in the last digits.
    monkeypatch.setitem(script, "training_device", lambda torch: "cpu")
    torch.manual_seed(0)
    enc, dec, _, _, _ = _whisper(script)
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[2, 1e-3]],
        "check_every": 1,
        "min_gain": 0.0,
        "fit": clips[:8],
        "choose": clips[8:],
        "qat": QAT,
    }
    seen: list[str] = []
    # tuned_grids folds the norms again: folded already, they are left as they are.
    linears, int4, grids, found = script["tuned_grids"](
        torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
        lambda key, report: seen.append(key),
    )  # fmt: skip
    assert found["device"] == script["training_device"](torch)
    assert found["clips"] == 8 and found["weights"] == len(grids) == len(int4)
    assert found["qat"]["train_rows"] == 8 and found["tuning"]["fit_rows"] == 8
    # QAT's teacher is the float model: its first KL is the one QAT alone measures.
    alone = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]
    assert found["qat"]["kl_before"] == pytest.approx(alone["kl_before"], rel=1e-5)
    assert seen[0] == "qat" and seen[-1] == "tuning"
    assert dec.proj.weight.device.type == "cpu"
    assert dec.d.embed_tokens.weight is dec.proj.weight


def test_the_tuning_moves_the_output_projections_row_scales_to_ones_the_file_reads_back(
    script, core, tmp_path
):
    enc, dec, teacher, teacher_enc, int4 = _whisper(script)
    grids = {}
    for n, m in int4.items():
        q, s, _ = script["grid_of"](core, n, m.weight.detach().float().numpy())
        grids[n] = (q, s)
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[3, 1e-3]],
        "check_every": 1,
        "min_gain": -1e9,
        "fit": clips[:8],
        "choose": clips[8:],
    }
    settled: list[Any] = []
    head_scale = script["head_scale"]
    script["head_scale"] = lambda s: settled.append(head_scale(s)) or settled[-1]
    tuned, report = script["tune_int4"](
        torch, core, enc, dec, teacher_enc, teacher, SimpleProcessor(), _Tokenizer(), int4, grids,
        tuning, "sw", lambda r: None,
    )  # fmt: skip
    script["head_scale"] = head_scale
    assert report["tuned"] is True and report["step_kept"] > 0
    q, s = tuned["proj_out"]
    # The moved scales are the ones `head_scale` settles them on at the step kept.
    assert any(x is s for x in settled)
    # The integers kept, every row's scale moved by its gain, and settled where the quantizer's
    # min-max of the values on it gives the same integers and scales back.
    np.testing.assert_array_equal(q, grids["proj_out"][0])
    assert s.dtype == np.float32 and s.shape == grids["proj_out"][1].shape
    assert not np.array_equal(s, grids["proj_out"][1])
    values = script["grid_values"](core, "proj_out", q, s)
    back_q, back_s = script["head_grid"](values)
    np.testing.assert_array_equal(back_q, q)
    np.testing.assert_array_equal(back_s, s)


def test_the_tuning_chooses_its_step_on_the_grids_the_file_stores(
    script, core, tmp_path, monkeypatch
):
    enc, dec, teacher, teacher_enc, int4 = _whisper(script)
    grids = {}
    for n, m in int4.items():
        q, s, _ = script["grid_of"](core, n, m.weight.detach().float().numpy())
        grids[n] = (q, s)
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[3, 1e-3]],
        "check_every": 1,
        "min_gain": 1e-9,
        "fit": clips[:8],
        "choose": clips[8:],
    }
    # A storage that flips every block's codes: the steps train through the float products and
    # bring their KL down, while the weights the file would hold are far from the model.
    monkeypatch.setattr(core, "make_recoverable", lambda q, s, w=None: (-q.astype(np.int8), 0))
    tuned, report = script["tune_int4"](
        torch, core, enc, dec, teacher_enc, teacher, SimpleProcessor(), _Tokenizer(), int4, grids,
        tuning, "sw", lambda r: None,
    )  # fmt: skip
    assert all(k > report["kl_before"] for _, k in report["history"][1:])
    assert report["tuned"] is False and report["kl_kept"] == report["kl_before"]
    assert tuned is grids


def test_a_second_convert_reads_the_first_ones_int4_weights_and_trains_nothing(
    script, core, tmp_path
):
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[2, 1e-3]],
        "check_every": 1,
        "min_gain": 0.0,
        "fit": clips[:8],
        "choose": clips[8:],
        "qat": QAT,
    }
    cache = str(tmp_path / "cache" / "key")

    def run(seen):
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        return script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: seen.append(key), cache,
        )  # fmt: skip

    _, int4, grids, found = run([])
    assert found["cache"] == {"written": cache}
    biases = {n: m.bias.detach().clone() for n, m in int4.items() if m.bias is not None}

    def untrained(*args, **kwargs):
        raise AssertionError("the second convert trained")

    script["qat_int4"] = script["tune_int4"] = untrained
    seen: list[str] = []
    _, int4_again, grids_again, found_again = run(seen)
    assert found_again["cache"] == {"read": cache}
    assert found_again["qat"] == found["qat"] and found_again["tuning"] == found["tuning"]
    assert seen == ["qat", "tuning"]
    assert sorted(grids_again) == sorted(grids)
    for n, (q, s) in grids.items():
        np.testing.assert_array_equal(grids_again[n][0], q)
        np.testing.assert_array_equal(grids_again[n][1], s)
    # The output projection's grid is kept as the int8 one it is, one scale per row.
    q, s = grids_again["proj_out"]
    assert q.dtype == np.int8 and s.shape == (q.shape[0],)
    # The trained biases are the model's again; the fresh model's own were others.
    assert biases
    for n, b in biases.items():
        torch.testing.assert_close(int4_again[n].bias, b, rtol=0, atol=0)


def _layer(rows: int = 2, cols: int = 32, bias: bool = False) -> Any:
    return SimpleNamespace(
        weight=np.zeros((rows, cols), np.float32), bias=np.zeros(rows, np.float32) if bias else None
    )


def _entry(codes: int) -> dict[str, Any]:
    return {"w": (np.full((2, 32), codes, np.int8), np.ones((2, 1), np.float32))}


def test_a_cache_another_convert_wrote_first_is_kept_and_given_back(script, tmp_path):
    folder = str(tmp_path / "cache" / "key")
    int4, needs = {"w": _layer()}, script["QAT_REPORT"]
    write = script["write_int4_cache"]
    assert write(folder, _entry(0), {}, {"qat": {"first": True}}, int4, needs) is None
    grids, biases, found = write(folder, _entry(1), {}, {"qat": {"first": False}}, int4, needs)
    # The one written second is given the first one's entry, the one that stays.
    assert found == {"qat": {"first": True}} and biases == {}
    np.testing.assert_array_equal(grids["w"][0], _entry(0)["w"][0])
    hit, refused = script["read_int4_cache"](folder, int4, needs)
    assert refused is None and hit[2] == {"qat": {"first": True}}
    # Nothing half-written; the key's lock file stays.
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == ["key", "key.lock"]


def test_two_converts_that_found_a_damaged_entry_end_with_one_entry_both_use(script, tmp_path):
    # A damaged entry, and two converts that both find it so. The second runs its whole write
    # between the first one's check and its setting the entry aside: under the key's lock it
    # waits, and then finds the first one's entry and takes it.
    import threading

    folder, int4, report = str(tmp_path / "cache" / "key"), {"w": _layer()}, _report()
    os.makedirs(folder)
    Path(folder, "int4.json").write_text("{")
    read, write = script["read_int4_cache"], script["write_int4_cache"]
    results: dict[str, Any] = {}
    second = threading.Thread(
        target=lambda: results.update(second=write(folder, _entry(1), {}, report, int4))
    )

    def racing(*args: Any) -> Any:
        verdict = read(*args)
        if not second.is_alive() and "second" not in results:
            second.start()
            second.join(timeout=0.5)  # held off by the lock where there is one
        return verdict

    script["read_int4_cache"] = racing
    try:
        results["first"] = write(folder, _entry(0), {}, report, int4)
    finally:
        script["read_int4_cache"] = read
    second.join(timeout=10)
    hit, refused = read(folder, int4)
    assert refused is None
    kept = hit[0]["w"][0]
    for name in ("first", "second"):
        given = results[name]
        # Each convert exports the entry that stays: its own, or the one it was given.
        codes = (
            (_entry(0) if name == "first" else _entry(1))["w"][0]
            if given is None
            else (given[0]["w"][0])
        )
        np.testing.assert_array_equal(codes, kept)


def _report() -> dict[str, Any]:
    return {"qat": {"steps": 1}, "tuning": {"steps": 1}}


def _written(script: Any, folder: str, report: Any = None) -> Path:
    assert (
        script["write_int4_cache"](
            folder, _entry(0), {}, _report() if report is None else report, {"w": _layer()}
        )
        is None
    )
    return Path(folder)


@pytest.mark.parametrize(
    ("spoil", "needs", "said"),
    [
        (lambda f: (f / "int4.json").write_text("[]"), "FINAL_REPORT", "not an object"),
        (lambda f: _edit_json(f / "int4.json", report=[]), "FINAL_REPORT", "does not hold"),
        (
            lambda f: _edit_json(f / "int4.json", report={"qat": {}}),
            "FINAL_REPORT",
            "does not hold qat and tuning",
        ),
        (
            lambda f: _edit_json(f / "int4.json", report={"tuning": {}}),
            "QAT_REPORT",
            "does not hold qat",
        ),
        (
            lambda f: _edit_json(f / "int4.json", report={"qat": 1, "tuning": {}}),
            "FINAL_REPORT",
            "does not hold",
        ),
        (lambda f: _edit_json(f / "int4.json", names=5), "FINAL_REPORT", "TypeError"),
        (lambda f: _edit_json(f / "int4.json", names=[["w"]]), "FINAL_REPORT", "TypeError"),
    ],
)
def test_a_malformed_cache_entry_is_a_miss_not_an_error(script, tmp_path, spoil, needs, said):
    folder = _written(script, str(tmp_path / "key"))
    spoil(folder)
    hit, refused = script["read_int4_cache"](str(folder), {"w": _layer()}, script[needs])
    assert hit is None and said in refused


@pytest.mark.parametrize(
    ("arrays", "said"),
    [
        ({"q:w": np.array(["a"] * 2), "s:w": np.ones((2, 1))}, "w's integers are <U1"),
        # Scales of the right shape that are text: the check itself cannot compare them.
        ({"q:w": np.zeros((2, 32), np.int8), "s:w": np.array([["a"], ["b"]])}, "TypeError"),
    ],
)
def test_cache_arrays_of_another_type_are_a_miss_not_an_error(script, tmp_path, arrays, said):
    import hashlib

    folder = _written(script, str(tmp_path / "key"))
    np.savez(folder / "int4.npz", **arrays)
    digest = hashlib.sha256((folder / "int4.npz").read_bytes()).hexdigest()
    _edit_json(folder / "int4.json", npz_sha256=digest)
    hit, refused = script["read_int4_cache"](str(folder), {"w": _layer()})
    assert hit is None and said in refused


def test_a_cache_write_that_fails_for_another_reason_says_so(script, tmp_path, monkeypatch):
    def denied(src: Any, dst: Any) -> None:
        raise PermissionError(errno.EACCES, "denied", dst)

    monkeypatch.setattr(os, "rename", denied)
    with pytest.raises(PermissionError):
        script["write_int4_cache"](
            str(tmp_path / "cache" / "key"), _entry(0), {}, {}, {"w": _layer()}
        )


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda grids, biases: grids.pop("w"), "its weights are not this model's"),
        (lambda grids, biases: biases.clear(), "its biases are not this model's"),
        (
            lambda grids, biases: grids.update(w=(np.zeros((2, 64), np.int8), grids["w"][1])),
            "w's integers are int8 (2, 64), not int8 (2, 32)",
        ),
        (
            lambda grids, biases: grids.update(w=(grids["w"][0], np.ones((2, 2), np.float32))),
            "w's scales are (2, 2), not (2, 1)",
        ),
        (
            lambda grids, biases: grids.update(w=(np.full((2, 32), 8, np.int8), grids["w"][1])),
            "w's integers leave -8..7",
        ),
        (
            lambda grids, biases: grids.update(
                w=(grids["w"][0], np.full((2, 1), np.nan, np.float32))
            ),
            "w has a scale that is negative or not finite",
        ),
        (lambda grids, biases: biases.update(w=np.full(2, np.inf, np.float32)), "w's bias is not"),
        (lambda grids, biases: biases.update(w=np.zeros(3, np.float32)), "w's bias is not"),
    ],
)
def test_a_cache_entry_that_is_not_this_models_weights_is_not_used(script, tmp_path, change, said):
    grids, biases = _entry(0), {"w": np.zeros(2, np.float32)}
    meta = {"schema": script["INT4_CACHE_SCHEMA"], "key": "key"}
    folder, int4 = str(tmp_path / "key"), {"w": _layer(bias=True)}
    assert script["check_int4_entry"](folder, int4, grids, biases, meta) is None
    change(grids, biases)
    assert said in script["check_int4_entry"](folder, int4, grids, biases, meta)


def test_a_zero_scale_on_a_block_of_zeros_is_a_cache_hit(script, tmp_path):
    # GPTQ stores a block whose every weight is 0 with a scale of 0: its integers are all 0,
    # and any scale gives it back exactly. Refusing it would refuse the trained weights.
    grids = {"w": (np.zeros((2, 64), np.int8), np.array([[0.0, 0.5], [0.25, 0.0]], np.float32))}
    grids["w"][0][0, 32:] = 3
    grids["w"][0][1, :32] = -2
    meta = {"schema": script["INT4_CACHE_SCHEMA"], "key": "key"}
    check = script["check_int4_entry"]
    assert check(str(tmp_path / "key"), {"w": _layer(cols=64)}, grids, {}, meta) is None


@pytest.mark.parametrize(
    ("scales", "codes", "said"),
    [
        # A zero scale on a block with a code that is not 0 gives that code back as 0.
        ([[0.0, 0.5], [0.5, 0.5]], 1, "w has a scale of 0 on a block whose integers are not 0"),
        ([[-0.5, 0.5], [0.5, 0.5]], 0, "w has a scale that is negative or not finite"),
        ([[np.nan, 0.5], [0.5, 0.5]], 0, "w has a scale that is negative or not finite"),
        ([[np.inf, 0.5], [0.5, 0.5]], 0, "w has a scale that is negative or not finite"),
    ],
)
def test_a_scale_that_cannot_give_the_block_back_is_a_miss(script, tmp_path, scales, codes, said):
    grids = {"w": (np.full((2, 64), codes, np.int8), np.array(scales, np.float32))}
    meta = {"schema": script["INT4_CACHE_SCHEMA"], "key": "key"}
    found = script["check_int4_entry"](
        str(tmp_path / "key"), {"w": _layer(cols=64)}, grids, {}, meta
    )
    assert found is not None and said in found, found


def test_a_zero_scale_on_a_head_row_of_zeros_is_a_cache_hit(script, tmp_path):
    name = "proj_out"
    assert script["is_head"](name)
    grids = {name: (np.zeros((2, 32), np.int8), np.array([0.0, 0.5], np.float32))}
    grids[name][0][1] = 5
    meta = {"schema": script["INT4_CACHE_SCHEMA"], "key": "key"}
    check = script["check_int4_entry"]
    assert check(str(tmp_path / "key"), {name: _layer()}, grids, {}, meta) is None


def _edit_json(path: Path, **kw: Any) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **kw}))


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (lambda f: _edit_json(f / "int4.json", key="other"), "written under the key 'other'"),
        (lambda f: _edit_json(f / "int4.json", schema=None), "its layout is None"),
        (
            lambda f: (f / "int4.npz").write_bytes((f / "int4.npz").read_bytes()[:100]),
            "its arrays are not the ones it recorded",
        ),
        (lambda f: (f / "int4.json").write_text("{"), "JSONDecodeError"),
        (lambda f: (f / "int4.npz").unlink(), "FileNotFoundError"),
    ],
)
def test_a_cache_entry_that_cannot_be_read_is_trained_again_and_replaced(
    script, core, tmp_path, spoil, said
):
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[2, 1e-3]],
        "check_every": 1,
        "min_gain": 0.0,
        "fit": clips[:8],
        "choose": clips[8:],
        "qat": QAT,
    }
    cache = tmp_path / "cache" / "key"

    def run():
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        return script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, str(cache),
        )  # fmt: skip

    _, int4, grids, _ = run()
    spoil(cache)
    _, int4, again, found = run()
    assert found["cache"]["written"] == str(cache) and said in found["cache"]["refused"]
    hit, refused = script["read_int4_cache"](str(cache), int4)
    assert refused is None and sorted(hit[0]) == sorted(grids)
    assert sorted(p.name for p in cache.parent.iterdir()) == [
        "key",
        "key-qat",
        "key-qat.lock",
        "key.lock",
    ]


def _small_tuning(tmp_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    clips = _clips(tmp_path, 10)
    return clips, {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[2, 1e-3]],
        "check_every": 1,
        "min_gain": 0.0,
        "fit": clips[:8],
        "choose": clips[8:],
        "qat": QAT,
    }


def test_a_convert_stopped_in_the_tuning_starts_again_from_qats_weights(script, core, tmp_path):
    clips, tuning = _small_tuning(tmp_path)
    cache = str(tmp_path / "cache" / "key")

    def run():
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        return script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, cache,
        )  # fmt: skip

    tune, qat = script["tune_int4"], script["qat_int4"]

    def stopped(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("the timeout")

    script["tune_int4"] = stopped
    with pytest.raises(KeyboardInterrupt):
        run()
    script["tune_int4"] = tune
    assert not (tmp_path / "cache" / "key").exists()
    kept, _ = script["read_int4_cache"](cache + "-qat", _layers_of(script), script["QAT_REPORT"])

    def untrained(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("QAT trained again")

    script["qat_int4"] = untrained
    try:
        _, _, grids, found = run()
    finally:
        script["qat_int4"] = qat
    assert found["cache"] == {"written": cache, "qat_read": cache + "-qat"}
    assert found["qat"] == kept[2]["qat"] and found["tuning"]["fit_rows"] == 8


def _layers_of(script: Any) -> dict[str, Any]:
    torch.manual_seed(0)
    enc, dec, _, _, _ = _whisper(script)
    script["fold_norms"](torch, enc, dec)
    return script["int4_modules"](torch, enc, dec)


def test_a_cache_that_cannot_be_written_keeps_the_training_and_says_so(script, core, tmp_path):
    clips, tuning = _small_tuning(tmp_path)
    write = script["write_int4_cache"]

    def full(*args: Any) -> Any:
        raise OSError(errno.ENOSPC, "No space left on device")

    script["write_int4_cache"] = full
    try:
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        _, _, grids, found = script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, str(tmp_path / "cache" / "key"),
        )  # fmt: skip
    finally:
        script["write_int4_cache"] = write
    assert grids and found["tuning"]["fit_rows"] == 8
    assert "No space left on device" in found["cache"]["not_written"]
    assert "written" not in found["cache"]


def test_an_entry_kept_after_qat_that_fails_is_not_the_final_entry_failing(script, core, tmp_path):
    clips, tuning = _small_tuning(tmp_path)
    cache = str(tmp_path / "cache" / "key")
    write = script["write_int4_cache"]

    def qat_full(folder: str, *args: Any) -> Any:
        if folder.endswith("-qat"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(folder, *args)

    script["write_int4_cache"] = qat_full
    try:
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        _, _, _, found = script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, cache,
        )  # fmt: skip
    finally:
        script["write_int4_cache"] = write
    assert found["cache"]["written"] == cache and "not_written" not in found["cache"]
    assert "No space left on device" in found["cache"]["qat_not_written"]
    hit, _ = script["read_int4_cache"](cache, _layers_of(script))
    assert hit is not None


def test_a_training_refused_is_refused_only_where_nothing_cached_spares_it(script, core, tmp_path):
    clips, tuning = _small_tuning(tmp_path)
    cache = str(tmp_path / "cache" / "key")

    def run(refusal: str | None) -> Any:
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        return script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, cache, None, refusal,
        )  # fmt: skip

    qat = script["qat_int4"]

    def untrained(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("trained")

    script["qat_int4"] = untrained
    try:
        with pytest.raises(script["TrainingRefused"], match="no room"):
            run("int4 training was not attempted on mps: no room")
    finally:
        script["qat_int4"] = qat
    _, _, grids, _ = run(None)
    script["qat_int4"] = untrained
    try:
        _, _, again, found = run("int4 training was not attempted on mps: no room")
    finally:
        script["qat_int4"] = qat
    assert found["cache"] == {"read": cache} and sorted(again) == sorted(grids)


def test_the_training_runs_on_the_device_the_convert_gives(script, core, tmp_path):
    clips, tuning = _small_tuning(tmp_path)
    chooser = script["training_device"]

    def unasked(torch: Any) -> str:
        raise AssertionError("the script chose a device itself")

    script["training_device"] = unasked
    try:
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        _, _, _, found = script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, None, "cpu",
        )  # fmt: skip
    finally:
        script["training_device"] = chooser
    assert found["device"] == "cpu"


def test_a_convert_that_lost_the_race_exports_the_entry_that_won(script, core, tmp_path):
    clips = _clips(tmp_path, 10)
    tuning = {
        **stt_litert.TUNING,
        "min_fit_rows": 4,
        "min_choose_rows": 2,
        "batch": 4,
        "phases": [[2, 1e-3]],
        "check_every": 1,
        "min_gain": 0.0,
        "fit": clips[:8],
        "choose": clips[8:],
        "qat": QAT,
    }
    cache = str(tmp_path / "cache" / "key")

    def run():
        torch.manual_seed(0)
        enc, dec, _, _, _ = _whisper(script)
        return script["tuned_grids"](
            torch, core, enc, dec, SimpleProcessor(), _Tokenizer(), clips[:8], tuning, "sw",
            lambda key, report: None, cache,
        )  # fmt: skip

    _, first_int4, first, _ = run()
    biases = {n: m.bias.detach().clone() for n, m in first_int4.items() if m.bias is not None}
    # The second convert looked before the first one wrote, its entry and the one kept after QAT
    # (`<cache>-qat`) both, and trains other weights.
    read, tune = script["read_int4_cache"], script["tune_int4"]
    calls: list[int] = []

    def first_misses(*args: Any) -> Any:
        calls.append(1)
        return (None, None) if len(calls) <= 2 else read(*args)

    script["read_int4_cache"] = first_misses

    def other(*args: Any, **kwargs: Any) -> Any:
        grids, report = tune(*args, **kwargs)
        return {n: (-q, s) for n, (q, s) in grids.items()}, report

    script["tune_int4"] = other
    try:
        _, int4, grids, found = run()
    finally:
        script["read_int4_cache"], script["tune_int4"] = read, tune
    assert found["cache"] == {"read": cache}
    for n, (q, s) in first.items():
        np.testing.assert_array_equal(grids[n][0], q)
        np.testing.assert_array_equal(grids[n][1], s)
    for n, b in biases.items():
        torch.testing.assert_close(int4[n].bias, b, rtol=0, atol=0)


def _no_int4(torch, core, w):
    # The int4 grid taken away: the values QAT trains through (`int4_values`) are the weights.
    return w.detach().reshape(w.shape[0], -1, core.GROUP)


@pytest.mark.parametrize("identity", ["int4_values", "int8_input", "fake_int8_head"])
def test_the_held_back_kl_sees_every_rounding_the_file_makes(script, core, tmp_path, identity):
    # QAT's KL is measured through the fully connected weights' int4 grid, the int8 inputs and the
    # output projection's int8 grid: each taken away gives another KL.
    real = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    keep = {
        "int4_values": _no_int4,
        "int8_input": lambda torch, x: x,
        "fake_int8_head": lambda torch, w: w,
    }[identity]
    script[identity] = keep
    other = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    assert other != pytest.approx(real, rel=1e-5)


def test_the_teacher_hears_the_float_encoder_and_the_student_its_own(script, core, tmp_path):
    # Every rounding taken away, the decoders are one model: what is left of the KL is the
    # teacher's states held at float16, near 0. The student's encoder alone moved, a weight
    # QAT does not train (a convolution's), the KL is that encoder's, which the teacher does not
    # hear.
    script["int4_values"] = _no_int4
    script["int8_input"] = lambda torch, x: x
    script["fake_int8_head"] = lambda torch, w: w
    none = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    model = _whisper(script)
    conv = dict(model[0].named_modules())
    conv1 = next(m for n, m in conv.items() if n.endswith("conv1"))
    with torch.no_grad():
        conv1.weight.mul_(1.5)
    left = _qat(script, core, tmp_path, 8, 2, model, lr=0.0, patience=1)[1]["kl_before"]
    assert none == pytest.approx(0.0, abs=1e-6) and left > 10 * none


def test_qat_checks_once_more_after_a_last_step_that_was_not_a_check(script, core, tmp_path):
    # Two epochs of two batches, a check every third step: checks at 0 and 3, then after step 4.
    report = _qat(script, core, tmp_path, 8, 2, lr=1e-4, ce=0.0, check_every=3)[1]
    assert [s for s, _ in report["history"]] == [0, 3, 4]
    assert report["kl_kept"] == min(k for _, k in report["history"])


def test_qat_trains_the_biases_and_its_loss_takes_the_cross_entropy(script, core, tmp_path):
    model = _whisper(script)
    biases = {n: m.bias.detach().clone() for n, m in model[4].items() if m.bias is not None}
    without = _qat(script, core, tmp_path, 8, 2, model, lr=1e-4, ce=0.0)[1]
    assert without["trained"] is True
    assert any(not torch.equal(model[4][n].bias, b) for n, b in biases.items())
    with_ce = _qat(script, core, tmp_path, 8, 2, None, lr=1e-4, ce=0.2)[1]
    assert with_ce["history"][1][1] != pytest.approx(without["history"][1][1], rel=1e-4)


def test_qat_takes_exactly_its_least_counts_of_clips(script, core, tmp_path):
    report = _qat(script, core, tmp_path, QAT["min_train_rows"], 2, lr=1e-4, epochs=1)[1]
    assert "reason" not in report or report["trained"] is False
    assert report["steps"] == 1 and len(report["history"]) == 2


def test_the_grids_give_back_a_block_the_readback_would_lose(script, core, tmp_path):
    model = _whisper(script)
    with torch.no_grad():
        # Codes 7, 5, 2 and 0: no gap of one step, so the readback would take a scale of two.
        model[4][FC1].weight[0, :32] = 0.0
        model[4][FC1].weight[0, :3] = torch.tensor([0.7, 0.5, 0.2])
    grids, report = _qat(script, core, tmp_path, 3, 2, model)[:2]
    assert report["blocks_made_recoverable"] >= 1
    assert core.readable(*grids[FC1]).all()


def test_a_lower_kl_starts_the_patience_again(script, core, tmp_path):
    # At this rate the KL goes up at the first check and the fourth, each time followed by a
    # lower one: two checks without a lower one never come in a row, so all 8 steps run.
    report = _qat(script, core, tmp_path, 8, 2, lr=1.2e-4, ce=0.0, epochs=4, patience=2)[1]
    kls = [k for _, k in report["history"]]
    assert kls[1] > kls[0] and kls[4] > min(kls[:4])
    assert report["stopped"] == "epochs" and report["steps"] == 8
    assert report["step_kept"] == kls.index(min(kls))


def test_every_weight_with_a_grid_takes_its_input_through_int8(script, core, tmp_path):
    # The encoder's fully connected weights, which read its 1500 frames, the decoder's and the
    # output projection's, which read the tokens; the convolutions, which read the mel, not.
    rows = script["int8_input"]
    widths: list[tuple[int, int]] = []

    def seen(torch, x):
        widths.append((x.shape[-2], x.shape[-1]))
        return rows(torch, x)

    script["int8_input"] = seen
    _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)
    assert {w for w in widths if w[0] == 1500} == {(1500, 64), (1500, 128)}
    assert any(w[0] < 1500 and w[1] == 64 for w in widths)
    assert all(w[1] in (64, 128) for w in widths)


# -- the GPTQ start of the encoder ---------------------------------------------------------------


def test_gptq_start_puts_only_the_encoders_weights_on_their_grids(script, core):
    enc, dec, _, _, int4 = _whisper(script)
    before = {n: m.weight.detach().clone() for n, m in int4.items()}
    convs = {n: m.weight.detach().clone() for n, m in enc.named_modules() if n.endswith("conv1")
             or n.endswith("conv2")}  # fmt: skip
    assert len(convs) == 2
    torch.manual_seed(1)
    mels = [torch.randn(1, 80, 3000) for _ in range(2)]
    count = script["gptq_start"](torch, core, enc, int4, mels)
    encoder = [n for n in int4 if n.startswith("encoder.")]
    # The encoder's fully connected weights: six in its one layer, no convolution among them.
    assert count == len(encoder) == 6
    assert not any("conv" in n for n in int4)
    for n, m in enc.named_modules():
        if n in convs:
            assert torch.equal(m.weight, convs[n]), n
    for n, m in int4.items():
        w = m.weight.detach().float().numpy()
        if not n.startswith("encoder."):
            assert torch.equal(m.weight, before[n]), n
            continue
        assert not torch.equal(m.weight, before[n]), n
        # Every block's values a multiple of one scale: GPTQ's values are on a block-32 grid.
        blocks = w.reshape(w.shape[0], -1, 32)
        scale = np.abs(blocks).max(axis=2, keepdims=True) / 7
        ratio = np.divide(blocks, np.where(scale == 0, 1, scale))
        assert np.abs(ratio).max() <= 8 + 1e-4, n


def test_qat_reports_its_start_and_trains_the_encoder_at_its_own_rate(script, core, tmp_path):
    grids, report, _, _, _ = _qat(
        script, core, tmp_path, 8, 2, init="gptq", gptq_rows=2, encoder_lr=3.0
    )
    assert report["init"] == {"method": "gptq", "rows": 2, "weights": 6}
    _, nearest, _, _, _ = _qat(script, core, tmp_path, 8, 2)
    assert nearest["init"] == {"method": "nearest"}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_grid_qat_trains_through_is_the_files_grid_code_for_code(script, core, seed):
    """`fake_int4` gives exactly the values the file holds (`grid_of`, `core.make_recoverable`
    included): no block changes between the last QAT step and the file."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((48, 256)).astype(np.float32) * 0.05
    # Blocks the readback would not give back: levels with no one-step gap, a lone value.
    w[0, :32] = 0.0
    w[0, 3] = 0.05
    w[1, :32] = np.where(np.arange(32) % 2, 0.05, -0.02)
    w[2, :32] = rng.choice([0.0, 0.02, 0.05], 32)
    w[3:12] *= rng.random((9, 256)) < 0.1  # sparse rows: mostly zeros, few levels
    got = script["fake_int4"](torch, core, torch.from_numpy(w)).numpy()
    q, s, changed = script["grid_of"](core, "decoder.layers.0.fc1", w)
    assert changed > 0  # the weights do need the repair, so the test is not vacuous
    want = script["grid_values"](core, "decoder.layers.0.fc1", q, s)
    np.testing.assert_array_equal(got, want)
    assert core.readable(*core.readback(got)).all()


def test_recoverable_codes_leaves_a_readable_block_alone(script, core):
    # The last block has no zero and one magnitude: its gap to the 0 the readback adds is the scale.
    q = torch.tensor(
        [[[0.0, 1.0, 2.0, -7.0] + [3.0] * 28], [[7.0] + [0.0] * 31], [[3.0, -3.0] * 16]]
    )
    s = torch.tensor(core.stored_scale(np.array([0.0123, 0.0371, 0.25], np.float32))).reshape(
        3, 1, 1
    )
    assert core.readable(q.reshape(3, 32).numpy().astype(np.int8), s.reshape(3, 1).numpy()).all()
    assert script["readable_blocks"](torch, core, q, s).all()
    assert torch.equal(script["recoverable_codes"](torch, core, q + 0.1, q, s), q)
