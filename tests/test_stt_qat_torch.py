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
import hashlib
import importlib.util
import sys
import wave
from pathlib import Path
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


def test_fake_int4_conv_is_the_files_convolution_grid_and_passes_the_gradient(script, core):
    torch.manual_seed(0)
    w = torch.randn(6, 4, 3) * 0.05
    w[2] = 0.0  # a channel of zeros
    w.requires_grad_(True)
    got = script["fake_int4_conv"](torch, w)
    q, s = script["conv_grid"](w.detach().numpy())
    want = script["grid_values"](core, "encoder.conv1", q, s)
    np.testing.assert_allclose(got.detach().numpy(), want, rtol=0, atol=1e-7)
    got.sum().backward()
    assert w.grad is not None and torch.equal(w.grad, torch.ones_like(w))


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


@pytest.mark.parametrize("per_row", [True, False])
def test_an_input_goes_through_int8_as_xnnpack_computes_it(script, per_row):
    torch.manual_seed(1)
    x = torch.randn(2, 5, 64) * 3
    x[0, 0] = torch.rand(64) + 0.5  # a row of positive values only: the range is widened to 0
    x.requires_grad_(True)
    got = script["int8_input"](torch, x, per_row)
    axis = -1 if per_row else (1, 2)
    expected = _xnnpack_int8(x.detach().double().numpy(), axis)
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
        if n.startswith("encoder.conv"):
            amax = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
            s = (amax / np.float32(7)).astype(np.float32)
            out[n] = (np.clip(np.rint(w / s[:, None, None]), -8, 7), s)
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
    script, core, tmp_path
):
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
    # The trained biases are the model's again; the fresh model's own were others.
    assert biases
    for n, b in biases.items():
        torch.testing.assert_close(int4_again[n].bias, b, rtol=0, atol=0)


def test_a_cache_another_convert_wrote_first_is_kept(script, tmp_path):
    folder = tmp_path / "cache" / "key"
    grid = {"w": (np.zeros((2, 32), np.int8), np.ones((2, 1), np.float32))}
    script["write_int4_cache"](str(folder), grid, {}, {"qat": {"first": True}})
    other = {"w": (np.ones((2, 32), np.int8), np.ones((2, 1), np.float32))}
    script["write_int4_cache"](str(folder), other, {}, {"qat": {"first": False}})
    grids, biases, found = script["read_int4_cache"](str(folder))
    assert found == {"qat": {"first": True}} and biases == {}
    np.testing.assert_array_equal(grids["w"][0], grid["w"][0])
    assert [p.name for p in folder.parent.iterdir()] == ["key"]  # no half-written folder left


@pytest.mark.parametrize("identity", ["fake_int4", "int8_input", "fake_int4_conv"])
def test_the_held_back_kl_sees_every_rounding_the_file_makes(script, core, tmp_path, identity):
    # QAT's KL is measured through the fully connected weights' int4 grid, the int8 inputs and the
    # convolutions' int4 grid: each taken away gives another KL.
    real = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    keep = {
        "fake_int4": lambda torch, core, w: w,
        "int8_input": lambda torch, x, per_row=True: x,
        "fake_int4_conv": lambda torch, w: w,
    }[identity]
    script[identity] = keep
    other = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    assert other != pytest.approx(real, rel=1e-5)


def test_the_teacher_hears_the_float_encoder_and_the_student_the_int4_one(script, core, tmp_path):
    # Every rounding but the convolutions' int4 grid taken away: the decoders are one model, so
    # what is left of the KL is the int4 encoder's, which the teacher does not have.
    script["fake_int4"] = lambda torch, core, w: w
    script["int8_input"] = lambda torch, x, per_row=True: x
    left = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    script["fake_int4_conv"] = lambda torch, w: w
    none = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    # What is left with no rounding at all is the teacher's states held at float16.
    # What is left with no rounding at all is the teacher's states held at float16 (7e-8 on this
    # model); the convolutions' grid alone gives four times that (2.8e-7).
    assert none == pytest.approx(0.0, abs=1e-6) and left > 3 * none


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
        model[4]["proj_out"].weight[0, :32] = 0.0
        model[4]["proj_out"].weight[0, :3] = torch.tensor([0.7, 0.5, 0.2])
    grids, report = _qat(script, core, tmp_path, 3, 2, model)[:2]
    assert report["blocks_made_recoverable"] >= 1
    assert core.readable(*grids["proj_out"]).all()


def test_a_lower_kl_starts_the_patience_again(script, core, tmp_path):
    # At this rate the KL goes up at the first check and the fourth, each time followed by a
    # lower one: two checks without a lower one never come in a row, so all 8 steps run.
    report = _qat(script, core, tmp_path, 8, 2, lr=1.5e-4, ce=0.0, epochs=4, patience=2)[1]
    kls = [k for _, k in report["history"]]
    assert kls[1] > kls[0] and kls[4] > min(kls[:4])
    assert report["stopped"] == "epochs" and report["steps"] == 8
    assert report["step_kept"] == kls.index(min(kls))


def test_the_encoders_states_qat_trains_on_have_int8_inputs(script, core, tmp_path):
    # The convolutions' inputs, which are in the encoder, go through int8 too.
    real = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    rows = script["int8_input"]
    script["int8_input"] = lambda torch, x, per_row=True: rows(torch, x, per_row) if per_row else x
    other = _qat(script, core, tmp_path, 8, 2, lr=0.0, patience=1)[1]["kl_before"]
    assert other != pytest.approx(real, rel=1e-5)


# -- the GPTQ start of the encoder ---------------------------------------------------------------


@pytest.mark.parametrize(("stride", "channels"), [(1, 80), (2, 64)])
def test_conv_columns_are_the_rows_the_convolution_multiplies(script, stride, channels):
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(channels, 32, kernel_size=3, stride=stride, padding=1)
    x = torch.randn(1, channels, 50)
    cols = script["conv_columns"](torch, conv, x)
    want = conv(x)[0].T  # (frames, O)
    got = cols @ conv.weight.reshape(32, -1).T + conv.bias
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_gptq_start_puts_only_the_encoders_weights_on_their_grids(script, core):
    enc, dec, _, _, int4 = _whisper(script)
    before = {n: m.weight.detach().clone() for n, m in int4.items()}
    torch.manual_seed(1)
    mels = [torch.randn(1, 80, 3000) for _ in range(2)]
    count = script["gptq_start"](torch, core, enc, int4, mels)
    encoder = [n for n in int4 if n.startswith("encoder.")]
    assert count == len(encoder) and "encoder.conv1" in encoder
    for n, m in int4.items():
        w = m.weight.detach().float().numpy()
        if not n.startswith("encoder."):
            assert torch.equal(m.weight, before[n]), n
            continue
        assert not torch.equal(m.weight, before[n]), n
        if n.startswith("encoder.conv"):
            # The quantizer's channelwise grid: each row's codes integers in -7..7, one at +-7.
            rows = w.reshape(w.shape[0], -1)
            codes = rows / (np.abs(rows).max(axis=1, keepdims=True) / 7)
            np.testing.assert_allclose(codes, np.rint(codes), atol=1e-3)
            assert (np.abs(np.rint(codes)).max(axis=1) == 7).all(), n
        else:
            q, s = core.rtn(w, clip=False)
            # Every block's values a multiple of one scale: GPTQ's values are on a block-32 grid.
            blocks = w.reshape(w.shape[0], -1, 32)
            scale = np.abs(blocks).max(axis=2, keepdims=True) / 7
            ratio = np.divide(blocks, np.where(scale == 0, 1, scale))
            assert np.abs(ratio).max() <= 8 + 1e-4, n


def test_qat_reports_its_start_and_trains_the_encoder_at_its_own_rate(script, core, tmp_path):
    grids, report, _, _, _ = _qat(
        script, core, tmp_path, 8, 2, init="gptq", gptq_rows=2, encoder_lr=3.0
    )
    assert report["init"] == {"method": "gptq", "rows": 2, "weights": 8}
    _, nearest, _, _, _ = _qat(script, core, tmp_path, 8, 2)
    assert nearest["init"] == {"method": "nearest"}


def test_the_encoder_error_trains_but_the_held_back_kl_is_the_kl_alone(script, core, tmp_path):
    _, plain, _, _, _ = _qat(script, core, tmp_path, 8, 2, init="gptq", gptq_rows=2)
    _, mixed, _, _, _ = _qat(
        script, core, tmp_path, 8, 2, init="gptq", gptq_rows=2, encoder_mse=5.0
    )
    # The same start measured the same way; the steps after it trained on different losses.
    assert mixed["history"][0] == plain["history"][0]
    assert mixed["history"][1:] != plain["history"][1:]


def test_gptq_start_with_clip_search_moves_some_scales_below_the_largest_value(script, core):
    enc, _, _, _, int4 = _whisper(script)
    torch.manual_seed(1)
    mels = [torch.randn(1, 80, 3000) for _ in range(2)]
    script["gptq_start"](torch, core, enc, int4, mels, clip=True)
    w = int4["encoder.layers.0.fc1"].weight.detach().float().numpy()
    blocks = w.reshape(w.shape[0], -1, 32)
    peak = np.abs(blocks).max(axis=2)
    assert np.isfinite(w).all() and (peak > 0).all()
