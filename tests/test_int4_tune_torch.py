"""`int4_tune`'s script on small random models, with torch on the CPU.

`test_int4_tune` fakes the script's answer and runs its torch-free parts. Here the parts that
compute run: the int4 student's arithmetic against a reference written out apart from it, the
gradient of its scales, how a norm is told apart and written back, and a whole tuning, whose
returned weights must give the KL it reports. They skip without torch and transformers; the CI
job `int4-tuning-on-small-models` runs them, and a skip there fails it.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from litetune import int4_gptq, int4_tune

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")


@pytest.fixture
def script(tmp_path, monkeypatch):
    folder = tmp_path / "script"
    folder.mkdir()
    path = folder / "litetune_int4_tune.py"
    path.write_text(int4_tune.tune_script(), encoding="utf-8")
    (folder / int4_gptq.CORE_FILE.name).write_bytes(int4_gptq.CORE_FILE.read_bytes())
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    namespace: dict[str, Any] = {"__name__": "litetune_int4_tune", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102
    yield namespace
    namespace["Mode"].student = False


# -- the student's arithmetic ---------------------------------------------------------------------


def _xnnpack_int8(x: Any) -> Any:
    """XNNPACK's dynamic int8 of a row (`xnn_qd8_asymmetric_quantization_params`): the range
    with 0 in it over 255 levels, the zero point rounded and clamped."""
    lo = np.minimum(x.min(-1, keepdims=True), 0)
    hi = np.maximum(x.max(-1, keepdims=True), 0)
    scale = (hi - lo) / 255
    zero = np.clip(np.rint(-128 - lo / scale), -128, 127)
    return (np.clip(np.rint(x / scale) + zero, -128, 127) - zero) * scale


def _ort_cpu_int8(x: Any, block: int) -> Any:
    """onnxruntime's CPU MatMulNBits input at accuracy_level 4: symmetric int8 per block."""
    b = x.reshape(x.shape[0], -1, block)
    scale = np.abs(b).max(-1, keepdims=True) / 127
    return (np.rint(b / scale) * scale).reshape(x.shape)


def _linear(rows: int = 8, cols: int = 64, bias: bool = True) -> Any:
    torch.manual_seed(0)
    layer = torch.nn.Linear(cols, rows, bias=bias)
    with torch.no_grad():
        layer.weight.add_(0.05)  # off centre, both signs: an ONNX zero point neither 0 nor 8
    return layer


def test_the_litert_student_computes_as_xnnpack_and_the_stored_scales(script):
    core = script["core"]
    layer = _linear()
    w = layer.weight.detach().numpy()
    q, s = core.rtn(w)
    s = core.stored_scale(s)
    dual = script["dual_linear"](
        torch, layer, q, s, "litert", "cpu", script["grid_function"](torch)
    )
    x = np.random.default_rng(1).standard_normal((5, 64)).astype(np.float32)
    script["Mode"].student = True
    got = dual(torch.from_numpy(x)).detach().numpy()
    want = _xnnpack_int8(x) @ core.dequantize(q, s).T + layer.bias.detach().numpy()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    script["Mode"].student = False
    np.testing.assert_allclose(
        dual(torch.from_numpy(x)).detach().numpy(),
        layer(torch.from_numpy(x)).detach().numpy(),
        rtol=1e-6,
    )


def test_the_onnx_student_computes_as_the_cpu_provider_with_its_zero_points(script):
    core = script["core"]
    layer = _linear(bias=False)
    w = layer.weight.detach().numpy()
    codes, s, z = core.rtn_affine(w, int4_gptq.ONNX_BLOCK)
    assert z.min() > 0 and (z != 8).any()
    dual = script["dual_linear"](
        torch, layer, codes, s, "onnx", "cpu", script["grid_function"](torch), z
    )
    x = np.random.default_rng(2).standard_normal((5, 64)).astype(np.float32)
    script["Mode"].student = True
    got = dual(torch.from_numpy(x)).detach().numpy()
    want = _ort_cpu_int8(x, int4_gptq.ONNX_BLOCK) @ core.dequantize_affine(codes, s, z).T
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_the_gradient_reaches_each_blocks_scale_and_the_input(script):
    grid = script["grid_function"](torch)
    rng = np.random.default_rng(3)
    q = torch.from_numpy(rng.integers(-8, 8, (6, 64)).astype(np.int8))
    s = torch.from_numpy(rng.random((6, 2)) + 0.1).requires_grad_()
    x = torch.from_numpy(rng.standard_normal((4, 64))).requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: grid.apply(a, q, b), (x, s))


# -- norms ----------------------------------------------------------------------------------------


def _norms() -> dict[str, Any]:
    gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    qwen2 = pytest.importorskip("transformers.models.qwen2.modeling_qwen2")
    found = {"plain": qwen2.Qwen2RMSNorm(64), "offset": gemma3.Gemma3RMSNorm(64)}
    with torch.no_grad():
        for norm in found.values():
            norm.weight.copy_(torch.linspace(-0.5, 0.7, 64))
    return found


@pytest.mark.parametrize("form", ["plain", "offset"])
def test_a_norm_is_told_by_its_form_and_written_back_in_it(script, form):
    norm = _norms()[form]
    assert script["norm_form"](torch, norm, "cpu") == form
    x = torch.randn(3, 64)
    gain = torch.linspace(-0.2, 0.3, 64)
    with torch.no_grad():
        wanted = norm(x) * (1 + gain)
        norm.weight.copy_(script["written_norm"](norm.weight.detach().clone(), gain, form))
        torch.testing.assert_close(norm(x), wanted)


def test_a_norm_that_takes_more_than_its_input_is_left_as_it_is(script):
    qwen3_5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    norm = qwen3_5.Qwen3_5RMSNormGated(64)
    before = norm.weight.detach().clone()
    assert script["norm_form"](torch, norm, "cpu") is None
    torch.testing.assert_close(norm.weight.detach(), before)


def test_a_norm_with_a_bias_is_left_as_it_is(script):
    assert script["norm_form"](torch, torch.nn.LayerNorm(64), "cpu") is None


# -- a whole tuning -------------------------------------------------------------------------------


def _model(family: str, layers: int = 2) -> Any:
    torch.manual_seed(0)
    common = dict(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=64,
    )
    if family == "qwen2":  # biases on q, k and v; norms x * w
        config = transformers.Qwen2Config(**common, tie_word_embeddings=False)
        model = transformers.Qwen2ForCausalLM(config)
    else:  # norms x * (1 + w), q and k normed too
        config = transformers.Gemma3TextConfig(
            **common, tie_word_embeddings=False, sliding_window=16, query_pre_attn_scalar=32
        )
        model = transformers.Gemma3ForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.copy_(torch.randn_like(p) * 0.2)  # norms and biases away from their initial
        model.lm_head.weight.mul_(30)  # a peaked next-token distribution, as a trained model's
    return model.eval()


def _rows() -> Any:
    g = torch.Generator().manual_seed(4)

    def row() -> dict[str, Any]:
        t = torch.randint(0, 96, (1, 12), generator=g)
        positions = torch.ones_like(t, dtype=torch.bool)
        positions[0, -1] = False
        return {"input_ids": t, "attention_mask": torch.ones_like(t), "positions": positions}

    # The rows held back are the ones fitted: what is tested is that the weights returned are
    # those of the step whose KL is reported, and a step that gains nothing would write no
    # tuned value to tell apart from the float one.
    fitted = [row() for _ in range(3)]
    return lambda part: fitted


def _student_kl(script, family, scales, normed, biases, rows) -> float:
    """The held-back KL of a fresh model given the tuned values, as the file would hold them."""
    teacher, student = _model(family), _model(family)
    grid = script["grid_function"](torch)
    with torch.no_grad():
        for name, value in {**normed}.items():
            student.get_submodule(name).weight.copy_(torch.from_numpy(value))
        for name, value in biases.items():
            student.get_submodule(name).bias.copy_(torch.from_numpy(value))
    for name, (q, s) in scales.items():
        dual = script["dual_linear"](
            torch, student.get_submodule(name), q, s, "litert", "cpu", grid
        )
        student.set_submodule(name, dual)
    total = 0.0
    with torch.no_grad():
        for r in rows("choose"):
            inputs = {k: v for k, v in r.items() if k != "positions"}
            t = torch.log_softmax(
                teacher(**inputs, use_cache=False).logits[0][r["positions"][0]], -1
            )
            script["Mode"].student = True
            s_ = torch.log_softmax(
                student(**inputs, use_cache=False).logits[0][r["positions"][0]], -1
            )
            script["Mode"].student = False
            total += float((t.exp() * (t - s_)).sum(-1).mean())
    return total / len(rows("choose"))


@pytest.mark.parametrize("family", ["qwen2", "gemma3"])
def test_a_tuning_returns_the_weights_of_the_step_it_reports(script, family):
    core = script["core"]
    model = _model(family)
    weights = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith("model.layers."):
            q, s = core.rtn(m.weight.detach().numpy())
            weights[name] = (q, core.stored_scale(s))
    norms = script["norms_in"](torch, model, "model")
    settings = {
        **int4_tune.TUNING,
        "device_in_use": "cpu",
        # The second phase's rate is far too large: it starts from the best step and makes
        # every step after it worse, so the step kept is not the last.
        "phases": [[8, 0.02], [4, 3.0]],
        "check_every": 1,
        "batch": 3,
        "min_gain": 0.0,
    }
    rows = _rows()
    record: dict[str, Any] = {}
    scales, normed, biases, said = script["tune_int4"](
        torch, np, core, model, rows, weights, norms, settings, "litert", record
    )
    assert said is record and record["tuned"] is True
    assert record["kl_after"] < record["kl_before"]
    # The step kept is not the last one, so the weights returned must be the kept step's.
    assert record["best_step"] != record["steps"], record["checks"]
    assert set(normed) == set(norms) and len(norms) >= 5
    assert (family == "qwen2") == bool(biases)
    assert _student_kl(script, family, scales, normed, biases, rows) == pytest.approx(
        record["kl_after"], rel=1e-4, abs=1e-7
    )


class _Killed(BaseException):
    """The machine went away right after a check's state was saved."""


def _tuning(script, family, settings, resume=None):
    core = script["core"]
    model = _model(family)
    weights = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith("model.layers."):
            q, s = core.rtn(m.weight.detach().numpy())
            weights[name] = (q, core.stored_scale(s))
    norms = script["norms_in"](torch, model, "model")
    record: dict[str, Any] = {}
    out = script["tune_int4"](
        torch, np, core, model, _rows(), weights, norms, settings, "litert", record, resume
    )
    script["Mode"].student = False
    return out


@pytest.mark.parametrize(
    "killed_after", [2, 8, 10], ids=["mid-phase", "at-the-phase-end", "past-the-best-step"]
)
def test_a_tuning_resumed_from_its_last_check_ends_as_an_uninterrupted_one(
    script, tmp_path, monkeypatch, killed_after
):
    settings = {
        **int4_tune.TUNING,
        "device_in_use": "cpu",
        # Two phases, the second from the best step of the first: a resume at the first one's
        # end starts the second as an uninterrupted run does.
        "phases": [[8, 0.02], [4, 3.0]],
        "check_every": 1,
        # One row a step of three: what is left of a draw of the order is carried past a check.
        "batch": 1,
        "min_gain": 0.0,
    }
    want_scales, want_norms, want_biases, want = _tuning(script, "qwen2", settings)

    resume = {"path": str(tmp_path / "tune_state.pt"), "key": "k" * 64}
    save_state = script["save_state"]
    saves: list[int] = []

    def save_then_die(torch_, path, state):
        save_state(torch_, path, state)
        saves.append(state["done"] + state["i"])
        if len(saves) == killed_after:
            raise _Killed

    monkeypatch.setitem(script, "save_state", save_then_die)
    with pytest.raises(_Killed):
        _tuning(script, "qwen2", settings, resume)
    script["Mode"].student = False
    monkeypatch.setitem(script, "save_state", save_state)

    scales, norms, biases, got = _tuning(script, "qwen2", settings, resume)

    assert got["resumed_from_step"] == killed_after and "resumed_from_step" not in want
    assert got["best_step"] == want["best_step"] and got["steps"] == want["steps"]
    assert [c[:2] for c in got["checks"]] == [c[:2] for c in want["checks"]]
    assert got["kl_after"] == want["kl_after"]
    for name, (q, s) in want_scales.items():
        np.testing.assert_array_equal(scales[name][0], q)
        np.testing.assert_array_equal(scales[name][1], s)
    assert set(norms) == set(want_norms) and set(biases) == set(want_biases)
    for name, value in {**want_norms, **want_biases}.items():
        np.testing.assert_array_equal({**norms, **biases}[name], value)


def test_a_state_saved_for_another_tuning_is_refused(script, tmp_path):
    settings = {
        **int4_tune.TUNING,
        "device_in_use": "cpu",
        "phases": [[2, 0.02]],
        "check_every": 1,
        "batch": 2,
        "min_gain": 0.0,
    }
    path = str(tmp_path / "tune_state.pt")
    _tuning(script, "qwen2", settings, {"path": path, "key": "a" * 64})
    with pytest.raises(ValueError, match="saved for another tuning"):
        _tuning(script, "qwen2", settings, {"path": path, "key": "b" * 64})


def test_a_tuning_that_gains_nothing_keeps_its_record(script):
    core = script["core"]
    model = _model("qwen2")
    weights = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith("model.layers."):
            q, s = core.rtn(m.weight.detach().numpy())
            weights[name] = (q, core.stored_scale(s))
    settings = {
        **int4_tune.TUNING,
        "device_in_use": "cpu",
        "phases": [[2, 1e-9]],
        "check_every": 1,
        "batch": 2,
        "min_gain": 0.5,
    }
    record: dict[str, Any] = {"settings": {}}
    with pytest.raises(script["NotTuned"], match="less than 50% nearer"):
        script["tune_int4"](
            torch, np, core, model, _rows(), weights, [], settings, "litert", record
        )
    assert record["kl_before"] > 0 and len(record["checks"]) == 3 and "settings" in record


# -- GPTQ's script on the ONNX grid ----------------------------------------------------------------


def _gptq_on_a_small_qwen2(
    tmp_path, monkeypatch, grid, dense=(), model=None, head_int8=False, expect="gptq"
):
    """GPTQ's own script on `model` (`_model("qwen2")` when not given) and 32 rows: the model,
    the rows, GPTQ's report."""
    import importlib.util
    import json

    tokenizers = pytest.importorskip("tokenizers")
    Tokenizer, models, pre_tokenizers = (
        tokenizers.Tokenizer,
        tokenizers.models,
        tokenizers.pre_tokenizers,
    )

    model_dir = tmp_path / "model"
    (model if model is not None else _model("qwen2")).save_pretrained(model_dir)
    words = {f"w{i}": i for i in range(96)}
    raw = Tokenizer(models.WordLevel(words, unk_token="w0"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="w1", pad_token="w2"
    ).save_pretrained(model_dir)
    data = tmp_path / "rows.jsonl"
    data.write_text(
        "".join(
            json.dumps(
                {
                    "prompt": " ".join(f"w{(i * 7 + j) % 96}" for j in range(10)),
                    "completion": f"w{i % 96}",
                }
            )
            + "\n"
            for i in range(32)
        ),
        encoding="utf-8",
    )
    work = tmp_path / "gptq"
    work.mkdir()
    spec = work / "spec.json"
    source = int4_gptq.CalibrationSource(path=data, origin=int4_gptq.FROM_FLAG, detail="")
    int4_gptq._write_spec(
        spec,
        model=str(model_dir),
        source=source,
        work=work,
        checkpoint=work / "checkpoint",
        rendering=RENDERING,
        untie_head=False,
        keep_tied_head=False,
        progress_out=None,
        grid=grid,
        dense=dense,
        head_int8=head_int8,
    )
    (work / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    path = work / "litetune_gptq.py"
    path.write_text(int4_gptq.gptq_script(), encoding="utf-8")
    monkeypatch.syspath_prepend(str(work))
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    loaded = importlib.util.spec_from_file_location(f"_litetune_gptq_{grid}", path)
    assert loaded is not None and loaded.loader is not None
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    result = work / "gptq.json"
    with pytest.raises(SystemExit) as done:  # `finish` ends the step's process
        module.main(str(spec), str(result))
    assert done.value.code in (0, None)
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["method"] == expect, report
    return model_dir, data, work, result, report


RENDERING = {"runtime_rendered": False, "tools": None, "call_probe": None, "source": None}


@pytest.mark.parametrize("grid", [int4_gptq.LITERT_GRID, int4_gptq.ONNX_GRID])
def test_a_decoder_no_activation_reaches_is_refused_not_reported_as_gptq(
    tmp_path, monkeypatch, grid
):
    """With every norm and bias at zero, no decoder weight sees a nonzero input: each has a zero
    Hessian, and each would be rounded to nearest. Saved, that file would be reported as GPTQ
    with `layers_gptq` 0; the step ends as GPTQ not applying, so the recipe fails."""
    model = _model("qwen2")
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.zero_()
    _, _, _, _, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, grid, model=model, expect=int4_gptq.ROUND_TO_NEAREST
    )
    assert "no decoder weight" in report["reason"], report


def test_gptq_leaves_a_weight_the_builder_keeps_in_float_off_the_onnx_grid(tmp_path, monkeypatch):
    load_file = pytest.importorskip("safetensors.numpy").load_file
    _, _, work, _, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.ONNX_GRID, dense=("self_attn.k_proj",)
    )
    assert report["dense"] == ["model.layers.0.self_attn.k_proj", "model.layers.1.self_attn.k_proj"]
    # The endings themselves, for the tuning to leave a norm among them untuned.
    assert report["dense_endings"] == ["self_attn.k_proj"]
    codes = load_file(str(work / "checkpoint" / int4_gptq.CODES_NAME))
    on_grid = {k.rsplit(".", 1)[0] for k in codes}
    assert not any(n.endswith("k_proj") for n in on_grid)
    assert any(n.endswith("q_proj") for n in on_grid) and any(n.endswith("v_proj") for n in on_grid)
    assert set(report["grid_keys"]) == on_grid


def _gemma4_text() -> Any:
    """A small random Gemma 4 text model with per-layer inputs: its language model holds a
    fully connected weight outside every decoder layer, `per_layer_model_projection`."""
    torch.manual_seed(0)
    config = transformers.Gemma4TextConfig(
        vocab_size=96,
        vocab_size_per_layer_input=96,
        hidden_size=64,
        hidden_size_per_layer_input=32,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        global_head_dim=32,
        max_position_embeddings=64,
        sliding_window=16,
    )
    return transformers.Gemma4ForCausalLM(config).eval()


def test_gptq_on_the_onnx_grid_leaves_a_weight_outside_the_decoder_layers_to_the_exporter(
    tmp_path, monkeypatch
):
    """Gemma 4's `per_layer_model_projection` is the language model's and no decoder layer's:
    GPTQ leaves it to the exporter, and the report names it beside the count of the encoders'
    weights, which stays a count (extended as a list, it ended the step with a TypeError)."""
    load_file = pytest.importorskip("safetensors.numpy").load_file
    _, _, work, _, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.ONNX_GRID, model=_gemma4_text()
    )
    assert report["left_to_the_exporter"] == ["model.per_layer_model_projection"]
    assert report["linears_outside_it"] == 0
    codes = load_file(str(work / "checkpoint" / int4_gptq.CODES_NAME))
    assert not any(k.startswith("model.per_layer_model_projection.") for k in codes)
    assert any(".per_layer_projection." in k for k in codes)


# -- the whole tuning step, on GPTQ's checkpoint -----------------------------------------------


def _tune(
    script, tmp_path, monkeypatch, model_dir, data, gptq_work, gptq_result, extra=None, device="cpu"
):
    import json

    # A GPU is not needed to compute it; the step's device check is what refuses without one.
    monkeypatch.setitem(script, "tuning_device", lambda torch, setting, need: (device, None))
    settings = int4_tune.tuning_spec(None) | {
        "fit_rows": 24,
        "choose_rows": 8,
        "min_fit_rows": 16,
        "min_choose_rows": 2,
        "phases": [[8, 1e-3]],
        "check_every": 4,
        "min_gain": 0.0,
    }
    out = tmp_path / "tuned"
    spec = {
        "mode": "tune",
        "model": str(model_dir),
        "gptq_checkpoint": str(gptq_work / "checkpoint"),
        "gptq_report": str(gptq_result),
        "data": str(data),
        "rendering": RENDERING,
        "out": str(out),
        "settings": settings,
        "progress_out": None,
        "target": "litert",
        **(extra or {}),
    }
    result = tmp_path / "tune.json"
    with pytest.raises(SystemExit):
        script["tune_main"](spec, str(result))
    return json.loads(result.read_text(encoding="utf-8")), out


def test_the_tuning_writes_its_norms_and_biases_over_gptqs_keys(script, tmp_path, monkeypatch):
    load_file = pytest.importorskip("safetensors.numpy").load_file
    model_dir, data, work, result, _ = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.LITERT_GRID
    )
    told, out = _tune(script, tmp_path, monkeypatch, model_dir, data, work, result)
    assert told["method"] == "tuned", told
    before = {}
    for path in (work / "checkpoint").glob("*.safetensors"):
        before |= load_file(str(path))
    after = {}
    for path in out.glob("*.safetensors"):
        after |= load_file(str(path))
    assert after.keys() == before.keys()
    changed = {k for k in before if before[k].ndim == 1 and not np.array_equal(before[k], after[k])}
    assert any(k.endswith("layernorm.weight") for k in changed), sorted(changed)
    assert any(k.endswith("q_proj.bias") for k in changed), sorted(changed)


def test_a_norm_with_no_key_of_its_own_stops_the_step_before_the_tuning(
    script, tmp_path, monkeypatch
):
    load_file, save_file = (
        pytest.importorskip("safetensors.numpy").load_file,
        pytest.importorskip("safetensors.numpy").save_file,
    )
    model_dir, data, work, result, _ = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.LITERT_GRID
    )
    # The final norm saved with other values than the float model's: no key holds its values.
    for path in (work / "checkpoint").glob("*.safetensors"):
        tensors = load_file(str(path))
        if "model.norm.weight" in tensors:
            tensors["model.norm.weight"] = tensors["model.norm.weight"] + 1
            save_file(tensors, str(path), metadata={"format": "pt"})

    def no_rows(*_args):
        raise AssertionError("the tuning started")

    monkeypatch.setitem(script, "rows_for", no_rows)
    told, out = _tune(script, tmp_path, monkeypatch, model_dir, data, work, result)
    assert told["method"] == "unfinished", told
    assert "model.norm" in told["reason"] and "no key of their own" in told["reason"], told
    assert not out.exists()


class _Stop(Exception):
    pass


def test_the_teacher_computes_the_untouched_model_and_the_student_the_files_int8(
    script, tmp_path, monkeypatch
):
    """The student reads the token table and the output projection as the file stores them
    (int8 per channel); the teacher, the same shared modules, must still compute the checkpoint
    itself: its logits are the untouched model's, and the student's are not."""
    model_dir, data, work, result, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.LITERT_GRID, head_int8=True
    )
    assert report["head"]["method"] == int4_gptq.HEAD_INT8_METHOD
    untouched = transformers.AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.float32
    ).eval()
    seen = {}

    def tune_int4(torch_, np_, core, model, rows, *args, **kwargs):
        row = rows("fit")[0]
        inputs = {k: row[k] for k in ("input_ids", "attention_mask")}
        head = model.get_output_embeddings()
        heard, raw = [], []
        # The projection's input before any hook of the step's, and its output.
        head.register_forward_pre_hook(lambda m, a: raw.append(a[0]), prepend=True)
        head.register_forward_hook(lambda m, a, out: heard.append((raw[-1], out, m.weight)))
        with torch.no_grad():
            script["set_mode"](False)
            seen["teacher"] = model(**inputs, use_cache=False).logits
            script["set_mode"](True)
            seen["student"] = model(**inputs, use_cache=False).logits
            script["set_mode"](False)
            seen["untouched"] = untouched(**inputs, use_cache=False).logits
        seen["heard"] = heard
        raise _Stop

    monkeypatch.setitem(script, "tune_int4", tune_int4)
    with pytest.raises(_Stop):
        _tune(script, tmp_path, monkeypatch, model_dir, data, work, result)
    assert torch.equal(seen["teacher"], seen["untouched"])
    assert not torch.allclose(seen["student"], seen["untouched"])
    # The student's projection is the file's: its int8 rows, on an int8 input, as LiteRT-LM's
    # CPU computes a compute_precision INTEGER fully connected.
    float_w = untouched.get_output_embeddings().weight.detach()
    w8 = script["int8_rows"](torch, float_w)
    (t_in, t_out, t_w), (s_in, s_out, s_w) = seen["heard"]
    assert torch.equal(t_w, float_w) and torch.equal(s_w, w8)
    assert torch.equal(t_out, torch.nn.functional.linear(t_in, float_w))
    expected = torch.nn.functional.linear(script["int8_input"](torch, s_in.float()), w8)
    assert torch.allclose(s_out, expected, rtol=0, atol=1e-6)
    assert not torch.allclose(s_out, torch.nn.functional.linear(s_in, w8), rtol=0, atol=1e-6)


def test_int8_rows_are_the_quantizers_symmetric_per_channel_rounding(script):
    """`int8_rows` is litert-quantizer's int8 per channel read back: one scale a row of
    max(max|w|, 1e-9) / 127, integers rounded to nearest within -128..127."""
    w = torch.tensor([[0.5, -1.27, 0.01], [3e-12, -1e-12, 0.0], [0.0, 0.0, 0.0]])
    got = script["int8_rows"](torch, w)
    s0 = 1.27 / 127
    assert torch.allclose(got[0], torch.round(w[0] / s0) * s0, rtol=0, atol=1e-7)
    # Below the 1e-9 floor every value rounds to 0, as the quantizer stores it.
    assert torch.equal(got[1], torch.zeros(3)) and torch.equal(got[2], torch.zeros(3))


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            _accelerator() or "gpu",
            marks=pytest.mark.skipif(_accelerator() is None, reason="no CUDA or MPS device"),
        ),
    ],
)
def test_a_media_rows_text_is_read_by_the_files_table_for_the_student_and_the_float_for_the_teacher(
    script, tmp_path, monkeypatch, device
):
    """A row with a picture or a clip reaches the language model as `inputs_embeds`. Its text
    positions must be embedded by the table each side reads -- the float one for the teacher,
    the file's int8 one for the student -- and its media positions stay as the tower made them.
    On a GPU too, where the tables stay on the CPU and their output is moved to the GPU, while
    the row's embeddings were made on the CPU."""
    model_dir, data, work, result, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.LITERT_GRID, head_int8=True
    )
    real_tune = script["tune_int4"]
    media_id, seen = 95, {}

    def tune_int4(torch_, np_, core, model, rows, *args, **kwargs):
        script["set_mode"](False)
        text = rows("fit")[0]
        ids = text["input_ids"].clone()
        ids[0, 1:3] = media_id
        with torch.no_grad():
            embeds = model.get_input_embeddings()(ids).clone()
        seen["media"] = torch.randn(1, 2, embeds.shape[-1])
        embeds[0, 1:3] = seen["media"]
        row = {"ids": ids[0].tolist(), "embeds": embeds}
        media = script["media_row"](torch, model, row, media_id)
        calls = []

        def hook(module, args_, kwargs_):
            calls.append(kwargs_["inputs_embeds"].detach().cpu().clone())
            if len(calls) == 2:
                raise _Stop

        model.register_forward_pre_hook(hook, with_kwargs=True)
        seen["ids"], seen["calls"] = ids, calls
        script["set_mode"](False)
        seen["float"] = model.get_input_embeddings().weight.detach().cpu().clone()
        script["set_mode"](True)
        seen["file"] = model.get_input_embeddings().weight.detach().cpu().clone()
        script["set_mode"](False)
        return real_tune(torch_, np_, core, model, lambda part: [media], *args, **kwargs)

    monkeypatch.setitem(script, "tune_int4", tune_int4)
    with pytest.raises(_Stop):
        _tune(script, tmp_path, monkeypatch, model_dir, data, work, result, device=device)
    teacher, student = seen["calls"]
    ids = seen["ids"][0]
    text = ids != media_id
    assert not torch.equal(seen["float"], seen["file"])
    assert torch.equal(teacher[0][text], seen["float"][ids[text]])
    assert torch.equal(student[0][text], seen["file"][ids[text]])
    for side in (teacher, student):
        assert torch.equal(side[0, 1:3], seen["media"][0])


def test_a_media_row_whose_text_is_not_the_tables_own_is_refused(script):
    """`media_row` re-embeds the text by the table; a row whose text embeddings were made some
    other way (a scale, another table) would make the student's text another model's."""
    table = torch.nn.Embedding(8, 4)
    model = type("M", (), {"get_input_embeddings": lambda self: table})()
    ids = [1, 7, 2, 3]
    with torch.no_grad():
        embeds = table(torch.tensor([ids])).clone()
    embeds[0, 1] = 0.0
    assert set(script["media_row"](torch, model, {"ids": ids, "embeds": embeds}, 7)) >= {
        "text_ids",
        "text_mask",
    }
    embeds[0, 0] *= 2.0
    with pytest.raises(script["NotTuned"]):
        script["media_row"](torch, model, {"ids": ids, "embeds": embeds}, 7)


def _onnx_head8(tmp_path, model_dir, offset=0.01):
    """What `int4_onnx.head8` hands the tuning: the exporter's 8-bit projection read back (here
    the float one moved by `offset`, so that it differs) and its record."""
    import numpy

    w = transformers.AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    values = w.get_output_embeddings().weight.detach().numpy() + offset
    path = tmp_path / "head8.npy"
    numpy.save(path, values.astype(numpy.float32))
    head8 = {"digest": "d" * 64, "stored": "8-bit blocks of 32", "table_reads_head": False}
    return {"head8": head8, "head8_values": str(path)}, torch.from_numpy(values)


def test_an_onnx_student_reads_the_exporters_8_bit_head_and_the_teacher_the_float_one(
    script, tmp_path, monkeypatch
):
    model_dir, data, work, result, _ = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.ONNX_GRID
    )
    extra, values = _onnx_head8(tmp_path, model_dir)
    float_w = (
        transformers.AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
        .get_output_embeddings()
        .weight.detach()
    )
    seen = {}

    def tune_int4(torch_, np_, core, model, rows, *args, **kwargs):
        row = rows("fit")[0]
        inputs = {k: row[k] for k in ("input_ids", "attention_mask")}
        head, raw, heard = model.get_output_embeddings(), [], []
        head.register_forward_pre_hook(lambda m, a: raw.append(a[0]), prepend=True)
        head.register_forward_hook(lambda m, a, out: heard.append((raw[-1], out, m.weight)))
        with torch.no_grad():
            for student in (False, True):
                script["set_mode"](student)
                model(**inputs, use_cache=False)
        script["set_mode"](False)
        seen["heard"], seen["record"] = heard, args[-1]
        raise _Stop

    monkeypatch.setitem(script, "tune_int4", tune_int4)
    with pytest.raises(_Stop):
        _tune(
            script, tmp_path, monkeypatch, model_dir, data, work, result, extra | {"target": "onnx"}
        )
    (t_in, t_out, t_w), (s_in, s_out, s_w) = seen["heard"]
    assert torch.equal(t_w, float_w) and torch.equal(s_w, values)
    assert torch.equal(t_out, torch.nn.functional.linear(t_in, float_w))
    blocks = script["int8_blocks"](torch, s_in.float(), 32)
    assert torch.allclose(s_out, torch.nn.functional.linear(blocks, values), rtol=0, atol=1e-6)
    assert seen["record"]["student_head"] == {"stored": "8-bit blocks of 32", "digest": "d" * 64}


def test_blocks_8bit_rows_are_what_mobius_embedding_graph_stores(script):
    """`blocks_8bit_rows` reads a table back as `onnx_mobius`'s quantize step stores it
    (`blocks_8bit`, which `gather_8bit` writes): the same codes and scales, a block of zeros as
    zeros."""
    from litetune import onnx_mobius

    quantize: dict[str, Any] = {"__name__": "onnx_quantize"}
    exec(compile(onnx_mobius.QUANTIZE_SOURCE, "onnx_quantize.py", "exec"), quantize)  # noqa: S102
    rng = np.random.default_rng(0)
    w = rng.normal(size=(6, 64)).astype(np.float32)
    w[2, :32] = 0.0
    codes, scales = quantize["blocks_8bit"](w, 32)
    stored = (codes.astype(np.float32).reshape(6, 2, 32) - 128) * scales[..., None]
    got = script["blocks_8bit_rows"](torch, torch.from_numpy(w))
    assert torch.equal(got, torch.from_numpy(stored.reshape(6, 64)))
    assert torch.equal(got[2, :32], torch.zeros(32))


def test_a_gemma4s_per_layer_table_is_named_among_what_the_student_computes_in_float(script):
    "mobius stores Gemma 4's per-layer table at 8 bits; the student computes it in float."
    model = _gemma4_text()
    names = script["per_layer_tables"](model)
    assert names and all(n.endswith("embed_tokens_per_layer") for n in names)
    assert script["per_layer_tables"](_model("qwen2")) == []


@pytest.mark.parametrize("reads_head", [True, False, "blocks"])
def test_an_onnx_students_tied_table_is_the_heads_8_bits_only_where_the_table_reads_them(
    script, tmp_path, monkeypatch, reads_head
):
    torch.manual_seed(0)
    tied = _model("qwen2")
    tied.config.tie_word_embeddings = True
    tied.lm_head.weight = tied.model.embed_tokens.weight
    model_dir, data, work, result, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.ONNX_GRID, model=tied
    )
    assert (report.get("head") or {}).get("tied"), report.get("head")
    extra, values = _onnx_head8(tmp_path, model_dir)
    extra["head8"]["table_reads_head"] = reads_head is True
    if reads_head == "blocks":
        # mobius: the table stored apart from the projection, at 8 bits in blocks of 32.
        extra["head8"]["table"] = "8 bits in blocks of 32, symmetric"
    seen = {}

    def tune_int4(torch_, np_, core, model, rows, *args, **kwargs):
        table = model.get_input_embeddings()
        script["set_mode"](False)
        seen["teacher"] = table.weight.detach().cpu().clone()
        script["set_mode"](True)
        seen["student"] = table.weight.detach().cpu().clone()
        script["set_mode"](False)
        seen["record"] = args[-1]
        raise _Stop

    monkeypatch.setitem(script, "tune_int4", tune_int4)
    with pytest.raises(_Stop):
        _tune(
            script, tmp_path, monkeypatch, model_dir, data, work, result, extra | {"target": "onnx"}
        )
    record = seen["record"]
    if reads_head == "blocks":
        blocks = script["blocks_8bit_rows"](torch, seen["teacher"])
        assert torch.equal(seen["student"], blocks) and not torch.equal(blocks, seen["teacher"])
        assert record["student_table"].startswith("8 bits in blocks of 32, symmetric")
        assert "model.embed_tokens" not in record["student_in_float"]
    elif reads_head:
        assert torch.equal(seen["student"], values.to(seen["student"].dtype))
        assert record["student_table"] == "the output projection's 8 bits, which it reads"
        assert "model.embed_tokens" not in record["student_in_float"]
    else:
        assert torch.equal(seen["student"], seen["teacher"])
        assert "student_table" not in record
        assert "model.embed_tokens" in record["student_in_float"]


def test_an_onnx_tuning_without_the_exporters_head_is_not_tuned(script, tmp_path, monkeypatch):
    model_dir, data, work, result, _ = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.ONNX_GRID
    )
    told, _ = _tune(
        script, tmp_path, monkeypatch, model_dir, data, work, result, {"target": "onnx"}
    )
    assert told["method"] == "not_tuned", told
    assert "8-bit output projection was not given" in told["reason"]


def test_the_int8_check_reads_a_bfloat16_checkpoint_in_rows(tmp_path: Any) -> None:
    """numpy has no bfloat16, the dtype most Gemma 4 family checkpoints are saved in: `Rows` reads
    such a weight through torch, each row the float32 torch gives, and the check passes on it."""
    safetensors_torch = pytest.importorskip("safetensors.torch")
    weight = torch.randn(7, 64).to(torch.bfloat16)
    path = tmp_path / "m.safetensors"
    safetensors_torch.save_file({"model.embed_tokens.weight": weight}, str(path))
    source = int4_gptq.COMPARE_SCRIPT
    space: dict = {"__name__": "_compare_under_test", "__file__": str(int4_gptq.CORE_FILE)}
    exec(source[: source.index("\ndef main(")], space)  # noqa: S102
    rows = space["Rows"](path, "model.embed_tokens.weight", (7, 64))
    read = rows.read(2, 5)
    assert read.dtype == np.float32
    assert np.array_equal(read, weight[2:5].float().numpy())
    full = weight.float().numpy()
    scales = (np.maximum(np.abs(full).max(axis=1), 1e-9) / 127.0).astype(np.float32)
    codes = np.clip(np.rint(full / scales[:, None]), -128, 127).astype(np.int8)
    assert space["per_channel_check_rows"](codes, scales, rows, step=3)["equal"]


def test_the_read_back_digests_each_saved_float_weight_as_the_whole_file_read_did(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """After saving, each 2-D float tensor of the file is digested a block of rows at a time
    (`saved_digests`), not the whole file read back beside the model: the same keys and the same
    digests as reading it whole, the integer and 1-D tensors left out as before."""
    numpy_st = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(3)
    tensors = {
        "a.weight": rng.normal(size=(37, 24)).astype(np.float32),
        "b.weight": rng.normal(size=(5, 8)).astype(np.float16),
        "c.bias": rng.normal(size=(24,)).astype(np.float32),
        "d.codes": rng.integers(0, 15, size=(6, 4)).astype(np.uint8),
    }
    path = tmp_path / "model.safetensors"
    numpy_st.save_file(tensors, str(path))
    script = int4_gptq.gptq_script()
    (tmp_path / "gptq_core.py").write_bytes(int4_gptq.CORE_FILE.read_bytes())
    monkeypatch.delitem(sys.modules, "gptq_core", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    space: dict = {"__name__": "gptq_under_test", "__file__": str(tmp_path / "gptq.py")}
    exec(compile(script[: script.index("\ndef main(")], "gptq_script.py", "exec"), space)  # noqa: S102
    space["DIGEST_VALUES"] = 50  # two rows of a.weight a block: 19 blocks, the last one row
    whole = [
        (key, space["digest"](value))
        for key, value in numpy_st.load_file(str(path)).items()
        if value.ndim == 2 and value.dtype.kind == "f"
    ]
    assert sorted(space["saved_digests"](path)) == sorted(whole)
    assert {key for key, _ in whole} == {"a.weight", "b.weight"}


def test_gptq_replays_each_layer_though_it_keeps_no_later_layers_input(tmp_path, monkeypatch):
    """The capture keeps layer 0's inputs and layer 1's first, for the replay check, and no other
    layer input: each later one is given the quantised previous layer's output instead. The step
    still takes the replay path; a capture that fails falls back to the slower general path. Three
    layers, so a layer past the second, whose captured input is not kept, is replayed too."""
    _, _, _, _, report = _gptq_on_a_small_qwen2(
        tmp_path, monkeypatch, int4_gptq.LITERT_GRID, model=_model("qwen2", layers=3)
    )
    assert len([k for k in report["on_grid"] if ".layers.2." in k]) == 7, report["on_grid"]
    assert not report["layers_rounded"], report["layers_rounded"]
    assert report["hessians"].startswith("each layer replayed"), report["hessians"]


def test_gptq_replayed_layer_by_layer_quantises_as_the_whole_model_run_does(tmp_path, monkeypatch):
    """Each layer replayed on the quantised previous layer's output sees what the whole model,
    run with its earlier layers quantised, gives that layer (the general path): the same weights
    and the same error, on three layers, so the third's input, not kept from the capture, is the
    second's quantised output and not a stale one."""
    load_file = pytest.importorskip("safetensors.torch").load_file
    model = _model("qwen2", layers=3)
    _, _, replay_work, _, replayed = _gptq_on_a_small_qwen2(
        tmp_path / "replay", monkeypatch, int4_gptq.LITERT_GRID, model=model
    )
    assert replayed["hessians"].startswith("each layer replayed")
    with monkeypatch.context() as m:
        # The replay check fails, so the step takes the general path.
        m.setattr(torch, "allclose", lambda *a, **k: False)
        _, _, general_work, _, general = _gptq_on_a_small_qwen2(
            tmp_path / "general", monkeypatch, int4_gptq.LITERT_GRID, model=model
        )
    assert not general["hessians"].startswith("each layer replayed")
    assert replayed["on_grid"] == general["on_grid"]
    a = load_file(str(next((replay_work / "checkpoint").glob("*.safetensors"))))
    b = load_file(str(next((general_work / "checkpoint").glob("*.safetensors"))))
    for key in replayed["on_grid"]:
        assert torch.allclose(a[key], b[key], rtol=0, atol=1e-6), key
    assert replayed["weighted_error"]["gptq"] == pytest.approx(
        general["weighted_error"]["gptq"], rel=1e-5
    )
