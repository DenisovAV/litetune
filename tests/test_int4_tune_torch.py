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


def _model(family: str) -> Any:
    torch.manual_seed(0)
    common = dict(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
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


def _gptq_on_a_small_qwen2(tmp_path, monkeypatch, grid, dense=(), model=None):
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
    assert report["method"] == "gptq", report
    return model_dir, data, work, result, report


RENDERING = {"runtime_rendered": False, "tools": None, "call_probe": None, "source": None}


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


def _tune(script, tmp_path, monkeypatch, model_dir, data, gptq_work, gptq_result):
    import json

    # A GPU is not needed to compute it; the step's device check is what refuses without one.
    monkeypatch.setitem(script, "tuning_device", lambda torch, setting, need: ("cpu", None))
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
