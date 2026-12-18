"""The float reference's generations kept for reuse (`llm_reference_cache`, wired into
`evaluate.HuggingFaceBackend`): a complete run is stored under a key of everything the
generation script is given or reads; a later run with the same key takes it instead of starting
the script; a change to any part of the key runs it again; an entry that cannot be used is not
used and is replaced; the engine description says which happened. The environment is this
file's own fake (`FakeReferenceRun`), answering the device probe and the generation script."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import mark_provisioned, probe_answer
from test_verify import CpuCandidateBackend, text_rows

from litetune import devices, envs, evaluate, llm_audio, llm_reference_cache
from litetune.evaluate import (
    PROBE_FIELDS,
    REFERENCE_CACHE,
    RUN_OBSERVED,
    DecodeConfig,
    HuggingFaceBackend,
)
from litetune.llm_reference_cache import (
    CACHE_SCHEMA,
    load_reference,
    reference_cache_dir,
    reference_cache_path,
    reference_key,
    reference_key_fields,
    store_reference,
)
from litetune.prompt_mode import PromptMode
from litetune.verify import BackendPair, VerifyRequest, run_verify

# The real host readers, taken at import: conftest replaces them for every test
# (`_hermetic_reference_cache_host`).
REAL_CPU_IDENTITY = llm_reference_cache.cpu_identity
REAL_GPU_NAMES = llm_reference_cache.gpu_names

PROMPTS = ["classify 0", "classify 1", "classify 2"]
TEXTS = [f"label_{i}<end_of_turn>" for i in range(3)]


class FakeReferenceRun:
    """`StageEnv.run` for a real `HuggingFaceBackend`: the device probe (`-c`) answers
    `probe`, and the generation script writes one completion per prompt and a run report
    naming `reports_device` (the spec's device unless set). Counts the script's runs."""

    def __init__(self, probe: str | None = None) -> None:
        self.probe = probe if probe is not None else probe_answer("cpu")
        self.specs: list[dict[str, Any]] = []
        self.returncode = 0
        self.skip_index: int | None = None
        self.reports_device: str | None = None

    @property
    def scripts(self) -> int:
        return len(self.specs)

    def __call__(self, args: list[str], timeout: int = 3600, **kwargs: Any) -> Any:
        if args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, self.probe, "")
        spec = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        self.specs.append(spec)
        device = self.reports_device or spec["device"]
        Path(spec["run_report"]).write_text(
            json.dumps({"device": device, "generation_settings_not_applied": {}}),
            encoding="utf-8",
        )
        Path(spec["out"]).write_text(
            "\n".join(
                json.dumps({"index": i, "text": f"label_{i}<end_of_turn>"})
                for i in range(len(spec["prompts"]))
                if i != self.skip_index
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, self.returncode, "", "")


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    folder = tmp_path / "run" / "model"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "gemma3_text"}', encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights-1")
    (folder / "generation_config.json").write_text('{"repetition_penalty": 1.0}', encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "additional_chat_templates").mkdir()
    (folder / "additional_chat_templates" / "tool_use.jinja").write_text("{{ x }}", "utf-8")
    return folder


def ready(env: envs.StageEnv, *distributions: str) -> None:
    """Provisioned, with installed distributions to read (`installed_distributions`)."""
    mark_provisioned(env)
    site = env.path / "lib" / "python3.12" / "site-packages"
    for name in distributions or ("torch-2.5.1.dist-info", "transformers-5.16.1.dist-info"):
        (site / name).mkdir(parents=True, exist_ok=True)


CPU = {"machine": "x86_64", "count": 8, "models": ["AMD EPYC 7B12"]}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeReferenceRun:
    ready(envs.TRAIN)
    run = FakeReferenceRun()
    monkeypatch.setattr(envs.StageEnv, "run", run)
    # Not this machine's GPUs, CPU or name: the key is under test, not the host.
    monkeypatch.setattr(llm_reference_cache, "gpu_names", lambda: ["NVIDIA A100, 550.0"])
    monkeypatch.setattr(llm_reference_cache, "cpu_identity", lambda: dict(CPU))
    monkeypatch.setattr(llm_reference_cache, "this_hostname", lambda: "box-1")
    monkeypatch.delenv("LITETUNE_DEVICE", raising=False)
    for name in llm_reference_cache.KEYED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return run


def _backend(checkpoint: Path, **kw: Any) -> HuggingFaceBackend:
    return HuggingFaceBackend(model=str(checkpoint), auto_provision=False, **kw)


def _cache_files() -> list[Path]:
    root = reference_cache_dir()
    return sorted(root.glob("*.json")) if root.is_dir() else []


# ---------------------------------------------------------------------------
# Where the cache is
# ---------------------------------------------------------------------------


def test_the_cache_lives_under_litetunes_cache_root(monkeypatch, tmp_path):
    monkeypatch.setenv("LITETUNE_CACHE_DIR", str(tmp_path / "synced"))
    assert reference_cache_dir() == tmp_path / "synced" / "llm-reference"
    assert reference_cache_path("ab12") == tmp_path / "synced" / "llm-reference" / "ab12.json"
    # Beside the closed loop's cache, not in it.
    from litetune import vla_verify

    assert reference_cache_dir().parent == vla_verify.reference_cache_dir().parent
    assert reference_cache_dir() != vla_verify.reference_cache_dir()


# ---------------------------------------------------------------------------
# A run that writes the cache, and one that reuses it
# ---------------------------------------------------------------------------


def test_a_complete_run_is_stored_and_the_next_one_reuses_it(fake, checkpoint):
    first = _backend(checkpoint)
    ran = first.generate(PROMPTS)
    assert fake.scripts == 1
    stored = first.describe()[REFERENCE_CACHE]
    assert stored["source"] == "run"
    assert "note" not in stored
    assert [Path(stored["path"])] == _cache_files()

    second = _backend(checkpoint)
    reused = second.generate(PROMPTS)
    assert fake.scripts == 1, "the script did not start again"
    assert [(g.index, g.prompt, g.text, g.ok) for g in reused] == [
        (g.index, g.prompt, g.text, g.ok) for g in ran
    ]
    cache = second.describe()[REFERENCE_CACHE]
    assert cache["source"] == "cache"
    assert cache["key"] == stored["key"]
    assert Path(cache["path"]) == Path(stored["path"])
    assert cache["produced"]["host"]
    # The rest of the description is the producing run's.
    left = {k: v for k, v in first.describe().items() if k != REFERENCE_CACHE}
    right = {k: v for k, v in second.describe().items() if k != REFERENCE_CACHE}
    assert left == right
    assert second.device == "cpu" and second.device_observed


def test_a_reused_run_reports_its_run_fields_and_this_backends_configuration(fake, checkpoint):
    _backend(checkpoint).generate(PROMPTS)
    # Declared now, inferred then: both render the same way, so the same key.
    declared = _backend(checkpoint, declared_prompt_mode=PromptMode.PRERENDERED)
    declared.generate(PROMPTS)
    described = declared.describe()
    assert described[REFERENCE_CACHE]["source"] == "cache"
    assert described["prompt_mode_declared"] is True
    # Audio fields are described only for rows with an audio clip.
    assert set(RUN_OBSERVED) - {"audio_attention", "audio_soft_tokens"} <= set(described)


def test_the_stored_record_holds_its_fields_texts_and_digest(fake, checkpoint):
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    record = json.loads(Path(backend.describe()[REFERENCE_CACHE]["path"]).read_text("utf-8"))
    assert record["schema"] == CACHE_SCHEMA
    assert record["key"] == reference_key(record["fields"])
    assert record["texts"] == TEXTS
    assert record["record_sha256"] == llm_reference_cache.record_sha256(record)
    assert REFERENCE_CACHE not in record["engine"]
    assert record["fields"]["checkpoint"]["model.safetensors"].startswith("sha256:")


# ---------------------------------------------------------------------------
# Each part of the key: a change runs the reference again
# ---------------------------------------------------------------------------


def _change_weights(checkpoint, monkeypatch, fake):
    (checkpoint / "model.safetensors").write_bytes(b"weights-2")
    return {}


def _change_generation_config(checkpoint, monkeypatch, fake):
    (checkpoint / "generation_config.json").write_text(
        '{"repetition_penalty": 1.1}', encoding="utf-8"
    )
    return {}


def _add_a_file(checkpoint, monkeypatch, fake):
    (checkpoint / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return {}


def _change_max_tokens(checkpoint, monkeypatch, fake):
    return {"decode": DecodeConfig(max_tokens=64)}


def _apply_the_template(checkpoint, monkeypatch, fake):
    return {"runtime_rendered": True}


def _add_declarations(checkpoint, monkeypatch, fake):
    return {"declarations": [{"name": "set_alarm", "parameters": {}}]}


def _change_attention(checkpoint, monkeypatch, fake):
    return {"attn_implementation": "sdpa"}


def _change_device(checkpoint, monkeypatch, fake):
    fake.probe = probe_answer("cuda", cuda_build="12.4", device_count=1)
    return {}


def _change_host_record(checkpoint, monkeypatch, fake):
    fake.probe = probe_answer("cpu", os_version="6.9.0-other")
    return {}


def _change_environment_identity(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(envs.StageEnv, "identity", property(lambda self: "0123456789ab"))
    # Ready under the new identity too, so the run is keyed rather than unprobed.
    ready(envs.TRAIN)
    return {}


def _change_environment_name(checkpoint, monkeypatch, fake):
    other = dataclasses.replace(envs.TRAIN, name="train-other")
    ready(other)
    return {"env": other}


def _change_script(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(evaluate, "_HF_GENERATE_SCRIPT", evaluate._HF_GENERATE_SCRIPT + "\n#\n")
    return {}


def _change_litetune_version(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(llm_reference_cache, "__version__", "0.0.0+other")
    return {}


def _change_key_version(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(llm_reference_cache, "KEY_VERSION", llm_reference_cache.KEY_VERSION + 1)
    return {}


def _change_cpu(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(llm_reference_cache, "cpu_identity", lambda: {**CPU, "count": 16})
    return {}


def _change_cpu_model(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(
        llm_reference_cache, "cpu_identity", lambda: {**CPU, "models": ["Intel Xeon"]}
    )
    return {}


def _change_a_nested_file(checkpoint, monkeypatch, fake):
    (checkpoint / "additional_chat_templates" / "tool_use.jinja").write_text("{{ tools }}", "utf-8")
    return {}


def _change_distributions(checkpoint, monkeypatch, fake):
    ready(envs.TRAIN, "tokenizers-0.22.1.dist-info")
    return {}


def _change_hostname(checkpoint, monkeypatch, fake):
    monkeypatch.setattr(llm_reference_cache, "this_hostname", lambda: "box-2")
    return {}


def _set_a_variable(checkpoint, monkeypatch, fake):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    return {}


CHANGES = {
    "weights": _change_weights,
    "generation config": _change_generation_config,
    "a file added": _add_a_file,
    "max tokens": _change_max_tokens,
    "chat template applied": _apply_the_template,
    "declarations": _add_declarations,
    "attention": _change_attention,
    "device": _change_device,
    "host record": _change_host_record,
    "environment identity": _change_environment_identity,
    "environment name": _change_environment_name,
    "script": _change_script,
    "litetune version": _change_litetune_version,
    "key version": _change_key_version,
    "cpu": _change_cpu,
    "cpu model": _change_cpu_model,
    "nested file": _change_a_nested_file,
    "installed distributions": _change_distributions,
    "hostname": _change_hostname,
    "variable": _set_a_variable,
}


@pytest.mark.parametrize("change", list(CHANGES), ids=list(CHANGES))
def test_a_change_to_any_part_of_the_key_runs_the_reference_again(
    fake, checkpoint, monkeypatch, change
):
    _backend(checkpoint).generate(PROMPTS)
    assert fake.scripts == 1
    kwargs = CHANGES[change](checkpoint, monkeypatch, fake)
    again = _backend(checkpoint, **kwargs)
    again.generate(PROMPTS)
    assert fake.scripts == 2, f"a changed {change} reused the cached reference"
    cache = again.describe()[REFERENCE_CACHE]
    assert cache["source"] == "run"
    # Run because the key differs, not because the run could not be keyed.
    assert "note" not in cache
    assert len(_cache_files()) == 2


def test_other_prompts_run_the_reference_again(fake, checkpoint):
    _backend(checkpoint).generate(PROMPTS)
    _backend(checkpoint).generate([*PROMPTS[:2], "classify 9"])
    assert fake.scripts == 2


def test_another_gpu_runs_the_reference_again(fake, checkpoint, monkeypatch):
    fake.probe = probe_answer("cuda", cuda_build="12.4", device_count=1)
    _backend(checkpoint).generate(PROMPTS)
    monkeypatch.setattr(llm_reference_cache, "gpu_names", lambda: ["NVIDIA L4, 550.0"])
    _backend(checkpoint).generate(PROMPTS)
    assert fake.scripts == 2


def test_another_picture_runs_the_reference_again(fake, checkpoint):
    def pictured(digest: str) -> HuggingFaceBackend:
        return _backend(
            checkpoint,
            images=tuple({"path": f"p{i}.png", "sha256": f"{digest}{i}"} for i in range(3)),
            template="{{ messages }}",
            vision_tokens=280,
        )

    pictured("a").generate(PROMPTS)
    pictured("a").generate(PROMPTS)
    assert fake.scripts == 1
    pictured("b").generate(PROMPTS)
    assert fake.scripts == 2


def test_a_picture_moved_to_another_path_with_the_same_bytes_is_the_same_key(fake, checkpoint):
    def pictured(folder: str) -> HuggingFaceBackend:
        return _backend(
            checkpoint,
            images=tuple({"path": f"{folder}/p{i}.png", "sha256": f"d{i}"} for i in range(3)),
            template="{{ messages }}",
            vision_tokens=280,
        )

    pictured("one").generate(PROMPTS)
    pictured("two").generate(PROMPTS)
    assert fake.scripts == 1


def test_the_key_fields_name_every_part():
    fields = reference_key_fields(
        script="s",
        model_files={"b": "sha256:2", "a": "sha256:1"},
        inputs={"prompts": ["p"]},
        env_name="train",
        env_identity="abc",
        distributions=["torch-2.5.1.dist-info"],
        device="cpu",
        host={"os": "Linux", "chip_error": "no sysctl"},
        cpu={"count": 2},
        gpus=None,
        hostname="h",
        variables={"OMP_NUM_THREADS": None},
    )
    assert set(fields) == {
        "code",
        "checkpoint",
        "inputs_sha256",
        "environment",
        "device",
        "host",
        "variables",
    }
    assert list(fields["checkpoint"]) == ["a", "b"]
    # Why a chip could not be read is not a fact about the arithmetic.
    assert fields["host"]["record"] == {"os": "Linux"}


# ---------------------------------------------------------------------------
# What is not cached
# ---------------------------------------------------------------------------


def test_a_hub_name_is_not_cached(fake):
    backend = HuggingFaceBackend(model="org/reference", auto_provision=False)
    backend.generate(PROMPTS)
    backend.generate(PROMPTS)
    assert fake.scripts == 2
    note = backend.describe()[REFERENCE_CACHE]["note"]
    assert "not a local folder" in note
    assert _cache_files() == []


def test_an_adapter_folder_is_not_cached(fake, checkpoint):
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "adapter_config.json" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_an_unanswered_probe_is_not_cached(fake, checkpoint):
    fake.probe = ""
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "no device was established" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_a_run_missing_a_row_is_not_cached(fake, checkpoint):
    fake.skip_index = 1
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "not every prompt" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_a_run_that_exited_non_zero_is_not_cached(fake, checkpoint):
    fake.returncode = 1
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "not every prompt" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_a_run_on_another_device_than_keyed_is_not_cached(fake, checkpoint):
    fake.probe = probe_answer("cuda", cuda_build="12.4", device_count=1)
    fake.reports_device = "cpu"
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "keyed for" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_a_key_that_cannot_be_computed_runs_without_the_cache(fake, checkpoint, monkeypatch):
    def broken(_model: str) -> dict[str, str]:
        raise PermissionError("denied")

    monkeypatch.setattr(llm_reference_cache, "checkpoint_digests", broken)
    backend = _backend(checkpoint)
    generations = backend.generate(PROMPTS)
    assert all(g.ok for g in generations)
    assert "PermissionError" in backend.describe()[REFERENCE_CACHE]["note"]


# ---------------------------------------------------------------------------
# Entries that cannot be used
# ---------------------------------------------------------------------------


def _stored_path(fake, checkpoint) -> Path:
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    return Path(backend.describe()[REFERENCE_CACHE]["path"])


def _age(path: Path) -> None:
    """Older than `REPAIR_AFTER_S`, so a writer may replace it."""
    old = time.time() - llm_reference_cache.REPAIR_AFTER_S - 60
    os.utime(path, (old, old))


def _edit(path: Path, change, resign: bool = True) -> None:
    """Change a stored entry; with `resign` its digest is recomputed, so the checks after the
    digest are what is tested."""
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    if resign:
        record["record_sha256"] = llm_reference_cache.record_sha256(record)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p.write_text('{"schema": "lite', encoding="utf-8"),
        lambda p: p.write_bytes(b"\xff\xfe\x00"),
        lambda p: _edit(p, lambda r: r.update(schema="other/1")),
        lambda p: p.write_text("unrelated notes, please keep\n", encoding="utf-8"),
    ],
    ids=["truncated", "not utf-8", "schema", "notes"],
)
def test_a_file_at_an_entry_name_that_is_not_an_entry_is_never_replaced(fake, checkpoint, damage):
    """Audit 2: a file the cache cannot read as one of its entries may be anything a user put
    there; it is not renamed or removed, and the run is not cached."""
    path = _stored_path(fake, checkpoint)
    damage(path)
    _age(path)
    kept = path.read_bytes()
    again = _backend(checkpoint)
    generations = again.generate(PROMPTS)
    assert fake.scripts == 2
    assert [g.text for g in generations] == TEXTS
    cache = again.describe()[REFERENCE_CACHE]
    assert cache["source"] == "run"
    assert "is not a litetune.llm.reference/1 entry" in cache["note"]
    assert "left as it is and this run is not cached" in cache["note"]
    assert path.read_bytes() == kept
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        (lambda p: _edit(p, lambda r: r["fields"].update(device="mps")), "other key fields"),
        (lambda p: _edit(p, lambda r: r.update(texts=r["texts"][:2])), "one generation for each"),
        (lambda p: _edit(p, lambda r: r["texts"].__setitem__(0, "x"), resign=False), "digest"),
        (lambda p: _edit(p, lambda r: r["engine"].update(backend="cuda"), resign=False), "digest"),
        (lambda p: _edit(p, lambda r: r.update(limitations=["x"]), resign=False), "digest"),
        (lambda p: _edit(p, lambda r: r["produced"].update(host="h"), resign=False), "digest"),
        (lambda p: _edit(p, lambda r: r.pop("engine")), "how the reference ran"),
        (lambda p: _edit(p, lambda r: r.update(limitations=[1])), "limitations"),
    ],
    ids=[
        "fields",
        "count",
        "edited text",
        "edited engine",
        "edited limitations",
        "edited produced",
        "engine",
        "limits",
    ],
)
def test_an_entry_that_cannot_be_used_is_said_run_again_and_replaced(
    fake, checkpoint, damage, said
):
    path = _stored_path(fake, checkpoint)
    damage(path)
    _age(path)
    again = _backend(checkpoint)
    generations = again.generate(PROMPTS)
    assert fake.scripts == 2
    assert [g.text for g in generations] == TEXTS
    cache = again.describe()[REFERENCE_CACHE]
    assert cache["source"] == "run"
    assert said in cache["note"]
    # Replaced by the complete run, so the next one reuses it.
    third = _backend(checkpoint)
    third.generate(PROMPTS)
    assert fake.scripts == 2
    assert third.describe()[REFERENCE_CACHE]["source"] == "cache"


def test_a_usable_entry_is_never_overwritten(fake, checkpoint):
    path = _stored_path(fake, checkpoint)
    record = json.loads(path.read_text(encoding="utf-8"))
    written, why = store_reference(record["fields"], record["texts"], record["engine"], [])
    assert written is None and "already holds" in (why or "")
    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_a_second_writer_after_the_first_leaves_the_entry_as_it_is(tmp_path):
    fields = {"key": "same"}
    root = tmp_path / "cache"
    first, _ = store_reference(fields, ["a"], {"engine": "transformers"}, [], root)
    second, why = store_reference(fields, ["a"], {"engine": "transformers"}, [], root)
    assert first == root / f"{reference_key(fields)}.json"
    assert second is None and "already holds" in (why or "")
    assert sorted(p.name for p in root.iterdir()) == [first.name]
    record, problem = load_reference(fields, 1, root)
    assert problem is None and record is not None and record["texts"] == ["a"]


def test_a_write_that_fails_leaves_no_partial_file(tmp_path, monkeypatch):
    def refuse(src: Any, dst: Any, data: bytes) -> None:
        raise PermissionError("the target is open in another process")

    monkeypatch.setattr(llm_reference_cache, "_publish", refuse)
    root = tmp_path / "cache"
    path, why = store_reference({"k": 1}, ["a"], {}, [], root)
    assert path is None and "PermissionError" in (why or "")
    assert list(root.iterdir()) == []


def test_a_missing_entry_is_a_plain_miss(tmp_path):
    assert load_reference({"k": 1}, 1, tmp_path) == (None, None)


# ---------------------------------------------------------------------------
# The host, read in the parent
# ---------------------------------------------------------------------------


def test_cpu_identity_reads_cpuinfo_and_works_without_sched_getaffinity(tmp_path, monkeypatch):
    info = tmp_path / "cpuinfo"
    info.write_text(
        "processor\t: 0\nmodel name\t: AMD EPYC 7B12\n\n"
        "processor\t: 1\nmodel name\t: AMD EPYC 7B12\n",
        encoding="utf-8",
    )
    # Windows and macOS have no sched_getaffinity.
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    found = REAL_CPU_IDENTITY(info)
    assert found["models"] == ["AMD EPYC 7B12"]
    assert found["count"] == os.cpu_count()


def test_cpu_identity_names_an_arm_core_and_survives_no_cpuinfo(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd0c\n", "utf-8")
    assert REAL_CPU_IDENTITY(info)["models"] == ["implementer 0x41 part 0xd0c"]
    assert len(REAL_CPU_IDENTITY(tmp_path / "absent")["models"]) == 1


def test_gpu_names_is_none_without_nvidia_smi():
    def missing(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    assert REAL_GPU_NAMES(missing) is None

    def answered(args: list[str], **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(args, 0, "NVIDIA A100-SXM4-40GB, 550.54\n\n", "")

    assert REAL_GPU_NAMES(answered) == ["NVIDIA A100-SXM4-40GB, 550.54"]


# ---------------------------------------------------------------------------
# Through verify: the second report is the first apart from the cache fields
# ---------------------------------------------------------------------------


def _strip(manifest: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(manifest, sort_keys=True)
    copy = json.loads(text)
    copy["measurements"]["reference"]["engine"].pop(REFERENCE_CACHE)
    for volatile in ("timings", "started_at", "finished_at", "duration_s"):
        copy.pop(volatile, None)
    return copy


def test_a_second_verify_reuses_the_reference_and_reports_the_same(write_split, fake, checkpoint):
    rows = text_rows(6)
    data = write_split(rows)

    def once() -> dict[str, Any]:
        request = VerifyRequest(
            model=data.parent / "model.litertlm",
            reference=str(checkpoint),
            data=data,
            scorer="exact-text",
        )
        pair = BackendPair(
            candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
            reference=_backend(checkpoint),
        )
        return run_verify(request, backends=pair).manifest

    first = once()
    second = once()
    assert fake.scripts == 1
    assert first["measurements"]["reference"]["engine"][REFERENCE_CACHE]["source"] == "run"
    reused = second["measurements"]["reference"]["engine"][REFERENCE_CACHE]
    assert reused["source"] == "cache"
    assert reused["key"] == first["measurements"]["reference"]["engine"][REFERENCE_CACHE]["key"]
    assert _strip(first) == _strip(second)


# ---------------------------------------------------------------------------
# Rows with pictures or audio: each input the script reads for them is keyed
# ---------------------------------------------------------------------------


def _pictured(checkpoint: Path, template: str = "{{ m }}", vision_tokens: int = 280):
    return _backend(
        checkpoint,
        images=tuple({"path": f"p{i}.png", "sha256": f"d{i}"} for i in range(3)),
        template=template,
        vision_tokens=vision_tokens,
    )


def _heard(checkpoint: Path, digest: str = "c", template: str = "{{ m }}"):
    return _backend(
        checkpoint,
        audio=tuple({"path": f"c{i}.wav", "sha256": f"{digest}{i}"} for i in range(3)),
        template=template,
    )


@pytest.mark.parametrize(
    "second",
    [
        lambda c, mp: _pictured(c, template="{{ other }}"),
        lambda c, mp: _pictured(c, vision_tokens=560),
    ],
    ids=["template", "vision tokens"],
)
def test_a_changed_picture_input_runs_the_reference_again(fake, checkpoint, monkeypatch, second):
    _pictured(checkpoint).generate(PROMPTS)
    _pictured(checkpoint).generate(PROMPTS)
    assert fake.scripts == 1
    second(checkpoint, monkeypatch).generate(PROMPTS)
    assert fake.scripts == 2


def _other_max_audio_tokens(c: Path, mp: pytest.MonkeyPatch) -> HuggingFaceBackend:
    mp.setattr(llm_audio, "MAX_AUDIO_TOKENS", llm_audio.MAX_AUDIO_TOKENS + 1)
    return _heard(c)


@pytest.mark.parametrize(
    "second",
    [
        lambda c, mp: _heard(c, digest="other"),
        lambda c, mp: _heard(c, template="{{ other }}"),
        _other_max_audio_tokens,
    ],
    ids=["clip", "template", "max audio tokens"],
)
def test_a_changed_audio_input_runs_the_reference_again(fake, checkpoint, monkeypatch, second):
    _heard(checkpoint).generate(PROMPTS)
    _heard(checkpoint).generate(PROMPTS)
    assert fake.scripts == 1
    second(checkpoint, monkeypatch).generate(PROMPTS)
    assert fake.scripts == 2


def test_audio_rows_and_text_rows_are_different_keys(fake, checkpoint):
    _backend(checkpoint).generate(PROMPTS)
    _heard(checkpoint).generate(PROMPTS)
    assert fake.scripts == 2


# ---------------------------------------------------------------------------
# The checkpoint folder: subfolders, dot entries, links
# ---------------------------------------------------------------------------


def test_subfolders_are_hashed_by_relative_posix_path(checkpoint):
    (checkpoint / "a" / "b").mkdir(parents=True)
    (checkpoint / "a" / "b" / "c.json").write_text("{}", encoding="utf-8")
    digests = llm_reference_cache.checkpoint_digests(str(checkpoint))
    assert "a/b/c.json" in digests
    assert "additional_chat_templates/tool_use.jinja" in digests
    assert list(digests) == sorted(digests)


def test_dot_files_and_dot_folders_are_not_hashed(fake, checkpoint):
    _backend(checkpoint).generate(PROMPTS)
    (checkpoint / ".DS_Store").write_bytes(b"finder")
    (checkpoint / ".cache" / "huggingface").mkdir(parents=True)
    (checkpoint / ".cache" / "huggingface" / "x.lock").write_text("1", encoding="utf-8")
    _backend(checkpoint).generate(PROMPTS)
    assert fake.scripts == 1
    assert not any(
        part.startswith(".")
        for name in llm_reference_cache.checkpoint_digests(str(checkpoint))
        for part in name.split("/")
    )


def _symlink(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"no symbolic links here: {exc}")


def test_a_linked_file_is_hashed_by_what_it_points_at(fake, checkpoint, tmp_path):
    blob = tmp_path / "blobs" / "weights"
    blob.parent.mkdir()
    blob.write_bytes(b"blob-1")
    (checkpoint / "model.safetensors").unlink()
    _symlink(blob, checkpoint / "model.safetensors")
    _backend(checkpoint).generate(PROMPTS)
    blob.write_bytes(b"blob-2")
    _backend(checkpoint).generate(PROMPTS)
    assert fake.scripts == 2


def test_a_linked_folder_is_walked_once_even_in_a_cycle(checkpoint):
    _symlink(checkpoint, checkpoint / "loop")
    digests = llm_reference_cache.checkpoint_digests(str(checkpoint))
    assert digests["loop/"] == "link to an enclosing folder"
    assert not any(name.startswith("loop/") and name != "loop/" for name in digests)


def test_a_link_that_points_nowhere_leaves_the_run_uncached(fake, checkpoint, tmp_path):
    _symlink(tmp_path / "absent", checkpoint / "dangling.json")
    backend = _backend(checkpoint)
    assert all(g.ok for g in backend.generate(PROMPTS))
    assert "not cached" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


# ---------------------------------------------------------------------------
# This invocation's probe, and the producing run's
# ---------------------------------------------------------------------------


def test_a_reused_reference_reports_this_invocations_probe(fake, checkpoint, monkeypatch):
    _backend(checkpoint).generate(PROMPTS)
    monkeypatch.setenv("LITETUNE_DEVICE", "cpu")
    reused = _backend(checkpoint)
    reused.generate(PROMPTS)
    described = reused.describe()
    assert described[REFERENCE_CACHE]["source"] == "cache"
    assert described["device_source"] == devices.DEVICE_VARIABLE
    assert described["device_probe"]["source"] == devices.DEVICE_VARIABLE
    producing = described[REFERENCE_CACHE]["producing_probe"]
    assert set(producing) == set(PROBE_FIELDS)
    assert producing["device_source"] == "probe"


def test_a_reused_reference_reports_the_producing_runs_readings(fake, checkpoint):
    path = _stored_path(fake, checkpoint)
    _edit(path, lambda r: r["engine"].update(mps_memory_sampled_max={"bytes": 7}, backend="cpu"))
    reused = _backend(checkpoint)
    reused.generate(PROMPTS)
    described = reused.describe()
    assert described[REFERENCE_CACHE]["source"] == "cache"
    assert described["mps_memory_sampled_max"] == {"bytes": 7}
    assert not set(PROBE_FIELDS) & set(RUN_OBSERVED)


def test_a_reused_reference_replays_the_cached_runs_limitations(write_split, fake, checkpoint):
    rows = text_rows(6)
    data = write_split(rows)

    def once() -> dict[str, Any]:
        request = VerifyRequest(
            model=data.parent / "model.litertlm",
            reference=str(checkpoint),
            data=data,
            scorer="exact-text",
        )
        pair = BackendPair(
            candidate=CpuCandidateBackend(texts=[r["target"] for r in rows]),
            reference=_backend(checkpoint),
        )
        return run_verify(request, backends=pair).manifest

    first = once()
    entry = Path(first["measurements"]["reference"]["engine"][REFERENCE_CACHE]["path"])
    _edit(entry, lambda r: r.update(limitations=["the MPS budget was 9 GiB of 16"]))
    second = once()
    assert "the MPS budget was 9 GiB of 16" not in first["limitations"]
    assert "the MPS budget was 9 GiB of 16" in second["limitations"]


# ---------------------------------------------------------------------------
# Host facts that cannot be read
# ---------------------------------------------------------------------------


def test_cuda_without_a_gpu_identity_is_not_cached(fake, checkpoint, monkeypatch):
    fake.probe = probe_answer("cuda", cuda_build="12.4", device_count=1)
    monkeypatch.setattr(llm_reference_cache, "gpu_names", lambda: None)
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "the GPUs" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


@pytest.mark.parametrize(
    "cpu",
    [{**CPU, "models": [None]}, {**CPU, "models": []}, {**CPU, "count": None}],
    ids=["model unread", "no model", "no count"],
)
def test_an_unread_cpu_is_not_cached(fake, checkpoint, monkeypatch, cpu):
    monkeypatch.setattr(llm_reference_cache, "cpu_identity", lambda: cpu)
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "the CPU's model and count" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_a_mac_whose_chip_cannot_be_read_is_not_cached(fake, checkpoint, monkeypatch):
    def refused(_key: str) -> str:
        raise devices.HostReadError("sysctl refused")

    monkeypatch.setattr(devices, "read_sysctl", refused)
    monkeypatch.setattr(devices.sys, "platform", "darwin")
    fake.probe = probe_answer("cpu", os="Darwin", machine="arm64")
    backend = _backend(checkpoint)
    backend.generate(PROMPTS)
    assert "chip" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_an_environment_with_no_readable_distributions_is_not_cached(fake, checkpoint):
    other = dataclasses.replace(envs.TRAIN, name="train-bare")
    mark_provisioned(other)
    backend = _backend(checkpoint, env=other)
    backend.generate(PROMPTS)
    assert "installed distributions" in backend.describe()[REFERENCE_CACHE]["note"]


def test_installed_distributions_reads_a_windows_layout(tmp_path):
    (tmp_path / "Lib" / "site-packages" / "torch-2.5.1.dist-info").mkdir(parents=True)
    (tmp_path / "Lib" / "site-packages" / "torch").mkdir()
    assert llm_reference_cache.installed_distributions(tmp_path) == ["torch-2.5.1.dist-info"]


@pytest.mark.parametrize("name", llm_reference_cache.KEYED_VARIABLES)
def test_each_keyed_variable_runs_the_reference_again(fake, checkpoint, monkeypatch, name):
    _backend(checkpoint).generate(PROMPTS)
    monkeypatch.setenv(name, "1")
    _backend(checkpoint).generate(PROMPTS)
    assert fake.scripts == 2


def test_the_new_isa_and_reproducibility_variables_are_keyed():
    assert {"MKL_CBWR", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"} <= set(
        llm_reference_cache.KEYED_VARIABLES
    )


# ---------------------------------------------------------------------------
# Failures inside the cache become notes
# ---------------------------------------------------------------------------


def test_a_cache_dir_that_cannot_be_named_is_a_note(fake, checkpoint, monkeypatch):
    def broken() -> Path:
        raise RuntimeError("no home")

    monkeypatch.setattr(llm_reference_cache, "reference_cache_dir", broken)
    backend = _backend(checkpoint)
    assert all(g.ok for g in backend.generate(PROMPTS))
    assert "RuntimeError: no home" in backend.describe()[REFERENCE_CACHE]["note"]


def test_a_lookup_that_raises_is_a_note_and_the_reference_runs(fake, checkpoint, monkeypatch):
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("lookup broke")

    monkeypatch.setattr(llm_reference_cache, "load_reference", broken)
    backend = _backend(checkpoint)
    assert all(g.ok for g in backend.generate(PROMPTS))
    assert fake.scripts == 1
    assert "lookup broke" in backend.describe()[REFERENCE_CACHE]["note"]
    assert backend.cached_engine is None


def test_a_store_that_raises_is_a_note(fake, checkpoint, monkeypatch):
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("store broke")

    monkeypatch.setattr(llm_reference_cache, "store_reference", broken)
    backend = _backend(checkpoint)
    assert all(g.ok for g in backend.generate(PROMPTS))
    assert "store broke" in backend.describe()[REFERENCE_CACHE]["note"]


class _RefusedPath:
    """A cache path the system refuses to look up, as a name too long for it."""

    def stat(self) -> Any:
        raise OSError(errno.ENAMETOOLONG, "File name too long")

    def __str__(self) -> str:
        return "/too/long"


def test_a_path_the_system_refuses_is_said_not_taken_for_a_miss(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_reference_cache, "reference_cache_path", lambda *a: _RefusedPath())
    record, why = load_reference({"k": 1}, 1, tmp_path)
    assert record is None
    assert why is not None and "could not be looked up" in why


def test_writers_racing_on_one_key_leave_one_complete_entry_and_no_partial_file(tmp_path):
    fields = {"key": "raced"}
    root = tmp_path / "cache"
    start = threading.Barrier(8)
    results: list[tuple[Any, Any]] = []

    def write() -> None:
        start.wait()
        results.append(store_reference(fields, ["a", "b"], {"engine": "transformers"}, [], root))

    threads = [threading.Thread(target=write) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 8
    assert any(path is not None for path, _ in results)
    assert sorted(p.name for p in root.iterdir()) == [f"{reference_key(fields)}.json"]
    record, problem = load_reference(fields, 2, root)
    assert problem is None and record is not None and record["texts"] == ["a", "b"]


# ---------------------------------------------------------------------------
# The real host readers
# ---------------------------------------------------------------------------


def test_the_real_readers_are_what_conftest_replaced():
    assert REAL_CPU_IDENTITY.__module__ == "litetune.llm_reference_cache"
    assert REAL_GPU_NAMES.__module__ == "litetune.llm_reference_cache"


# ---------------------------------------------------------------------------
# The folder changing under a run; the first writer of a key
# ---------------------------------------------------------------------------


def test_a_folder_that_changes_while_the_reference_runs_is_not_stored(
    fake, checkpoint, monkeypatch
):
    real_call = fake.__call__

    def changing(stage: Any, args: list[str], timeout: int = 3600, **kwargs: Any) -> Any:
        done = real_call(args, timeout, **kwargs)
        if args[1] != "-c":
            (checkpoint / "model.safetensors").write_bytes(b"weights-during-the-run")
        return done

    monkeypatch.setattr(envs.StageEnv, "run", changing)
    backend = _backend(checkpoint)
    assert all(g.ok for g in backend.generate(PROMPTS))
    assert "changed while the reference ran" in backend.describe()[REFERENCE_CACHE]["note"]
    assert _cache_files() == []


def test_the_key_and_the_spec_are_built_from_one_set_of_inputs(fake, checkpoint, monkeypatch):
    calls: list[int] = []
    real = HuggingFaceBackend._spec_inputs

    def counted(self: HuggingFaceBackend, prompts: Any) -> dict[str, Any]:
        calls.append(1)
        return real(self, prompts)

    monkeypatch.setattr(HuggingFaceBackend, "_spec_inputs", counted)
    _backend(checkpoint).generate(PROMPTS)
    assert len(calls) == 1


def test_the_first_writer_of_a_key_wins_and_a_later_one_keeps_its_own(tmp_path):
    fields = {"key": "first"}
    root = tmp_path / "cache"
    first, _ = store_reference(fields, ["first run"], {"engine": "transformers"}, [], root)
    later, why = store_reference(fields, ["later run"], {"engine": "transformers"}, [], root)
    assert first is not None and later is None and "already holds" in (why or "")
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["first run"]
    assert sorted(p.name for p in root.iterdir()) == [first.name]


def test_a_refused_entry_is_replaced_by_the_next_writer(tmp_path):
    fields = {"key": "refused"}
    root = tmp_path / "cache"
    path, _ = store_reference(fields, ["old"], {}, [], root)
    assert path is not None
    _edit(path, lambda r: r.update(texts=["edited"]), resign=False)
    _age(path)
    again, why = store_reference(fields, ["new"], {}, [], root)
    assert again == path and why is None
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["new"]


@pytest.mark.parametrize("content", [b"not json", b"[]", b'{"schema": "mine/1"}', b"\xff"])
def test_a_foreign_file_at_the_key_is_kept_and_the_run_not_cached(tmp_path, content):
    fields = {"key": "foreign"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    _age(path)
    written, why = store_reference(fields, ["new"], {}, [], root)
    assert written is None and "is not a litetune.llm.reference/1 entry" in (why or "")
    assert path.read_bytes() == content
    assert [p.name for p in root.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "name", ["PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"]
)
def test_the_mps_watermarks_are_keyed(name):
    assert name in llm_reference_cache.KEYED_VARIABLES


# ---------------------------------------------------------------------------
# Folders reached through more than one path
# ---------------------------------------------------------------------------


def _plain_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "plain"
    (folder / "a").mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "a" / "tool_use.jinja").write_text("{{ tools }}", encoding="utf-8")
    return folder


def test_a_folder_aliased_by_a_link_is_hashed_under_both_paths(tmp_path):
    folder = _plain_folder(tmp_path)
    _symlink(folder / "a", folder / "additional_chat_templates")
    linked = llm_reference_cache.checkpoint_digests(str(folder))
    assert "a/tool_use.jinja" in linked
    assert "additional_chat_templates/tool_use.jinja" in linked
    (folder / "additional_chat_templates").unlink()
    assert llm_reference_cache.checkpoint_digests(str(folder)) != linked


def test_an_indirect_cycle_is_recorded_and_not_followed(tmp_path):
    folder = _plain_folder(tmp_path)
    _symlink(folder, folder / "a" / "b")
    digests = llm_reference_cache.checkpoint_digests(str(folder))
    assert digests["a/b/"] == "link to an enclosing folder"
    assert not any(name.startswith("a/b/a") for name in digests)


def test_a_folder_past_the_bounds_is_not_cacheable(tmp_path, monkeypatch):
    folder = _plain_folder(tmp_path)
    monkeypatch.setattr(llm_reference_cache, "MAX_ENTRIES", 2)
    with pytest.raises(llm_reference_cache.NotCacheable, match="more than 2 entries"):
        llm_reference_cache.checkpoint_digests(str(folder))
    monkeypatch.setattr(llm_reference_cache, "MAX_ENTRIES", 100)
    monkeypatch.setattr(llm_reference_cache, "MAX_DEPTH", 0)
    with pytest.raises(llm_reference_cache.NotCacheable, match="deeper than 0"):
        llm_reference_cache.checkpoint_digests(str(folder))


# ---------------------------------------------------------------------------
# Repairing a refused entry, and file systems without hard links
# ---------------------------------------------------------------------------


def _corrupt_entry(fields: dict[str, Any], root: Path) -> Path:
    path = reference_cache_path(reference_key(fields), root)
    path.parent.mkdir(parents=True, exist_ok=True)
    # One of this cache's entries that cannot be used: only those are repaired.
    path.write_text(json.dumps({"schema": llm_reference_cache.CACHE_SCHEMA}), encoding="utf-8")
    _age(path)
    return path


def test_of_two_writers_repairing_one_entry_the_first_stands(tmp_path):
    fields = {"key": "repaired"}
    root = tmp_path / "cache"
    _corrupt_entry(fields, root)
    first, _ = store_reference(fields, ["A"], {}, [], root)
    second, why = store_reference(fields, ["B"], {}, [], root)
    assert first is not None and second is None and "already holds" in (why or "")
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["A"]
    assert sorted(p.name for p in root.iterdir()) == [first.name]


def test_two_writers_racing_to_repair_one_entry_leave_the_winners(tmp_path):
    fields = {"key": "raced repair"}
    root = tmp_path / "cache"
    for _ in range(20):
        _corrupt_entry(fields, root)
        start = threading.Barrier(2)
        results: dict[str, Any] = {}

        def write(text: str, start: threading.Barrier, results: dict[str, Any]) -> None:
            start.wait()
            results[text] = store_reference(fields, [text], {}, [], root)

        threads = [threading.Thread(target=write, args=(t, start, results)) for t in ("A", "B")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        winners = [t for t, (path, _) in results.items() if path is not None]
        assert len(winners) == 1, results
        record, _ = load_reference(fields, 1, root)
        assert record is not None and record["texts"] == winners
        assert [p.name for p in root.iterdir()] == [f"{reference_key(fields)}.json"]


def test_an_entry_published_while_this_writer_repairs_goes_back(tmp_path, monkeypatch):
    """The rename aside can take another writer's entry, published after this one read the
    refused one: it is put back, and this writer loses to it."""
    fields = {"key": "put back"}
    root = tmp_path / "cache"
    path = _corrupt_entry(fields, root)
    real_rename = os.rename
    published = {"done": False}

    def rename(src: Any, dst: Any) -> None:
        if Path(src) == path and not published["done"]:
            published["done"] = True
            path.unlink()
            assert store_reference(fields, ["other"], {}, [], root)[0] == path
        real_rename(src, dst)

    monkeypatch.setattr(llm_reference_cache.os, "rename", rename)
    mine, why = store_reference(fields, ["mine"], {}, [], root)
    assert mine is None and "already holds" in (why or "")
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["other"]


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes with os.rename, not os.link")
@pytest.mark.parametrize(
    "code",
    sorted(llm_reference_cache.NO_HARD_LINKS),
    ids=lambda c: errno.errorcode.get(c, str(c)),
)
def test_without_hard_links_the_entry_is_created_exclusively(tmp_path, monkeypatch, code):
    def no_links(src: Any, dst: Any) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(llm_reference_cache.os, "link", no_links)
    fields = {"key": "no links"}
    root = tmp_path / "cache"
    first, why = store_reference(fields, ["first"], {}, [], root)
    assert first is not None, why
    second, why = store_reference(fields, ["second"], {}, [], root)
    assert second is None and "already holds" in (why or "")
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["first"]
    assert sorted(p.name for p in root.iterdir()) == [first.name]


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes with os.rename, not os.link")
def test_another_link_error_is_not_taken_for_missing_hard_links(tmp_path, monkeypatch):
    def broken(src: Any, dst: Any) -> None:
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(llm_reference_cache.os, "link", broken)
    path, why = store_reference({"key": "eio"}, ["a"], {}, [], tmp_path / "cache")
    assert path is None and "could not be written" in (why or "")
    assert list((tmp_path / "cache").iterdir()) == []


# ---------------------------------------------------------------------------
# Third review: entries being written, paths multiplied by links, a folder at the key
# ---------------------------------------------------------------------------


def test_a_recent_entry_that_cannot_be_used_is_left_as_it_may_be_being_written(tmp_path):
    fields = {"key": "in progress"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    path.parent.mkdir(parents=True)
    path.write_text('{"schema": "lite', encoding="utf-8")
    written, why = store_reference(fields, ["mine"], {}, [], root)
    assert written is None and "maybe still being written" in (why or "")
    assert path.read_text(encoding="utf-8") == '{"schema": "lite'
    _age(path)
    # Old, and still not an entry this cache can read as its own: left, uncached.
    written, why = store_reference(fields, ["mine"], {}, [], root)
    assert written is None and "is not a litetune.llm.reference/1 entry" in (why or "")
    assert path.read_text(encoding="utf-8") == '{"schema": "lite'


def test_a_folder_at_the_key_is_left_alone(tmp_path):
    fields = {"key": "folder"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    (path / "inside").mkdir(parents=True)
    _age(path)
    written, why = store_reference(fields, ["mine"], {}, [], root)
    assert written is None and "is not a file" in (why or "")
    assert (path / "inside").is_dir()
    assert sorted(p.name for p in root.iterdir()) == [path.name]


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes with os.rename, not os.link")
def test_a_writer_whose_name_is_taken_while_it_writes_loses(tmp_path, monkeypatch):
    """Without hard links, another writer moves this one's half-written entry aside and
    publishes its own: this writer reports the key taken and leaves the other's entry."""
    fields = {"key": "taken"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    other = tmp_path / "other.json"
    other.write_text("the other writer's entry", encoding="utf-8")

    def no_links(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "cross-device link")

    real_fsync = os.fsync

    def taken(fd: int) -> None:
        real_fsync(fd)
        os.rename(path, tmp_path / "moved-aside")
        os.rename(other, path)

    monkeypatch.setattr(llm_reference_cache.os, "link", no_links)
    monkeypatch.setattr(llm_reference_cache.os, "fsync", taken)
    written, why = store_reference(fields, ["mine"], {}, [], root)
    assert written is None and "already holds" in (why or "")
    assert path.read_text(encoding="utf-8") == "the other writer's entry"


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes with os.rename, not os.link")
def test_a_failed_write_removes_only_this_writers_file(tmp_path, monkeypatch):
    fields = {"key": "failed write"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    other = tmp_path / "other.json"
    other.write_text("the other writer's entry", encoding="utf-8")

    def no_links(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "cross-device link")

    def fails(fd: int) -> None:
        os.rename(path, tmp_path / "moved-aside")
        os.rename(other, path)
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(llm_reference_cache.os, "link", no_links)
    monkeypatch.setattr(llm_reference_cache.os, "fsync", fails)
    written, why = store_reference(fields, ["mine"], {}, [], root)
    assert written is None and "could not be written" in (why or "")
    assert path.read_text(encoding="utf-8") == "the other writer's entry"


@pytest.mark.skipif(os.name == "nt", reason="Windows publishes with os.rename, not os.link")
def test_a_failed_write_of_its_own_file_removes_it(tmp_path, monkeypatch):
    def no_links(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "cross-device link")

    def fails(fd: int) -> None:
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(llm_reference_cache.os, "link", no_links)
    monkeypatch.setattr(llm_reference_cache.os, "fsync", fails)
    root = tmp_path / "cache"
    written, why = store_reference({"key": "eio"}, ["mine"], {}, [], root)
    assert written is None and "could not be written" in (why or "")
    assert list(root.iterdir()) == []


def test_links_that_multiply_paths_without_a_cycle_are_bounded_quickly(tmp_path):
    """Thirty folders, each with two links to the next: about 2**30 paths and no cycle."""
    folder = tmp_path / "chain"
    levels = [folder / f"d{i}" for i in range(31)]
    for level in levels:
        level.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (levels[-1] / "leaf.json").write_text("{}", encoding="utf-8")
    for here, below in zip(levels, levels[1:], strict=False):
        _symlink(below, here / "left")
        _symlink(below, here / "right")
    started = time.monotonic()
    with pytest.raises(llm_reference_cache.NotCacheable, match="entries"):
        llm_reference_cache.checkpoint_digests(str(folder))
    assert time.monotonic() - started < 30


@pytest.mark.parametrize(
    "content",
    [b"", json.dumps({"schema": llm_reference_cache.CACHE_SCHEMA, "key": "x"}).encode()[:40]],
    ids=["empty", "cut short"],
)
def test_an_entry_of_its_own_cut_short_is_repaired(tmp_path, content):
    """Without hard links an entry is written into its name (`_publish`): one cut short by a
    killed run is the cache's own, and is replaced once it is old."""
    fields = {"key": "cut short"}
    root = tmp_path / "cache"
    path = reference_cache_path(reference_key(fields), root)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    _age(path)
    written, why = store_reference(fields, ["new"], {}, [], root)
    assert written == path, why
    record, _ = load_reference(fields, 1, root)
    assert record is not None and record["texts"] == ["new"]
