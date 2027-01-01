"""What the VLA direction recognises, and the split record it reads back (`vla_dataset`)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from vla_processors import (
    POSTPROCESSOR,
    PREPROCESSOR,
    PROCESSOR_FILES,
    hub_snapshot,
    shared_blob_snapshot,
    write_processors,
)

from litetune.vla_dataset import (
    DIGEST_SOURCE,
    DIRECTION,
    PROCESSOR_FILES_SOURCE,
    SPLIT_KIND,
    VlaError,
    hub_cache_root,
    hub_dataset_id,
    is_vla_onnx_folder,
    is_vla_policy,
    is_vla_split,
    looks_like_lerobot_dataset,
    processor_files,
    read_split,
)


def _write(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _split(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": SPLIT_KIND,
        "schema": 1,
        "dataset": {"repo_id": "lerobot/libero", "path": None, "revision": "a" * 40, **DIGESTS},
        "seed": 0,
        "heldout_rule": "per task",
        "train_episodes": [0, 1, 3],
        "heldout_episodes": [2],
        "tasks": {"pick": {"train": [0, 1, 3], "heldout": [2]}},
        "frames": {"train": 30, "heldout": 10},
    }
    for key, value in overrides.items():
        if value is _DROP:
            record.pop(key)
        else:
            record[key] = value
    return record


_DROP = object()
DIGESTS = {
    "info_sha256": "1" * 64,
    "episodes_meta_sha256": "2" * 64,
    "task_source": "data",
    "task_source_sha256": "3" * 64,
}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def test_a_directory_with_meta_info_json_is_a_lerobot_dataset(tmp_path):
    _write(tmp_path / "ds" / "meta" / "info.json", {"codebase_version": "v3.0"})
    assert looks_like_lerobot_dataset(tmp_path / "ds")
    assert looks_like_lerobot_dataset(str(tmp_path / "ds"))


def test_a_directory_without_it_is_not(tmp_path):
    (tmp_path / "ds" / "meta").mkdir(parents=True)
    assert not looks_like_lerobot_dataset(tmp_path / "ds")


def test_an_existing_file_is_not_even_when_shaped_like_a_hub_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "org" / "data.jsonl", {})
    assert not looks_like_lerobot_dataset("org/data.jsonl")


@pytest.mark.parametrize("name", ["lerobot/libero", "HuggingFaceVLA/libero", "a.b/c-d_e"])
def test_an_org_name_string_that_is_not_a_path_is_a_hub_id(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert looks_like_lerobot_dataset(name)


@pytest.mark.parametrize("name", ["libero", "a/b/c", "/abs/x", "./x/y", "org/"])
def test_other_strings_are_not_hub_ids(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert not looks_like_lerobot_dataset(name)


def test_a_split_is_recognised_by_its_kind(tmp_path):
    assert is_vla_split(_write(tmp_path / "split.json", _split()))
    assert not is_vla_split(_write(tmp_path / "other.json", {"kind": "rows"}))
    assert not is_vla_split(tmp_path / "missing.json")
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    assert not is_vla_split(tmp_path / "list.json")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert not is_vla_split(tmp_path / "broken.json")


def test_a_policy_is_litetunes_record_or_a_smolvla_config(tmp_path):
    _write(tmp_path / "tuned" / "litetune.json", {"direction": DIRECTION})
    _write(tmp_path / "bare" / "config.json", {"type": "smolvla"})
    _write(tmp_path / "pi0" / "config.json", {"type": "pi0"})
    _write(tmp_path / "llm" / "litetune.json", {"direction": "llm"})
    assert is_vla_policy(tmp_path / "tuned")
    assert is_vla_policy(tmp_path / "bare")
    assert not is_vla_policy(tmp_path / "pi0")
    assert not is_vla_policy(tmp_path / "llm")
    assert not is_vla_policy(tmp_path / "tuned" / "litetune.json")
    assert not is_vla_policy(tmp_path / "absent")


def test_an_onnx_folder_needs_both_its_record_and_the_graph(tmp_path):
    folder = tmp_path / "fp32"
    _write(folder / "convert.json", {"direction": DIRECTION})
    assert not is_vla_onnx_folder(folder)
    (folder / "model.onnx").write_bytes(b"graph")
    assert is_vla_onnx_folder(folder)
    _write(folder / "convert.json", {"direction": "llm"})
    assert not is_vla_onnx_folder(folder)


# ---------------------------------------------------------------------------
# read_split
# ---------------------------------------------------------------------------


def test_a_valid_split_reads_back(tmp_path):
    split = read_split(_write(tmp_path / "split.json", _split()))
    assert split.seed == 0
    assert split.train_episodes == (0, 1, 3)
    assert split.heldout_episodes == (2,)
    assert split.tasks == {"pick": {"train": (0, 1, 3), "heldout": (2,)}}
    assert split.repo_id == "lerobot/libero"
    assert split.revision == "a" * 40
    assert split.local_path is None


def test_a_local_split_names_its_path(tmp_path):
    dataset = {"repo_id": None, "path": "/data/ds", "revision": None, **DIGESTS}
    split = read_split(_write(tmp_path / "split.json", _split(dataset=dataset)))
    assert split.local_path == "/data/ds"
    assert split.repo_id is None and split.revision is None


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"kind": "rows"}, "kind is 'rows'"),
        ({"schema": 2}, "schema 2"),
        ({"seed": True}, "seed must be an integer"),
        ({"seed": "0"}, "seed must be an integer"),
        ({"dataset": []}, "dataset must be an object"),
        ({"dataset": {"repo_id": None, "path": None, **DIGESTS}}, "neither a repo_id nor a path"),
        ({"train_episodes": []}, "train_episodes is empty"),
        ({"heldout_episodes": []}, "heldout_episodes is empty"),
        ({"train_episodes": _DROP}, "train_episodes must be a list"),
        ({"train_episodes": [0, -1]}, "train_episodes must be a list"),
        ({"train_episodes": [0, True]}, "train_episodes must be a list"),
        ({"train_episodes": [0, 1.0]}, "train_episodes must be a list"),
        ({"heldout_episodes": [2, 2]}, "lists an episode more than once"),
        ({"tasks": []}, "tasks must be an object"),
        ({"tasks": {"pick": [0]}}, "tasks['pick'] must be an object"),
        ({"tasks": {"pick": {"train": "0"}}}, "tasks['pick'].train must be a list"),
    ],
)
def test_schema_problems_are_named(tmp_path, overrides, reason):
    path = _write(tmp_path / "split.json", _split(**overrides))
    with pytest.raises(VlaError, match=re.escape(reason)):
        read_split(path)


def test_an_episode_in_both_halves_is_refused(tmp_path):
    path = _write(
        tmp_path / "split.json", _split(train_episodes=[0, 1, 2, 7], heldout_episodes=[2, 7, 9])
    )
    with pytest.raises(VlaError) as caught:
        read_split(path)
    assert "2 episode(s) are in both train and held-out (first [2, 7])" in str(caught.value)
    assert "must not overlap" in str(caught.value)


@pytest.mark.parametrize("text", ["{", "[1, 2]", ""])
def test_an_unreadable_split_is_refused(tmp_path, text):
    path = tmp_path / "split.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(VlaError, match="not a readable JSON object"):
        read_split(path)


def test_a_missing_split_is_refused(tmp_path):
    with pytest.raises(VlaError, match="not a readable JSON object"):
        read_split(tmp_path / "absent.json")


@pytest.mark.parametrize(
    "name", ["data/rows.jsonl", "data/rows.json", "org/notes.TXT", "org/table.csv"]
)
def test_a_missing_file_name_is_not_a_hub_id(name, tmp_path, monkeypatch):
    """A typo'd JSONL path must not be taken for a dataset and provision the VLA environment."""
    monkeypatch.chdir(tmp_path)
    assert hub_dataset_id(name) is None
    assert not looks_like_lerobot_dataset(name)


def test_a_folder_named_like_the_owner_does_not_make_a_hub_id_a_path(tmp_path, monkeypatch):
    """HF_LEROBOT_HOME=./lerobot leaves a `lerobot` folder here; `lerobot/libero` is still the
    Hub's (the 2026-12-31 convert that rounded int4 to nearest for want of it)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "lerobot" / "lerobot").mkdir(parents=True)
    assert hub_dataset_id("lerobot/libero") == "lerobot/libero"
    assert looks_like_lerobot_dataset("lerobot/libero")
    # The whole path existing is a path, as before.
    (tmp_path / "lerobot" / "libero").mkdir()
    assert hub_dataset_id("lerobot/libero") is None


def test_a_windows_spelled_hub_id_beside_its_owners_folder_is_a_hub_id(tmp_path, monkeypatch):
    from pathlib import PureWindowsPath

    from litetune import vla_dataset

    monkeypatch.chdir(tmp_path)
    (tmp_path / "lerobot").mkdir()
    monkeypatch.setattr(vla_dataset, "PurePath", PureWindowsPath)
    assert hub_dataset_id("lerobot\\libero") == "lerobot/libero"
    assert hub_dataset_id(".\\lerobot\\libero") is None


def test_the_hubs_refusal_names_a_folder_called_like_the_owner(tmp_path, monkeypatch):
    from litetune.vla_dataset import owner_folder_note

    monkeypatch.chdir(tmp_path)
    assert owner_folder_note("data/train") == ""
    assert owner_folder_note(None) == ""
    (tmp_path / "data").write_text("", encoding="utf-8")
    assert owner_folder_note("data/train") == "", "a file is not the folder a path would be in"
    (tmp_path / "data").unlink()
    (tmp_path / "data").mkdir()
    note = owner_folder_note("data/train")
    assert "there is a folder data here, but no train in it" in note
    assert "misspelt" in note


def test_a_windows_spelled_hub_id_comes_back_with_slashes(tmp_path, monkeypatch):
    from pathlib import PureWindowsPath

    from litetune import vla_dataset

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vla_dataset, "PurePath", PureWindowsPath)
    assert hub_dataset_id("lerobot\\libero") == "lerobot/libero"
    assert hub_dataset_id(".\\lerobot\\libero") is None


@pytest.mark.skipif(os.name == "nt", reason="on Windows a backslash is a separator")
def test_a_backslash_is_not_a_separator_on_posix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert hub_dataset_id("lerobot\\libero") is None


@pytest.mark.parametrize(
    ("digests", "reason"),
    [
        ({"info_sha256": None}, "dataset.info_sha256 None is not a sha256"),
        ({"info_sha256": "A" * 64}, "dataset.info_sha256 'AAAA"),
        ({"info_sha256": "1" * 63}, "dataset.info_sha256 '111"),
        ({"episodes_meta_sha256": "z" * 64}, "dataset.episodes_meta_sha256 'zzz"),
        ({"task_source": "guess"}, "dataset.task_source is 'guess', not one of"),
        ({"task_source": None}, "dataset.task_source is None"),
        ({"task_source_sha256": None}, "tasks read from data/ need the sha256"),
        ({"task_source_sha256": "3" * 40}, "tasks read from data/ need the sha256"),
        (
            {"task_source": "meta/episodes", "task_source_sha256": "3" * 64},
            "with tasks from meta/episodes the episode files' digest covers them",
        ),
    ],
)
def test_the_dataset_digests_are_checked(tmp_path, digests, reason):
    dataset = {"repo_id": "lerobot/libero", "path": None, "revision": "a" * 40, **DIGESTS}
    dataset.update(digests)
    path = _write(tmp_path / "split.json", _split(dataset=dataset))
    with pytest.raises(VlaError, match=re.escape(reason)):
        read_split(path)


def test_tasks_from_the_episode_table_carry_no_separate_digest(tmp_path):
    dataset = {
        "repo_id": "lerobot/x",
        "path": None,
        **DIGESTS,
        "task_source": "meta/episodes",
        "task_source_sha256": None,
    }
    split = read_split(_write(tmp_path / "split.json", _split(dataset=dataset)))
    assert split.dataset["task_source"] == "meta/episodes"


def test_the_digest_source_is_standard_library_only_and_defines_the_function():
    import ast

    tree = ast.parse(DIGEST_SOURCE)
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module)])
    }
    assert imported == {"hashlib", "pathlib"}
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "dataset_digests" in names
    args = next(n for n in tree.body if getattr(n, "name", "") == "dataset_digests").args
    assert [a.arg for a in args.args] == ["root", "task_source"]


def _digests(root: Path, task_source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(compile(DIGEST_SOURCE, "digest", "exec"), namespace)
    return namespace["dataset_digests"](str(root), task_source)


def test_the_digests_are_the_documented_algorithm(tmp_path):
    import hashlib

    root = tmp_path / "ds"
    files = {
        "meta/info.json": b'{"codebase_version": "v3.0"}',
        "meta/episodes/chunk-000/file-001.parquet": b"episodes 1",
        "meta/episodes/chunk-000/file-000.parquet": b"episodes 0",
        "meta/tasks.parquet": b"tasks",
        "data/chunk-001/file-000.parquet": b"data 10",
        "data/chunk-000/file-000.parquet": b"data 00",
        "videos/x.mp4": b"not hashed",
    }
    for rel, content in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(content)

    def lines(names: list[str]) -> str:
        digest = hashlib.sha256()
        for name in names:
            digest.update(f"{name}\0{hashlib.sha256(files[name]).hexdigest()}\n".encode())
        return digest.hexdigest()

    episodes = lines(
        ["meta/episodes/chunk-000/file-000.parquet", "meta/episodes/chunk-000/file-001.parquet"]
    )
    assert _digests(root, "data") == {
        "info_sha256": hashlib.sha256(files["meta/info.json"]).hexdigest(),
        "episodes_meta_sha256": episodes,
        "task_source_sha256": lines(
            [
                "meta/tasks.parquet",
                "data/chunk-000/file-000.parquet",
                "data/chunk-001/file-000.parquet",
            ]
        ),
    }
    assert _digests(root, "meta/episodes")["task_source_sha256"] is None
    with pytest.raises(ValueError, match="unknown task source"):
        _digests(root, "guess")


# ---------------------------------------------------------------------------
# The processor files of a policy
# ---------------------------------------------------------------------------


def _source_processor_files(policy_dir: Path) -> list[str]:
    namespace: dict[str, Any] = {}
    exec(compile(PROCESSOR_FILES_SOURCE, "processor_files_source", "exec"), namespace)
    result: list[str] = namespace["processor_files"](str(policy_dir))
    return result


def test_processor_files_are_the_configs_their_state_files_and_every_declared_artifact(tmp_path):
    expected = write_processors(tmp_path)
    for name in ("config.json", "model.safetensors", "policy_preprocessor_stale.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "stray").mkdir()
    (tmp_path / "stray" / "file.json").write_text("{}", encoding="utf-8")
    assert processor_files(tmp_path) == expected == sorted(PROCESSOR_FILES)
    assert "tokenizer/special/added_tokens.json" in expected
    assert _source_processor_files(tmp_path) == expected


def _with_step(
    policy_dir: Path,
    step: dict[str, Any],
    config: dict[str, Any] = PREPROCESSOR,
    identified: bool = True,
):
    """Add `step` to a config, with a `registry_name` unless `identified` is False."""
    name = "policy_preprocessor.json" if config is PREPROCESSOR else "policy_postprocessor.json"
    entry = {"registry_name": "extra_step", **step} if identified else step
    _write(policy_dir / name, {**config, "steps": [*config["steps"], entry]})


def _remove_tree(path: Path) -> None:
    for child in sorted(path.rglob("*"), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    path.rmdir()


@pytest.mark.parametrize(
    "spoil, said",
    [
        (
            lambda d: (d / "policy_postprocessor.json").unlink(),
            "policy_postprocessor.json is missing",
        ),
        (lambda d: (d / "policy_preprocessor.json").write_text("[]"), "not a processor pipeline"),
        (lambda d: _write(d / "policy_postprocessor.json", {"steps": [1]}), "not a processor"),
        (lambda d: _remove_tree(d / "tokenizer"), "artifact tokenizer, which is missing"),
        (
            lambda d: (
                d / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
            ).unlink(),
            "state file",
        ),
        (lambda d: _with_step(d, {"artifacts": {"k": "../outside"}}), "must be inside the policy"),
        (lambda d: _with_step(d, {"artifacts": {"k": "/etc/passwd"}}), "must be inside the policy"),
        (lambda d: _with_step(d, {"artifacts": {"k": "C:\\x"}}), "must be inside the policy"),
        # Drive-relative on Windows: neither absolute nor `..`, and still another drive.
        (lambda d: _with_step(d, {"artifacts": {"k": "C:tok"}}), "must be inside the policy"),
        (lambda d: _with_step(d, {"artifacts": {"k": "tok/a:b"}}), "must be inside the policy"),
        (lambda d: _with_step(d, {"artifacts": {"k": "\\\\host\\share"}}), "must be inside"),
        # Rooted on the current Windows drive: no drive letter, no colon, no `..`.
        (lambda d: _with_step(d, {"artifacts": {"k": "\\tok"}}), "must be inside the policy"),
        (
            lambda d: _with_step(d, {"state_file": "a/../../b.safetensors"}, POSTPROCESSOR),
            "must be inside the policy",
        ),
        (lambda d: _with_step(d, {"artifacts": {"k": ""}}), "not a relative path"),
        (lambda d: _with_step(d, {"artifacts": ["tokenizer"]}), "artifacts is not an object"),
        # Falsy, and still not an object: LeRobot calls .items() on it.
        (lambda d: _with_step(d, {"artifacts": []}), "artifacts is not an object"),
        (lambda d: _with_step(d, {"artifacts": None}), "artifacts is not an object"),
        (lambda d: _with_step(d, {"artifacts": ""}), "artifacts is not an object"),
        (lambda d: _with_step(d, {"state_file": 3}, POSTPROCESSOR), "not a relative path"),
        # LeRobot's _is_processor_config: every step names a class or a registry_name.
        (lambda d: _with_step(d, {}, identified=False), "neither a class nor a registry_name"),
        (
            lambda d: _with_step(d, {"config": {}}, POSTPROCESSOR, identified=False),
            "neither a class nor a registry_name",
        ),
        (lambda d: _write(d / "policy_postprocessor.json", {"steps": {}}), "not a processor"),
        (
            lambda d: ((d / "empty").mkdir(), _with_step(d, {"artifacts": {"k": "empty"}})),
            "an empty directory",
        ),
    ],
)
def test_incomplete_processors_are_refused_by_both_definitions(tmp_path, spoil, said):
    write_processors(tmp_path)
    spoil(tmp_path)
    with pytest.raises(VlaError, match=re.escape(said)):
        processor_files(tmp_path)
    with pytest.raises(ValueError, match=re.escape(said)):
        _source_processor_files(tmp_path)


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:  # Windows without the privilege
        pytest.skip(f"symbolic links unavailable here: {exc}")


def _outside_file(d: Path) -> Path:
    outside = d.parent / "outside"
    outside.mkdir(exist_ok=True)
    (outside / "secret.json").write_text("{}", encoding="utf-8")
    return outside


def _link_artifact_dir(d: Path) -> None:
    _remove_tree(d / "tokenizer")
    _symlink(d / "tokenizer", _outside_file(d))


def _link_file_in_artifact(d: Path) -> None:
    _symlink(d / "tokenizer" / "secret.json", _outside_file(d) / "secret.json")


def _link_dir_in_artifact(d: Path) -> None:
    _symlink(d / "tokenizer" / "more", _outside_file(d))


def _link_file_inside_policy(d: Path) -> None:
    # Pointing inside the policy is still a link: refused, not followed.
    _symlink(d / "tokenizer" / "copy.json", d / "policy_preprocessor.json")


def _link_state_file(d: Path) -> None:
    state = d / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    state.unlink()
    _symlink(state, _outside_file(d) / "secret.json")


def _link_config(d: Path) -> None:
    (d / "policy_postprocessor.json").rename(_outside_file(d) / "post.json")
    _symlink(d / "policy_postprocessor.json", d.parent / "outside" / "post.json")


@pytest.mark.parametrize(
    "spoil",
    [
        _link_artifact_dir,
        _link_file_in_artifact,
        _link_dir_in_artifact,
        _link_file_inside_policy,
        _link_state_file,
        _link_config,
    ],
)
def test_a_symbolic_link_among_the_processor_files_is_refused_by_both_definitions(tmp_path, spoil):
    policy = tmp_path / "policy"
    write_processors(policy)
    spoil(policy)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(policy)
    with pytest.raises(ValueError, match="symbolic link"):
        _source_processor_files(policy)


def test_a_path_resolving_outside_the_policy_is_refused_when_no_link_shows(tmp_path, monkeypatch):
    # A link `is_symlink` does not report (a Windows junction is one) is caught by the resolve.
    policy = tmp_path / "policy"
    write_processors(policy)
    _link_state_file(policy)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    with pytest.raises(VlaError, match="resolves outside the policy"):
        processor_files(policy)
    with pytest.raises(ValueError, match="resolves outside the policy"):
        _source_processor_files(policy)


def test_a_single_file_artifact_and_a_windows_separator_are_read_as_posix(tmp_path):
    write_processors(tmp_path)
    (tmp_path / "vocab").mkdir()
    (tmp_path / "vocab" / "merges.txt").write_text("a b", encoding="utf-8")
    # Named by `class` alone, which LeRobot's _is_processor_config accepts as well.
    _with_step(
        tmp_path,
        {"class": "my.module.Step", "artifacts": {"merges": "vocab\\merges.txt"}},
        identified=False,
    )
    expected = sorted([*PROCESSOR_FILES, "vocab/merges.txt"])
    assert processor_files(tmp_path) == expected
    assert _source_processor_files(tmp_path) == expected


@pytest.fixture
def hub_cache(tmp_path, monkeypatch) -> Path:
    """This machine's Hub cache for the test, where huggingface_hub would look for it."""
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    return cache


def test_the_hub_cache_root_is_read_as_huggingface_hub_reads_it(tmp_path, monkeypatch):
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    # expanduser reads HOME on POSIX and USERPROFILE on Windows.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    assert hub_cache_root() == tmp_path / "home" / ".cache" / "huggingface" / "hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert hub_cache_root() == tmp_path / "xdg" / "huggingface" / "hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert hub_cache_root() == tmp_path / "hf" / "hub"
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
    assert hub_cache_root() == tmp_path / "legacy"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    assert hub_cache_root() == tmp_path / "cache"


@pytest.mark.parametrize("layout", [hub_snapshot, shared_blob_snapshot])
def test_a_hub_cache_snapshot_s_links_into_its_blobs_are_taken_by_both_definitions(
    hub_cache, layout
):
    snapshot = layout(hub_cache, PROCESSOR_FILES)
    assert all((snapshot / name).is_symlink() for name in PROCESSOR_FILES)
    assert processor_files(snapshot) == sorted(PROCESSOR_FILES)
    assert _source_processor_files(snapshot) == sorted(PROCESSOR_FILES)


@pytest.mark.parametrize("layout", [hub_snapshot, shared_blob_snapshot])
def test_a_snapshot_laid_out_like_the_cache_outside_the_cache_takes_no_link(
    hub_cache, tmp_path, layout
):
    snapshot = layout(tmp_path / "elsewhere", PROCESSOR_FILES)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(snapshot)
    with pytest.raises(ValueError, match="symbolic link"):
        _source_processor_files(snapshot)


@pytest.mark.parametrize(
    "where", ["outside", "other_repo", "cache_root", "repo_not_blobs", "shared_store_loose"]
)
def test_a_hub_cache_snapshot_s_link_out_of_its_repo_s_blobs_is_refused(hub_cache, tmp_path, where):
    snapshot = hub_snapshot(hub_cache, PROCESSOR_FILES)
    repo = snapshot.parent.parent
    if where == "outside":
        target = tmp_path / "secret.safetensors"
    elif where == "cache_root":
        # In the cache, and not in a blob store.
        target = hub_cache / "version.txt"
    elif where == "repo_not_blobs":
        target = repo / "refs" / "main"
    elif where == "shared_store_loose":
        # A link straight into the cache-wide store: the repo's blobs/ is the only way in.
        target = hub_cache / "blobs" / "ab" / ("ab" + "0" * 62)
    else:
        other = hub_snapshot(hub_cache, {"stats.safetensors": b"x"}, repo="org/other")
        target = (other / "stats.safetensors").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(b"x")
    state = snapshot / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    state.unlink()
    state.symlink_to(target)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(snapshot)
    with pytest.raises(ValueError, match="symbolic link"):
        _source_processor_files(snapshot)


def test_a_repo_blob_linked_anywhere_but_the_shared_store_is_refused(hub_cache, tmp_path):
    snapshot = hub_snapshot(hub_cache, PROCESSOR_FILES)
    state = snapshot / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    blob = state.resolve()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(blob.read_bytes())
    blob.unlink()
    blob.symlink_to(outside)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(snapshot)
    with pytest.raises(ValueError, match="symbolic link"):
        _source_processor_files(snapshot)


def test_a_snapshot_folder_not_named_by_a_commit_takes_no_link(hub_cache):
    snapshot = hub_snapshot(hub_cache, PROCESSOR_FILES)
    renamed = snapshot.parent / "main"
    snapshot.rename(renamed)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(renamed)


def test_a_linked_folder_in_a_hub_cache_snapshot_is_refused(hub_cache):
    snapshot = hub_snapshot(hub_cache, PROCESSOR_FILES)
    real = snapshot.parent / "tokenizer-real"
    (snapshot / "tokenizer").rename(real)
    (snapshot / "tokenizer").symlink_to(real)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(snapshot)
    with pytest.raises(ValueError, match="symbolic link"):
        _source_processor_files(snapshot)


def test_a_folder_named_like_a_snapshot_outside_a_models_folder_takes_no_link(tmp_path):
    policy = tmp_path / "plain" / "snapshots" / "abc"
    write_processors(policy)
    _link_state_file(policy)
    with pytest.raises(VlaError, match="symbolic link"):
        processor_files(policy)
