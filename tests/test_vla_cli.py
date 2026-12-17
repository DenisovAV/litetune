"""The CLI reaches the VLA path by what it is given, never a flag, and refuses LLM flags there."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from litetune import cli, verify, vla_convert, vla_dataset, vla_prepare, vla_tune, vla_verify
from litetune.checks import Outcome
from litetune.verify import EXIT_CODES, Status


def test_the_scorer_name_verify_routes_on_is_vla_verifys() -> None:
    assert verify.VLA_SCORER == vla_verify.SCORER == "action"


def test_verify_accepts_the_action_scorer() -> None:
    args = cli.build_parser().parse_args(
        ["verify", "--model", "m", "--reference", "r", "--data", "d", "--scorer", "action"]
    )
    assert args.scorer == vla_verify.SCORER


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}")
    return root


def _split(tmp_path: Path) -> Path:
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"kind": "lerobot-episodes", "schema": 1}))
    return path


def _policy(tmp_path: Path) -> Path:
    root = tmp_path / "policy"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"type": "smolvla"}))
    return root


class _Captured:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def result(self, request: Any) -> Any:
        self.requests.append(request)
        # As a run that claimed its output directory (`owned.claim`).
        return SimpleNamespace(outcome=Outcome.PASSED, as_dict=lambda: {"ok": True}, run_id="faked")


def test_prepare_on_a_lerobot_dataset_takes_the_vla_path(tmp_path: Path, monkeypatch) -> None:
    seen = _Captured()
    monkeypatch.setattr(vla_prepare, "run_vla_prepare", lambda req, events: seen.result(req))
    monkeypatch.setattr(vla_prepare, "summarise", lambda result: ["ok"])
    data = _dataset(tmp_path)
    code = cli.main(
        ["prepare", "--data", str(data), "--output-dir", str(tmp_path / "out"), "--seed", "7"]
    )
    assert code == 0
    (request,) = seen.requests
    assert isinstance(request, vla_prepare.VlaPrepareRequest)
    assert request.data == str(data)
    assert request.seed == 7


def test_prepare_takes_a_hub_id_that_is_not_a_path(tmp_path: Path, monkeypatch) -> None:
    seen = _Captured()
    monkeypatch.setattr(vla_prepare, "run_vla_prepare", lambda req, events: seen.result(req))
    monkeypatch.setattr(vla_prepare, "summarise", lambda result: ["ok"])
    monkeypatch.chdir(tmp_path)
    assert cli.main(["prepare", "--data", "lerobot/libero", "--output-dir", "out"]) == 0
    # The CLI hands `--data` on as a path (`lerobot\libero` on Windows); the prepare path reads
    # it back as the Hub id.
    assert vla_dataset.hub_dataset_id(seen.requests[0].data) == "lerobot/libero"


def test_prepare_refuses_llm_flags_on_a_lerobot_dataset(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(vla_prepare, "run_vla_prepare", lambda req, events: pytest.fail("ran"))
    code = cli.main(
        [
            "prepare",
            "--data",
            str(_dataset(tmp_path)),
            "--output-dir",
            str(tmp_path / "out"),
            "--context-length",
            "512",
        ]
    )
    assert code == EXIT_CODES[Status.ERROR]
    assert "--context-length" in capsys.readouterr().err


def test_tune_on_a_vla_split_takes_the_vla_path(tmp_path: Path, monkeypatch) -> None:
    seen = _Captured()
    monkeypatch.setattr(vla_tune, "run_vla_tune", lambda req, events: seen.result(req))
    monkeypatch.setattr(vla_tune, "write_report", lambda result: tmp_path / "tune.json")
    monkeypatch.setattr(vla_tune, "summarise", lambda result: ["ok"])
    code = cli.main(
        [
            "tune",
            "--model",
            "lerobot/smolvla_base",
            "--data",
            str(_split(tmp_path)),
            "--output-dir",
            str(tmp_path / "t"),
            "--method",
            "lora",
            "--batch-size",
            "8",
        ]
    )
    assert code == 0
    (request,) = seen.requests
    assert isinstance(request, vla_tune.VlaTuneRequest)
    assert (request.method, request.batch_size) == ("lora", 8)
    assert request.timeout_s == vla_tune.DEFAULT_TIMEOUT_S


def test_tune_refuses_llm_flags_on_a_vla_split(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(vla_tune, "run_vla_tune", lambda req, events: pytest.fail("ran"))
    code = cli.main(
        [
            "tune",
            "--model",
            "lerobot/smolvla_base",
            "--data",
            str(_split(tmp_path)),
            "--output-dir",
            str(tmp_path / "t"),
            "--max-seq-length",
            "256",
        ]
    )
    assert code == EXIT_CODES[Status.ERROR]
    assert "--max-seq-length" in capsys.readouterr().err


def test_convert_onnx_of_a_vla_policy_takes_the_vla_path(tmp_path: Path, monkeypatch) -> None:
    seen = _Captured()
    monkeypatch.setattr(vla_convert, "run_vla_onnx_export", lambda req, events: seen.result(req))
    monkeypatch.setattr(vla_convert, "summarise", lambda result: ["ok"])
    policy = _policy(tmp_path)
    code = cli.main(
        [
            "convert",
            "onnx",
            "--model",
            str(policy),
            "--output-dir",
            str(tmp_path / "c"),
            "--recipe",
            "fp32",
            "--recipe",
            "int8",
        ]
    )
    assert code == 0
    (request,) = seen.requests
    assert isinstance(request, vla_convert.VlaOnnxExportRequest)
    assert request.recipes == ("fp32", "int8")
    assert request.timeout_s == vla_convert.DEFAULT_TIMEOUT_S


def test_convert_onnx_of_a_vla_policy_refuses_llm_flags(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(vla_convert, "run_vla_onnx_export", lambda req, events: pytest.fail("ran"))
    code = cli.main(
        [
            "convert",
            "onnx",
            "--model",
            str(_policy(tmp_path)),
            "--output-dir",
            str(tmp_path / "c"),
            "--recipe",
            "fp32",
            "--base-model",
            "x/y",
        ]
    )
    assert code == EXIT_CODES[Status.ERROR]
    assert "--base-model" in capsys.readouterr().err


def _onnx_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "onnx" / "fp32"
    folder.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"x")
    (folder / "convert.json").write_text(json.dumps({"direction": "vla"}))
    return folder


def _verify(
    tmp_path: Path, model: Path, reference: Path, scorer: str | None
) -> verify.VerifyResult:
    request = verify.VerifyRequest(
        model=model, reference=str(reference), data=_split(tmp_path), scorer=scorer
    )
    return verify.run_verify(request)


def test_verify_refuses_a_text_scorer_on_a_vla_pair(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(vla_verify, "run_vla_verify", lambda req, events: pytest.fail("ran"))
    result = _verify(tmp_path, _onnx_folder(tmp_path), _policy(tmp_path), "tool-call")
    assert result.status is Status.FAILED_HARNESS
    assert "drop --scorer" in json.dumps(result.manifest)
    assert result.manifest["scorer"] == {"name": "tool-call", "chosen_by": verify.BY_FLAG}


@pytest.mark.parametrize("scorer", ["action", None])
def test_verify_refuses_the_action_scorer_without_a_vla_pair(
    tmp_path: Path, monkeypatch, scorer: str | None
) -> None:
    monkeypatch.setattr(vla_verify, "run_vla_verify", lambda req, events: pytest.fail("ran"))
    model = tmp_path / "plain"
    model.mkdir()
    result = _verify(tmp_path, model, _policy(tmp_path), scorer)
    assert result.status is Status.FAILED_HARNESS
    detail = json.dumps(result.manifest)
    assert "it is not" in detail
    if scorer is None:
        # Nobody passed a flag: the refusal must not name one.
        assert "--scorer" not in detail
        assert result.manifest["scorer"] == {
            "name": None,
            "chosen_by": verify.VLA_NOT_CHOSEN,
        }
    else:
        assert result.manifest["scorer"] == {"name": "action", "chosen_by": verify.BY_FLAG}


def test_a_text_scorer_on_a_half_vla_pair_says_what_the_pair_needs(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(vla_verify, "run_vla_verify", lambda req, events: pytest.fail("ran"))
    model = tmp_path / "plain"
    model.mkdir()
    result = _verify(tmp_path, model, _policy(tmp_path), "exact-text")
    assert result.status is Status.FAILED_HARNESS
    detail = json.dumps(result.manifest)
    # Not "are a VLA export and policy": only the reference is a policy here.
    assert "are a VLA export and policy" not in detail
    assert "--scorer exact-text was asked" in detail and "it is not" in detail


def test_verify_hands_a_vla_pair_to_vla_verify(tmp_path: Path, monkeypatch) -> None:
    seen: list[vla_verify.VlaVerifyRequest] = []

    def fake(request: vla_verify.VlaVerifyRequest, events: Any) -> Any:
        seen.append(request)
        return SimpleNamespace(status=Status.INCONCLUSIVE, manifest={"status": "inconclusive"})

    monkeypatch.setattr(vla_verify, "run_vla_verify", fake)
    folder = _onnx_folder(tmp_path)
    policy = _policy(tmp_path)
    result = _verify(tmp_path, folder, policy, "action")
    assert result.status is Status.INCONCLUSIVE
    (request,) = seen
    assert (request.model, request.reference) == (folder, policy)
    assert request.not_applicable == ()
    assert request.threads is None  # not given: vla_verify uses every CPU


@pytest.mark.parametrize(
    ("scorer", "chosen_by"), [(None, verify.BY_POLICY), ("action", verify.BY_FLAG)]
)
def test_a_vla_pair_is_scored_by_action_and_says_how_it_was_chosen(
    tmp_path: Path, monkeypatch, scorer: str | None, chosen_by: str
) -> None:
    def fake(request: vla_verify.VlaVerifyRequest, events: Any) -> Any:
        manifest = {"status": "inconclusive", "scorer": {"name": "action", "means": "m"}}
        return SimpleNamespace(status=Status.INCONCLUSIVE, manifest=manifest)

    monkeypatch.setattr(vla_verify, "run_vla_verify", fake)
    request = verify.VerifyRequest(
        model=_onnx_folder(tmp_path),
        reference=str(_policy(tmp_path)),
        data=_split(tmp_path),
        scorer=scorer,
    )
    result = verify.run_verify(request)
    assert result.manifest["scorer"] == {"name": "action", "means": "m", "chosen_by": chosen_by}
