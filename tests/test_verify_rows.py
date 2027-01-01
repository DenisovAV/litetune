"""`verify --dump-rows` (litetune#135): every scored row, in a file of its own.

The rows carry the user's prompts, so the other half of each test is where
they must not go: the manifest, `--json` on stdout, and the summary, which
gets one line pointing at the file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from conftest import FakeBackend, call_text, correct_texts, labelled_rows

from litetune import verify_rows
from litetune.verify import BackendPair, Status, VerifyRequest, run_verify


def text_rows(n: int) -> list[dict]:
    return [{"prompt": f"classify {i}", "target": f"label_{i % 5}"} for i in range(n)]


def _request(write_split, rows, dump: Path | None, **kwargs) -> VerifyRequest:
    data = write_split(rows)
    return VerifyRequest(
        model=data.parent / "model.litertlm",
        reference="org/reference",
        data=data,
        dump_rows=dump,
        **kwargs,
    )


def _run(write_split, rows, candidate, reference, dump: Path | None, **kwargs):
    request = _request(write_split, rows, dump, **kwargs)
    return run_verify(request, backends=BackendPair(candidate=candidate, reference=reference))


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()]


def _exact_text_run(write_split, tmp_path, dump: Path):
    rows = text_rows(20)
    candidate_texts = [r["target"] for r in rows]
    # Rows 3 and 7 wrong on the candidate; row 7 wrong on the reference too.
    candidate_texts[3] = "label_9"
    candidate_texts[7] = "label_8"
    reference_texts = [r["target"] + "<eos>" for r in rows]
    reference_texts[7] = "label_8<eos>"
    result = _run(
        write_split,
        rows,
        FakeBackend(texts=candidate_texts),
        FakeBackend(model="org/reference", texts=reference_texts),
        dump,
        scorer="exact-text",
    )
    return rows, result


# -- what a line holds ---------------------------------------------------------


def test_exact_text_rows_name_each_sides_answer_and_verdict(write_split, tmp_path):
    dump = tmp_path / "rows.jsonl"
    rows, result = _exact_text_run(write_split, tmp_path, dump)

    lines = _lines(dump)
    assert [line["index"] for line in lines] == list(range(20))
    assert [line["prompt"] for line in lines] == [r["prompt"] for r in rows]
    assert [line["target"] for line in lines] == [r["target"] for r in rows]
    assert lines[3] == {
        "index": 3,
        "prompt": "classify 3",
        "target": "label_3",
        "candidate": {"text": "label_9", "correct": False},
        "reference": {"text": "label_3<eos>", "correct": True},
        "same_answer": False,
        "same_verdict": False,
        "candidate_wrong": True,
    }
    # Both wrong, the same way: the sides agree on the answer and the verdict.
    assert lines[7]["same_answer"] is True
    assert lines[7]["same_verdict"] is True
    assert lines[7]["candidate_wrong"] is True
    assert lines[0]["candidate_wrong"] is False
    assert lines[0]["same_answer"] is True
    assert [line["index"] for line in lines if line["candidate_wrong"]] == [3, 7]
    # The file and the scores are one reading: the count of wrong rows is the
    # manifest's exact match.
    exact = result.manifest["quality"]["candidate"]["exact_match"]
    assert exact["value"] == pytest.approx(18 / 20)


def test_tool_call_rows_carry_the_call_each_side_was_read_as(write_split, tmp_path):
    rows = labelled_rows(10)
    candidate_texts = correct_texts(rows)
    candidate_texts[2] = call_text("change_background_color", color="wrong")
    candidate_texts[5] = call_text("set_alarm", color="c5")
    candidate_texts[6] = "I cannot do that"
    dump = tmp_path / "rows.jsonl"

    result = _run(
        write_split,
        rows,
        FakeBackend(texts=candidate_texts),
        FakeBackend(model="org/reference", texts=correct_texts(rows)),
        dump,
    )

    assert result.status is not Status.ERROR
    lines = _lines(dump)
    assert lines[2]["target"] == {"name": "change_background_color", "args": {"color": "c2"}}
    assert lines[2]["candidate"]["call"] == {
        "name": "change_background_color",
        "args": {"color": "wrong"},
    }
    assert lines[2]["candidate"]["name_correct"] is True
    assert lines[2]["candidate"]["correct"] is False
    assert lines[5]["candidate"]["name_correct"] is False
    assert lines[6]["candidate"]["call"] is None
    assert lines[6]["candidate"]["text"] == "I cannot do that"
    assert lines[0]["reference"]["call"] == lines[0]["target"]
    assert lines[0]["reference"]["correct"] is True
    assert [line["index"] for line in lines if line["candidate_wrong"]] == [2, 5, 6]


def test_reasoning_removed_before_scoring_is_shown_beside_the_text(write_split, tmp_path):
    rows = text_rows(10)
    candidate_texts = [f"<think>hmm</think>{r['target']}" for r in rows]
    dump = tmp_path / "rows.jsonl"

    _run(
        write_split,
        rows,
        FakeBackend(texts=candidate_texts),
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    line = _lines(dump)[0]
    first = line["candidate"]
    assert first["text"] == "<think>hmm</think>label_0"
    assert first["scored_text"] == "label_0"
    assert first["correct"] is True
    # Compared as scored: the reasoning is not part of the answer.
    assert line["same_answer"] is True


def test_unlabelled_rows_are_not_written(write_split, tmp_path):
    rows = text_rows(10)
    rows[4] = {"prompt": "no answer here"}
    dump = tmp_path / "rows.jsonl"

    _run(
        write_split,
        rows,
        FakeBackend(texts=[r.get("target", "x") for r in rows]),
        FakeBackend(model="org/reference", texts=[r.get("target", "x") for r in rows]),
        dump,
        scorer="exact-text",
    )

    assert [line["index"] for line in _lines(dump)] == [0, 1, 2, 3, 5, 6, 7, 8, 9]


def test_a_row_with_a_picture_names_it_as_the_split_does(tmp_path):
    from litetune.evaluate import Example
    from litetune.llm_images import ImageRef
    from litetune.metrics import score_exact_text

    picture = ImageRef(relative="images/0.png", sha256="ab" * 32, file=tmp_path / "0.png")
    examples = [Example(index=0, prompt="what is this", target="cat", image=picture)]
    metrics = score_exact_text(["cat"], ["cat"])

    (row,) = verify_rows.text_rows(examples, ["cat"], ["cat"], ["dog"], ["dog"], metrics, metrics)

    assert (row["image"], row["image_sha256"]) == ("images/0.png", "ab" * 32)
    assert str(tmp_path) not in json.dumps(row)


# -- the manifest records the file, never a row ----------------------------------


def test_the_manifest_records_the_path_the_digest_and_the_counts(write_split, tmp_path):
    dump = tmp_path / "rows.jsonl"
    rows, result = _exact_text_run(write_split, tmp_path, dump)

    block = result.manifest["rows_file"]
    data = dump.read_bytes()
    assert block == {
        "written": True,
        "path": str(dump.absolute()),
        "schema": verify_rows.ROWS_SCHEMA,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "rows": 20,
        "candidate_scored": 20,
        "candidate_wrong": 2,
        "reference_wrong": 1,
    }
    shown = json.dumps(result.manifest)
    assert not [r["prompt"] for r in rows if r["prompt"] in shown]


def test_without_the_flag_nothing_is_written_and_the_manifest_has_no_rows_entry(
    write_split, tmp_path
):
    rows = text_rows(10)
    result = _run(
        write_split,
        rows,
        FakeBackend(texts=[r["target"] for r in rows]),
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        None,
        scorer="exact-text",
    )
    assert "rows_file" not in result.manifest
    assert [p.name for p in tmp_path.iterdir()] == ["heldout.jsonl"]


def test_a_run_that_ends_at_liveness_writes_the_rows_it_ran_unscored(write_split, tmp_path):
    # Which rows came back empty is what a reader needs to find why; the manifest names only
    # the count. The reference never ran, so nothing is scored and its side is null.
    rows = text_rows(10)
    texts = [r["target"] for r in rows]
    # Row 7 is empty after decoding: a turn terminator and nothing else.
    texts[3], texts[7] = "", "<end_of_turn>"
    dump = tmp_path / "rows.jsonl"
    result = _run(
        write_split,
        rows,
        FakeBackend(texts=texts),
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    assert result.status is Status.FAILED_SMOKE
    lines = _lines(dump)
    assert [line["index"] for line in lines] == list(range(10))
    assert [i for i, line in enumerate(lines) if line["candidate"]["empty"]] == [3, 7]
    assert [line["candidate"]["text"] for line in lines] == texts
    assert all(line["reference"] is None and line["candidate_wrong"] is None for line in lines)
    block = result.manifest["rows_file"]
    assert block["written"] is True
    assert (block["rows"], block["candidate_scored"], block["candidate_wrong"]) == (10, 0, 0)
    assert block["unscored"] is True
    assert "none scored" in verify_rows.pointer(block)


def test_a_scored_run_with_no_scorable_row_is_not_said_to_have_ended_before_the_reference():
    # Scored, every row unscorable: the reference ran, and the line does not say it did not.
    block = {
        "written": True,
        "path": "rows.jsonl",
        "rows": 5,
        "candidate_scored": 0,
        "candidate_wrong": 0,
    }
    line = verify_rows.pointer(block)
    assert line is not None and "none scored" not in line
    assert "0 of 0 candidate answers wrong" in line


# -- never over a file, never half a file ------------------------------------------


def test_an_existing_path_is_refused_before_anything_runs(write_split, tmp_path):
    rows = text_rows(10)
    dump = tmp_path / "rows.jsonl"
    dump.write_text("mine\n", encoding="utf-8")
    candidate = FakeBackend(texts=[r["target"] for r in rows])

    result = _run(
        write_split,
        rows,
        candidate,
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    assert result.status is Status.FAILED_HARNESS
    assert candidate.prompts_seen == []
    assert dump.read_text(encoding="utf-8") == "mine\n"
    (failed,) = [c for c in result.manifest["checks"] if c["outcome"] == "failed"]
    assert f"{dump} already exists" in failed["detail"]
    assert result.manifest["rows_file"]["written"] is False
    assert "already exists" in result.manifest["rows_file"]["reason"]


def test_a_dangling_link_at_the_path_is_refused_before_anything_runs(write_split, tmp_path):
    rows = text_rows(10)
    dump = tmp_path / "rows.jsonl"
    dump.symlink_to(tmp_path / "nowhere.jsonl")
    candidate = FakeBackend(texts=[r["target"] for r in rows])

    result = _run(
        write_split,
        rows,
        candidate,
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    assert result.status is Status.FAILED_HARNESS
    assert candidate.prompts_seen == []
    assert dump.is_symlink() and not (tmp_path / "nowhere.jsonl").exists()
    assert "already exists" in result.manifest["rows_file"]["reason"]


def test_a_directory_that_is_not_there_is_refused_before_anything_runs(write_split, tmp_path):
    rows = text_rows(10)
    candidate = FakeBackend(texts=[r["target"] for r in rows])

    result = _run(
        write_split,
        rows,
        candidate,
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        tmp_path / "missing" / "rows.jsonl",
        scorer="exact-text",
    )

    assert result.status is Status.FAILED_HARNESS
    assert candidate.prompts_seen == []
    assert not (tmp_path / "missing").exists()


def test_a_file_that_appears_during_the_run_is_not_written_over(write_split, tmp_path, caplog):
    rows = text_rows(10)
    dump = tmp_path / "rows.jsonl"

    class Racing(FakeBackend):
        def generate(self, prompts, events=None):
            dump.write_text("someone else's\n", encoding="utf-8")
            return super().generate(prompts, events)

    result = _run(
        write_split,
        rows,
        Racing(texts=[r["target"] for r in rows]),
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    # The verdict is the measurement's; the file is named as not written.
    assert result.status is Status.PASSED
    assert dump.read_text(encoding="utf-8") == "someone else's\n"
    block = result.manifest["rows_file"]
    assert block["written"] is False
    assert "appeared while verify ran" in block["reason"]
    (said,) = [text for text in result.manifest["limitations"] if "--dump-rows" in text]
    # Named once, by the reason, and logged once.
    assert said.count(str(dump)) == 1
    errors = [r for r in caplog.records if r.levelname == "ERROR" and "rows file" in r.message]
    assert len(errors) == 1 and errors[0].exc_info is not None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["heldout.jsonl", "rows.jsonl"]


def test_a_fault_assembling_the_rows_keeps_the_verdict(write_split, tmp_path, monkeypatch):
    rows = text_rows(10)
    dump = tmp_path / "rows.jsonl"

    def broken(*args, **kwargs):
        raise KeyError("candidate")

    monkeypatch.setattr(verify_rows, "text_rows", broken)
    result = _run(
        write_split,
        rows,
        FakeBackend(texts=[r["target"] for r in rows]),
        FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
        dump,
        scorer="exact-text",
    )

    assert result.status is Status.PASSED
    assert not dump.exists()
    assert result.manifest["rows_file"]["written"] is False
    assert "KeyError" in result.manifest["rows_file"]["reason"]


def test_a_filesystem_without_hard_links_is_named_and_leaves_nothing(tmp_path, monkeypatch):
    dump = tmp_path / "rows.jsonl"

    def no_links(src, dst):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    with pytest.raises(verify_rows.RowsError, match="could not hard-link") as raised:
        verify_rows.write_rows(dump, [{"index": 0, "candidate_wrong": False}])

    assert "a filesystem without hard links refuses it" in str(raised.value)
    assert list(tmp_path.iterdir()) == []


def test_a_temporary_that_cannot_be_removed_does_not_undo_a_published_file(
    tmp_path, monkeypatch, caplog
):
    dump = tmp_path / "rows.jsonl"
    real_unlink = Path.unlink

    def stuck(self, missing_ok=False):
        if self.name.startswith(".litetune-rows-"):
            raise PermissionError(13, "Permission denied")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)
    block = verify_rows.write_rows(dump, [{"index": 0, "candidate_wrong": True}])

    assert block["written"] is True
    assert dump.read_bytes() == verify_rows.encode([{"index": 0, "candidate_wrong": True}])
    assert any("could not remove the temporary file" in r.message for r in caplog.records)


def test_a_number_too_large_for_json_is_written_as_a_string():
    # A generated call reads `1e999` and a 5,000-digit integer as `inf`.
    from litetune.metrics import parse_call

    call = parse_call("call:f{x:1e999,y:-1e999,z:1" + "0" * 5000 + "}")
    assert call is not None
    rows = [{"index": 0, "call": call.as_dict(), "nested": [{"v": float("nan")}]}]

    line = verify_rows.encode(rows).decode("ascii")

    # Strict JSON, as `jq` reads it: no `Infinity` or `NaN` literal.
    def refuse(token: str) -> None:
        raise ValueError(token)

    row = json.loads(line, parse_constant=refuse)
    assert row["call"]["args"] == {"x": "inf", "y": "-inf", "z": "inf"}
    assert row["nested"] == [{"v": "nan"}]


def test_the_file_appears_whole_under_its_name_and_hashes_to_what_is_recorded(tmp_path):
    dump = tmp_path / "rows.jsonl"
    rows = [{"index": 0, "prompt": "é \udcff", "candidate_wrong": True}]

    block = verify_rows.write_rows(dump, rows)

    assert dump.read_bytes() == verify_rows.encode(rows)
    assert block["sha256"] == hashlib.sha256(dump.read_bytes()).hexdigest()
    # An undecodable byte in a generation is written as its escape.
    assert json.loads(dump.read_text(encoding="ascii")) == rows[0]
    assert [p.name for p in tmp_path.iterdir()] == ["rows.jsonl"]


# -- the command line ---------------------------------------------------------------


def _cli(monkeypatch, write_split, tmp_path, extra: list[str]) -> tuple[int, list[dict]]:
    import litetune.cli as cli

    rows, candidate_texts = text_rows(20), [r["target"] for r in text_rows(20)]
    candidate_texts[3] = "label_9"
    data = write_split(rows)
    pair = BackendPair(
        candidate=FakeBackend(texts=candidate_texts),
        reference=FakeBackend(model="org/reference", texts=[r["target"] for r in rows]),
    )
    real = cli.run_verify
    monkeypatch.setattr(
        cli, "run_verify", lambda request, events=None: real(request, events, backends=pair)
    )
    code = cli.main(
        [
            "verify",
            "--model",
            str(tmp_path / "model.litertlm"),
            "--reference",
            "org/reference",
            "--data",
            str(data),
            "--scorer",
            "exact-text",
            "--dump-rows",
            str(tmp_path / "wrong.jsonl"),
            *extra,
        ]
    )
    return code, rows


def test_json_on_stdout_is_the_manifest_alone(monkeypatch, write_split, tmp_path, capsys):
    code, rows = _cli(monkeypatch, write_split, tmp_path, ["--json"])

    out = capsys.readouterr().out
    manifest = json.loads(out)
    assert code == 0
    assert manifest["rows_file"]["path"] == str((tmp_path / "wrong.jsonl").absolute())
    assert manifest["rows_file"]["candidate_wrong"] == 1
    assert not [r["prompt"] for r in rows if r["prompt"] in out]


def test_the_summary_points_at_the_file_in_one_line(monkeypatch, write_split, tmp_path, capsys):
    code, rows = _cli(monkeypatch, write_split, tmp_path, [])

    captured = capsys.readouterr()
    pointer = [line for line in captured.out.splitlines() if "rows" in line and "wrong" in line]
    assert pointer == [
        f"  rows: 1 of 20 candidate answers wrong; rows in {(tmp_path / 'wrong.jsonl').absolute()}"
    ]
    shown = captured.out + captured.err
    assert not [r["prompt"] for r in rows if r["prompt"] in shown]


def test_the_flag_reaches_the_request(monkeypatch):
    import litetune.cli as cli

    seen = {}

    def capture(request, **kwargs):
        seen["request"] = request
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_verify", capture)
    args = cli.build_parser().parse_args(
        ["verify", "--model", "m", "--reference", "r", "--data", "d", "--dump-rows", "w.jsonl"]
    )
    with pytest.raises(SystemExit):
        cli._verify(args)
    assert seen["request"].dump_rows == Path("w.jsonl")
