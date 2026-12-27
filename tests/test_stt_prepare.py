"""`prepare` on speech rows (`stt_prepare`): what each row may hold, the split, and the records.

Rows are written by hand here, one dict per line, so each test says exactly what the file holds;
the clips come from `test_stt.write_wav`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_stt import RATE, write_rows, write_wav

from litetune import images, stt_prepare
from litetune.checks import Outcome
from litetune.cli import build_parser
from litetune.owned import OwnedFolder

WHISPER = "openai/whisper-tiny"


def _clip(tmp_path: Path, i: int, samples: int | None = None) -> str:
    return str(write_wav(tmp_path / "clips" / f"c{i}.wav", samples or RATE + i, value=i))


def _rows_file(tmp_path: Path, rows: list[Any]) -> Path:
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return data


def _speech(
    tmp_path: Path, n: int, samples: int | None = None, **extra: Any
) -> list[dict[str, Any]]:
    return [
        {"audio": _clip(tmp_path, i, samples), "completion": f"habari {i}", **extra}
        for i in range(n)
    ]


def _run(tmp_path: Path, rows: list[Any], **kw: Any) -> stt_prepare.SttPrepareResult:
    request = stt_prepare.SttPrepareRequest(
        data=_rows_file(tmp_path, rows), output_dir=tmp_path / "prep", base_model=WHISPER, **kw
    )
    return stt_prepare.run_stt_prepare(request)


def _report(tmp_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((tmp_path / "prep" / "prepare.json").read_text())
    return report


def _split(tmp_path: Path) -> dict[str, Any]:
    split: dict[str, Any] = json.loads((tmp_path / "prep" / "split.json").read_text())
    return split


def _failed(result: stt_prepare.SttPrepareResult) -> list[tuple[str, str]]:
    return [(c.name, c.detail) for c in result.checks.checks if c.outcome is not Outcome.PASSED]


# --- what a row may hold ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "said"),
    [
        ("[1, 2]", "a row is a JSON object"),
        ("{not json", "not JSON"),
        ('{"audio": 5, "completion": "x"}', "'audio' must be the path of a WAV file"),
        ('{"audio": "", "completion": "x"}', "'audio' must be the path of a WAV file"),
        ('{"completion": "x"}', "'audio' must be the path of a WAV file"),
        ('{"audio": "a.wav", "completion": "   "}', "'completion' must be the clip's transcript"),
        ('{"audio": "a.wav", "completion": 5}', "'completion' must be the clip's transcript"),
        ('{"audio": "a.wav", "completion": "x", "group": 5}', "'group' must be a string"),
        ('{"audio": "a.wav", "completion": "x", "id": [1]}', "'id' must be a string or an integer"),
        ('{"audio": "a.wav", "completion": "x", "speaker": "a"}', "unknown keys ['speaker']"),
        ('{"audio": "a.wav", "completion": "x", "prompt": "p"}', "a Whisper is given a clip alone"),
    ],
)
def test_a_row_that_is_not_a_speech_row_is_refused_by_its_line(tmp_path, row, said):
    good = json.dumps({"audio": _clip(tmp_path, 0), "completion": "habari"})
    data = tmp_path / "rows.jsonl"
    data.write_text(f"{good}\n\n{row}\n", encoding="utf-8")
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(data=data, output_dir=tmp_path / "prep", base_model=WHISPER)
    )
    [(name, detail)] = _failed(result)
    assert result.outcome is Outcome.FAILED
    assert name == stt_prepare.ROWS_CHECK
    assert detail.startswith(f"{data}:3: ") and said in detail
    assert not (tmp_path / "prep" / "split.json").exists()


def test_data_that_cannot_be_read_is_could_not_check_naming_it(tmp_path):
    missing = tmp_path / "nowhere.jsonl"
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=missing, output_dir=tmp_path / "prep", base_model=WHISPER
        )
    )
    [(name, detail)] = _failed(result)
    assert result.outcome is Outcome.UNCHECKED
    assert name == stt_prepare.REQUEST_CHECK and str(missing) in detail


def test_a_relative_clip_path_is_read_beside_the_data_file(tmp_path, monkeypatch):
    rows = [{"audio": f"clips/c{i}.wav", "completion": f"habari {i}"} for i in range(4)]
    for i in range(4):
        _clip(tmp_path, i)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = _run(tmp_path, rows, heldout_size=1, min_heldout_examples=1)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert result.train + result.heldout == 4


def test_a_file_that_is_not_a_wav_is_named_with_the_ffmpeg_hint(tmp_path):
    rows = _speech(tmp_path, 3)
    Path(rows[1]["audio"]).write_bytes(b"not a wav at all, just bytes")
    result = _run(tmp_path, rows)
    [(name, detail)] = _failed(result)
    assert name == stt_prepare.CLIPS_CHECK
    assert "c1.wav: it is not a PCM WAV file" in detail and "ffmpeg" in detail


@pytest.mark.parametrize("bad", [5, 6, 7])
def test_bad_clips_are_named_five_at_most_and_the_rest_counted(tmp_path, bad):
    rows = _speech(tmp_path, 8)
    for row in rows[:bad]:
        write_wav(Path(row["audio"]), 3000, rate=8000)
    [(name, detail)] = _failed(_run(tmp_path, rows))
    assert name == stt_prepare.CLIPS_CHECK
    assert detail.startswith(f"{bad} clip(s) are not")
    assert detail.count("at 8000 Hz") == min(bad, 5)
    assert ("more" in detail) == (bad > 5)
    if bad > 5:
        assert f"; and {bad - 5} more" in detail


def test_a_clip_that_changes_while_it_is_copied_is_refused(tmp_path, monkeypatch):
    rows = _speech(tmp_path, 3)
    real = images.copy_checked

    def rewritten_first(source: Path, dest: Path, sha256: str) -> None:
        write_wav(source, 2000, value=99)
        real(source, dest, sha256)

    monkeypatch.setattr(stt_prepare, "copy_checked", rewritten_first)
    result = _run(tmp_path, rows)
    [(name, detail)] = _failed(result)
    assert name == stt_prepare.CLIPS_CHECK and "changed after it was checked" in detail
    assert result.split_path is None
    assert not (tmp_path / "prep" / "split.json").exists()


def test_a_split_that_cannot_be_installed_is_could_not_check(tmp_path, monkeypatch):
    real = OwnedFolder.install

    def refuse_split(self: OwnedFolder, relatives: Any) -> list[str]:
        relatives = list(relatives)
        if stt_prepare.SPLIT_NAME in relatives:
            raise OSError("disk full")
        return real(self, relatives)

    monkeypatch.setattr(OwnedFolder, "install", refuse_split)
    result = _run(tmp_path, _speech(tmp_path, 4))
    [(name, detail)] = _failed(result)
    assert result.outcome is Outcome.UNCHECKED
    assert name == stt_prepare.SPLIT_CHECK and "could not install the split: disk full" in detail
    assert result.split_path is None and _report(tmp_path)["split_written"] is False


# --- the split ----------------------------------------------------------------------------------


def test_one_row_is_refused_as_too_few_to_split(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 1))
    [(name, detail)] = _failed(result)
    assert name == stt_prepare.ROWS_CHECK and "holds 1 speech row(s); a split needs two" in detail


def test_two_clips_split_one_and_one(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 2), heldout_size=1, min_heldout_examples=1)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    assert (result.train, result.heldout) == (1, 1)


def test_rows_all_in_one_group_are_refused_as_nothing_to_hold_out(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 4, group="one"))
    [(name, detail)] = _failed(result)
    assert name == stt_prepare.SPLIT_CHECK and "nothing can be held out" in detail
    assert not (tmp_path / "prep" / "split.json").exists()


def test_the_held_out_side_takes_groups_until_it_is_full(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 3), heldout_size=2, min_heldout_examples=1)
    assert (result.train, result.heldout) == (1, 2)


def test_a_held_out_size_of_every_row_still_leaves_one_group_to_train_on(tmp_path):
    rows = _speech(tmp_path, 4)
    rows[0]["group"] = "small"
    for row in rows[1:]:
        row["group"] = "big"
    sides = set()
    for seed in range(8):
        result = _run(tmp_path, rows, seed=seed, heldout_size=4, min_heldout_examples=1)
        sides.add((result.train, result.heldout))
    # whichever group the seed puts first is held out, and the other is left to train on
    assert sides == {(3, 1), (1, 3)}


@pytest.mark.parametrize(("minimum", "passes"), [(3, True), (4, False)])
def test_a_held_out_side_below_the_minimum_fails_and_at_it_passes(tmp_path, minimum, passes):
    result = _run(tmp_path, _speech(tmp_path, 10), heldout_size=3, min_heldout_examples=minimum)
    assert result.heldout == 3
    assert (result.outcome is Outcome.PASSED) is passes
    if not passes:
        [(name, _)] = _failed(result)
        assert name == stt_prepare.HELDOUT_CHECK


def test_the_default_seed_is_the_clis(tmp_path):
    data = _rows_file(tmp_path, _speech(tmp_path, 4))
    request = stt_prepare.SttPrepareRequest(
        data=data, output_dir=tmp_path / "p", base_model=WHISPER
    )
    args = build_parser().parse_args(
        ["prepare", "--data", str(data), "--base-model", WHISPER, "--output-dir", "p"]
    )
    assert request.seed == args.seed


# --- what the split and the report record --------------------------------------------------------


def test_split_rows_carry_their_line_language_group_and_source_id(tmp_path):
    rows = _speech(tmp_path, 4)
    rows[0].update(language="sw", group="a", id=7)
    rows[1].update(id="x1")
    result = _run(tmp_path, rows, heldout_size=1, min_heldout_examples=1)
    assert result.outcome is Outcome.PASSED, result.as_dict()
    split = _split(tmp_path)
    by_id = {r["id"]: r for r in (*split["train"], *split["heldout"])}
    assert sorted(by_id) == [f"row-{n:06d}" for n in range(1, 5)]
    first, second, third = by_id["row-000001"], by_id["row-000002"], by_id["row-000003"]
    assert (first["language"], first["group"], first["source_id"]) == ("sw", "a", "7")
    assert second["source_id"] == "x1" and "language" not in second and "group" not in second
    assert not {"language", "group", "source_id"} & set(third)


def test_the_report_records_the_request_counts_seconds_and_languages(tmp_path):
    rows = _speech(tmp_path, 4, samples=19680)
    for row in rows[:3]:
        row["language"] = "sw"
    result = _run(tmp_path, rows, heldout_size=1, min_heldout_examples=1)
    report = _report(tmp_path)
    assert report["schema"] == stt_prepare.SCHEMA and report["outcome"] == "passed"
    assert report["request"]["data"] == str(tmp_path / "rows.jsonl")
    assert report["request"]["base_model"] == WHISPER
    assert report["split_path"] == str(tmp_path / "prep" / "split.json")
    assert report["split_written"] is True
    assert report["rows"] == {"train": result.train, "heldout": result.heldout}
    assert report["languages"] == {"sw": 3, "unset": 1}
    assert any(n.startswith("1 row(s) give no 'language'") for n in report["limitations"])
    # every clip 1.23 s: three train on 3.69 s, one held out on 1.23 s, to a tenth of a second
    assert report["audio_seconds"] == {"train": 3.7, "heldout": 1.2}


def test_a_refused_run_reports_no_split_and_no_rows(tmp_path):
    _run(tmp_path, _speech(tmp_path, 1))
    report = _report(tmp_path)
    assert report["outcome"] == "failed"
    assert report["split_path"] is None and report["split_written"] is False
    assert report["rows"] == {"train": 0, "heldout": 0}


def test_the_split_check_says_groups_are_held_out_whole(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 4), heldout_size=1, min_heldout_examples=1)
    [check] = [c for c in result.checks.checks if c.name == stt_prepare.SPLIT_CHECK]
    assert check.observed == {"train": 3, "heldout": 1, "groups_held_out_whole": True}


def test_a_run_without_an_event_stream_prints_nothing(tmp_path, capsys):
    _run(tmp_path, _speech(tmp_path, 3))
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


# --- the summary ---------------------------------------------------------------------------------


def test_the_summary_of_a_split_names_its_sides_and_path(tmp_path):
    data = write_rows(tmp_path, 10)
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(
            data=data,
            output_dir=tmp_path / "prep",
            base_model=WHISPER,
            heldout_size=3,
            min_heldout_examples=1,
        )
    )
    lines = stt_prepare.summarise(result)
    assert lines[0] == "outcome: passed"
    assert lines[1].startswith(f"  {result.train} training and {result.heldout} held-out clips")
    assert lines[2] == f"  {tmp_path / 'prep' / 'split.json'}"
    assert len(lines) == 3


def test_the_summary_of_a_refusal_names_the_failed_check_and_no_split(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 1))
    lines = stt_prepare.summarise(result)
    assert lines[0] == "outcome: failed"
    assert len(lines) == 2
    assert lines[1].startswith(f"  failed: {stt_prepare.ROWS_CHECK}: ")


def test_the_summary_notes_rows_without_a_language(tmp_path):
    result = _run(tmp_path, _speech(tmp_path, 3))
    assert stt_prepare.summarise(result)[-1].startswith("  note: 3 row(s) give no 'language'")


# --- one clip, one side --------------------------------------------------------------------------


def _row(sha: str, group: str | None):
    return stt_prepare.SourceRow(
        line=1,
        source=Path("x.wav"),
        sha256=sha,
        samples=16000,
        text="t",
        language="sw",
        group=group,
        id=None,
    )


@pytest.mark.parametrize("seed", range(6))
def test_a_clip_under_two_groups_or_none_never_lands_on_both_sides(seed):
    rows = [
        _row("a", "g1"),
        _row("a", "g2"),
        _row("b", None),
        _row("b", "g3"),
        *(_row(f"c{i}", f"h{i}") for i in range(8)),
    ]
    train, held = stt_prepare.split(rows, "content", seed, 3)
    assert held, "the split held nothing out"
    for sha in ("a", "b"):
        sides = {("held" if i in held else "train") for i, r in enumerate(rows) if r.sha256 == sha}
        assert len(sides) == 1, (sha, train, held)
    # the groups the clip joined travel with it
    joined = {i for i, r in enumerate(rows) if r.group in ("g1", "g2")}
    assert joined <= set(held) or not joined & set(held)


def test_rows_with_their_own_clips_and_groups_split_as_groups_alone():
    rows = [_row(f"c{i}", f"g{i // 2}") for i in range(12)]
    train, held = stt_prepare.split(rows, "content", 0, 3)
    for g in {r.group for r in rows}:
        members = {i for i, r in enumerate(rows) if r.group == g}
        assert members <= set(held) or not members & set(held)


def test_rows_that_are_not_utf8_are_refused_not_a_traceback(tmp_path):
    data = tmp_path / "rows.jsonl"
    data.write_bytes(b'{"audio": "a.wav", "completion": "caf\xe9"}\n')
    result = stt_prepare.run_stt_prepare(
        stt_prepare.SttPrepareRequest(data=data, output_dir=tmp_path / "prep", base_model=WHISPER)
    )
    [(name, detail)] = _failed(result)
    assert name == stt_prepare.ROWS_CHECK and "is not UTF-8 text" in detail
