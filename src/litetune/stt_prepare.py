"""`prepare` for speech rows (`--base-model` a Whisper checkpoint): a held-out split of clips.

A row is `{"audio": <WAV path>, "completion": <transcript>}`, with an optional `"language"` (a
Whisper language code, `stt_dataset.LANGUAGES`) and an optional `"group"` (rows of one group are
kept on one side). Gemma 4's audio rows use the same keys with a `"prompt"`
(`llm_audio.py`); a Whisper takes no prompt, so a row that gives one is refused.

A clip is a 16 kHz mono 16-bit PCM WAV of `stt_dataset.MIN_SAMPLES`..`WINDOW_SAMPLES` samples:
the format flutter_edge_ai_speech feeds a Whisper (raw 16 kHz mono PCM, a 30 s window,
`packages/flutter_edge_ai_speech/README.md`) and the one the feature extractor assumes. It is
read by `stt_dataset.CLIP_SOURCE`'s `read_wav`, the source the stage scripts read clips with.

The split is the one text prepare makes (`prepare.split_seed`, `prepare._permutation`,
`prepare.heldout_size_for`), over groups: a row's `group`, else its clip, so one recording is
never on both sides. Written into `--output-dir`: `split.json` (both sides, every row with its
clip's path, sha256 and length), `audio/<sha256>.wav` (each clip, copied and checked), and
`prepare.json`.

Whether a transcript fits the decoder's 128 tokens is measured by `tune`, which holds the
tokenizer; prepare runs without one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import jsonfile, owned, stt_dataset
from litetune.checks import Check, CheckSet, Outcome
from litetune.events import EventStream
from litetune.images import ImageCopyError, copy_checked
from litetune.owned import NotOurs, OwnedFolder, RecordRefused
from litetune.prepare import (
    DEFAULT_HELDOUT_FRACTION,
    MIN_HELDOUT_EXAMPLES,
    _permutation,
    heldout_size_for,
    split_seed,
)

logger = logging.getLogger(__name__)

SCHEMA: Final = "litetune.stt-prepare/1"
SPLIT_NAME: Final = "split.json"
REPORT_NAME: Final = "prepare.json"
AUDIO_DIR: Final = "audio"
STAGE_FILES: Final = (SPLIT_NAME, REPORT_NAME)
OWNER_MARKER: Final = ".litetune-prepare-run"
ROW_KEYS: Final = frozenset({"audio", "completion", "language", "group", "id"})

REQUEST_CHECK: Final = "prepare stt request"
ROWS_CHECK: Final = "prepare stt rows"
CLIPS_CHECK: Final = "prepare stt clips"
SPLIT_CHECK: Final = "prepare stt split"
HELDOUT_CHECK: Final = "prepare stt heldout size"
REPORT_CHECK: Final = "prepare stt report"

_READER: dict[str, Any] = {}
exec(compile(stt_dataset.CLIP_SOURCE, "litetune stt clip source", "exec"), _READER)  # noqa: S102


@dataclass(frozen=True)
class SttPrepareRequest:
    data: Path
    output_dir: Path
    base_model: str
    seed: int = 0
    heldout_fraction: float = DEFAULT_HELDOUT_FRACTION
    heldout_size: int | None = None
    min_heldout_examples: int = MIN_HELDOUT_EXAMPLES

    def __post_init__(self) -> None:
        # The bounds and words of `vla_prepare.VlaPrepareRequest`. `not 0 < x < 1` refuses NaN
        # too, which every comparison is False against.
        if not 0.0 < self.heldout_fraction < 1.0:
            raise stt_dataset.SttError(
                f"--heldout-fraction must be between 0 and 1 exclusive, not {self.heldout_fraction}"
            )
        if self.heldout_size is not None and self.heldout_size < 1:
            raise stt_dataset.SttError(
                f"--heldout-size must be at least 1, not {self.heldout_size}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "data": str(self.data),
            "output_dir": str(self.output_dir),
            "base_model": self.base_model,
            "seed": self.seed,
            "heldout_fraction": self.heldout_fraction,
            "heldout_size": self.heldout_size,
            "min_heldout_examples": self.min_heldout_examples,
        }


@dataclass(frozen=True)
class SourceRow:
    line: int
    source: Path
    sha256: str
    samples: int
    text: str
    language: str | None
    group: str | None
    id: str | None

    def split_row(self, row_id: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": row_id,
            "audio": f"{AUDIO_DIR}/{self.sha256}.wav",
            "sha256": self.sha256,
            "samples": self.samples,
            "completion": self.text,
        }
        if self.language is not None:
            row["language"] = self.language
        if self.group is not None:
            row["group"] = self.group
        if self.id is not None:
            row["source_id"] = self.id
        return row


@dataclass
class SttPrepareResult:
    request: SttPrepareRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="prepare:stt"))
    split_path: Path | None = None
    report_path: Path | None = None
    train: int = 0
    heldout: int = 0
    seconds: dict[str, float] = field(default_factory=dict)
    languages: dict[str, int] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    folder: OwnedFolder | None = field(default=None, repr=False, compare=False)

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "direction": stt_dataset.DIRECTION,
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "split_path": str(self.split_path) if self.split_path is not None else None,
            "split_written": self.split_path is not None,
            "rows": {"train": self.train, "heldout": self.heldout},
            "audio_seconds": dict(self.seconds),
            "languages": dict(self.languages),
            "checks": self.checks.as_dict(),
            "limitations": list(self.limitations),
        }


class _Refused(Exception):
    def __init__(self, check: Check) -> None:
        super().__init__(check.detail)
        self.check = check


def _refuse(name: str, detail: str) -> _Refused:
    return _Refused(Check.failed(name, detail))


def read_clip(path: Path) -> tuple[int, str | None]:
    """(samples, refusal) of a WAV as the stage scripts read it."""
    try:
        found, declared, _, problem = _READER["read_wav"](str(path))
    except (wave.Error, EOFError) as exc:
        return 0, f"it is not a PCM WAV file ({type(exc).__name__}: {exc})"
    del found
    return declared, problem


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(data: Path) -> tuple[list[SourceRow], str]:
    """Every row of `data`, its clip checked; and the file's sha256. Raises `_Refused` naming
    the first row that is not a speech row, and every clip that cannot be read."""
    try:
        raw = data.read_bytes()
    except OSError as exc:
        raise _Refused(Check.unchecked(REQUEST_CHECK, f"--data {data}: {exc}")) from exc
    content = hashlib.sha256(raw).hexdigest()
    rows: list[SourceRow] = []
    bad_clips: list[str] = []
    try:
        source_text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _refuse(ROWS_CHECK, f"--data {data} is not UTF-8 text: {exc}") from exc
    for lineno, line in enumerate(source_text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{data}:{lineno}"
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise _refuse(ROWS_CHECK, f"{where}: not JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise _refuse(ROWS_CHECK, f"{where}: a row is a JSON object")
        if "prompt" in obj:
            raise _refuse(
                ROWS_CHECK,
                f"{where}: gives a 'prompt'; a Whisper is given a clip alone. A row is "
                '{"audio": <WAV path>, "completion": <transcript>}, with an optional '
                '"language" and "group"',
            )
        extra = sorted(set(obj) - ROW_KEYS)
        if extra:
            raise _refuse(
                ROWS_CHECK, f"{where}: unknown keys {extra}; a row takes {sorted(ROW_KEYS)}"
            )
        audio, text = obj.get("audio"), obj.get("completion")
        if not isinstance(audio, str) or not audio:
            raise _refuse(ROWS_CHECK, f"{where}: 'audio' must be the path of a WAV file")
        if not isinstance(text, str) or not text.strip():
            raise _refuse(
                ROWS_CHECK,
                f"{where}: 'completion' must be the clip's transcript, a "
                "string that is not empty",
            )
        language = obj.get("language")
        if language is not None and language not in stt_dataset.LANGUAGES:
            raise _refuse(
                ROWS_CHECK,
                f"{where}: 'language' {json.dumps(language)} is not one of Whisper's language "
                "codes (en, de, sw, ...)",
            )
        group = obj.get("group")
        if group is not None and not isinstance(group, str):
            raise _refuse(ROWS_CHECK, f"{where}: 'group' must be a string")
        row_id = obj.get("id")
        if row_id is not None and not isinstance(row_id, str | int):
            raise _refuse(ROWS_CHECK, f"{where}: 'id' must be a string or an integer")
        path = Path(audio)
        if not path.is_absolute():
            path = data.parent / path
        if not path.is_file():
            bad_clips.append(f"{where}: {audio}: no such file")
            continue
        samples, problem = read_clip(path)
        if problem is not None:
            bad_clips.append(f"{where}: {audio}: {problem}")
            continue
        rows.append(
            SourceRow(
                line=lineno,
                source=path,
                sha256=_sha256(path),
                samples=samples,
                text=text.strip(),
                language=language,
                group=group,
                id=None if row_id is None else str(row_id),
            )
        )
    if bad_clips:
        shown = "; ".join(bad_clips[:5]) + (
            f"; and {len(bad_clips) - 5} more" if len(bad_clips) > 5 else ""
        )
        raise _refuse(
            CLIPS_CHECK,
            f"{len(bad_clips)} clip(s) are not a 16 kHz mono 16-bit PCM WAV of "
            f"{stt_dataset.MIN_SAMPLES}..{stt_dataset.WINDOW_SAMPLES} samples (30 s, the window "
            f"the model is given): {shown}"
            + (
                ". The app feeds that format; to convert a clip: ffmpeg -i in.wav -ar 16000 -ac 1 "
                "-c:a pcm_s16le out.wav"
                if any("PCM" in b for b in bad_clips)
                else ""
            ),
        )
    return rows, content


def split(
    rows: Sequence[SourceRow], content: str, seed: int, heldout: int
) -> tuple[list[int], list[int]]:
    """(train, held-out) row indices: groups permuted as text prepare permutes rows, the
    held-out side taking whole groups from the front until it holds at least `heldout` rows, and
    at least one group left for training. Rows that share a `group` or a clip (the same bytes)
    are one group, so a clip listed twice under two groups, or once with a group and once
    without, never lands on both sides. Groups are numbered by their first row."""
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for r in rows:
        clip = root(f"clip:{r.sha256}")
        if r.group is not None:
            parent[root(f"group:{r.group}")] = clip
    order_of: dict[str, int] = {}
    keys = [root(f"clip:{r.sha256}") for r in rows]
    for key in keys:
        order_of.setdefault(key, len(order_of))
    members: list[list[int]] = [[] for _ in order_of]
    for i, key in enumerate(keys):
        members[order_of[key]].append(i)
    if len(members) < 2:
        return list(range(len(rows))), []
    order = _permutation(len(members), split_seed(content, seed))
    held: set[int] = set()
    place = 0
    while len(held) < heldout and place < len(order) - 1:
        held.update(members[order[place]])
        place += 1
    return [i for i in range(len(rows)) if i not in held], sorted(held)


def claim_output_dir(output_dir: Path) -> OwnedFolder:
    folder = OwnedFolder.claim(output_dir, OWNER_MARKER, files=STAGE_FILES, folders=(AUDIO_DIR,))
    folder.refuse_foreign([*STAGE_FILES, *folder.previous])
    return folder


def _write_report(result: SttPrepareResult, events: EventStream) -> None:
    folder = result.folder
    if folder is None:
        return
    try:
        owned.install_report(folder, REPORT_NAME, jsonfile.dumps(result.as_dict(), indent=2))
    except (OSError, ValueError, RecordRefused, NotOurs) as exc:
        _report_unwritten(result, events, folder.root / REPORT_NAME, exc)
        return
    finally:
        _discard(folder)
    result.report_path = folder.root / REPORT_NAME
    events.artifact(str(result.report_path), name=REPORT_NAME)


def _report_unwritten(
    result: SttPrepareResult, events: EventStream, path: Path, exc: BaseException
) -> None:
    """A report that could not be written, said in the result the command prints: a check that
    did not run, so the command does not exit 0 on a run whose record is lost."""
    said = owned.report_unwritten(path, exc)
    logger.warning("%s", said)
    logger.debug("the report's write failed", exc_info=exc)
    check = Check.unchecked(REPORT_CHECK, said)
    result.checks.add(check)
    events.check(check)


def _discard(folder: OwnedFolder) -> None:
    try:
        folder.discard_staging()
    except OSError:
        logger.exception("could not remove the staging folder in %s", folder.root)


def run_stt_prepare(
    request: SttPrepareRequest, events: EventStream | None = None
) -> SttPrepareResult:
    events = events or EventStream(echo_json=False)
    events.stage_started("prepare-stt", data=str(request.data), seed=request.seed)
    result = SttPrepareResult(request=request)
    try:
        if not stt_dataset.is_stt_model(request.base_model):
            raise _Refused(
                Check.unchecked(
                    REQUEST_CHECK,
                    f"--base-model {request.base_model} is not a Whisper checkpoint litetune "
                    f"takes ({', '.join(stt_dataset.MODELS)}, or a folder of one)",
                )
            )
        try:
            result.folder = claim_output_dir(request.output_dir)
        except (RecordRefused, NotOurs, OSError) as exc:
            raise _Refused(Check.unchecked(REQUEST_CHECK, f"--output-dir: {exc}")) from exc
        _run(request, events, result)
    except _Refused as refused:
        result.checks.add(refused.check)
        events.check(refused.check)
    except BaseException:
        # Stopped part way: the folder is given back (`owned.hold`), its mark with it.
        if result.folder is not None:
            result.folder.release()
        raise
    try:
        _write_report(result, events)
    finally:
        if result.folder is not None:
            result.folder.release()
    events.stage_finished(result.outcome.value, heldout=result.heldout)
    return result


def _run(request: SttPrepareRequest, events: EventStream, result: SttPrepareResult) -> None:
    rows, content = read_rows(request.data)
    if len(rows) < 2:
        raise _refuse(
            ROWS_CHECK, f"--data {request.data} holds {len(rows)} speech row(s); a split needs two"
        )
    check = Check.passed(
        ROWS_CHECK,
        f"{len(rows)} speech rows, every clip a 16 kHz mono 16-bit PCM WAV of at most 30 s",
    )
    result.checks.add(check)
    events.check(check)
    want = heldout_size_for(len(rows), request.heldout_fraction, request.heldout_size)
    train_ix, held_ix = split(rows, content, request.seed, want)
    if not held_ix:
        raise _refuse(SPLIT_CHECK, "every row is in one group or one clip; nothing can be held out")
    ids = {i: f"row-{rows[i].line:06d}" for i in range(len(rows))}
    record = {
        "kind": stt_dataset.SPLIT_KIND,
        "schema": stt_dataset.SPLIT_SCHEMA,
        "data": {"path": str(request.data.resolve()), "sha256": content},
        "seed": request.seed,
        "split_seed": split_seed(content, request.seed),
        "heldout_rule": "groups (a row's 'group', else its clip) permuted by the data's content "
        "and "
        "the seed; whole groups held out until the requested size is reached",
        "base_model": request.base_model,
        "train": [rows[i].split_row(ids[i]) for i in train_ix],
        "heldout": [rows[i].split_row(ids[i]) for i in held_ix],
    }
    folder = result.folder
    assert folder is not None
    staging = folder.stage()
    staged: list[str] = []
    try:
        for sha, source in sorted({r.sha256: r.source for r in rows}.items()):
            relative = f"{AUDIO_DIR}/{sha}.wav"
            if relative in staged:
                continue
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            copy_checked(source, staging / relative, sha)
            staged.append(relative)
    except ImageCopyError as exc:
        raise _refuse(CLIPS_CHECK, str(exc)) from exc
    (staging / SPLIT_NAME).write_text(
        json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    staged.append(SPLIT_NAME)
    try:
        folder.install(staged)
        folder.record_files(folder.actual())
    except (OSError, RecordRefused, NotOurs) as exc:
        raise _Refused(Check.unchecked(SPLIT_CHECK, f"could not install the split: {exc}")) from exc
    finally:
        _discard(folder)
    result.split_path = request.output_dir / SPLIT_NAME
    result.train, result.heldout = len(train_ix), len(held_ix)
    rate = stt_dataset.SAMPLE_RATE
    result.seconds = {
        "train": round(sum(rows[i].samples for i in train_ix) / rate, 1),
        "heldout": round(sum(rows[i].samples for i in held_ix) / rate, 1),
    }
    for r in rows:
        key = r.language or "unset"
        result.languages[key] = result.languages.get(key, 0) + 1
    events.artifact(str(result.split_path), name=SPLIT_NAME, n=len(rows), content_hash=content)
    split_check = Check.passed(
        SPLIT_CHECK,
        f"{result.train} training and {result.heldout} held-out clips, split by content "
        f"{content[:16]} and seed {request.seed}; one clip or group is never on both sides",
        observed={"train": result.train, "heldout": result.heldout, "groups_held_out_whole": True},
    )
    result.checks.add(split_check)
    events.check(split_check)
    if result.heldout < request.min_heldout_examples:
        small = Check.failed(
            HELDOUT_CHECK,
            f"{result.heldout} held-out clips, below --min-heldout-examples "
            f"{request.min_heldout_examples}: too few to read a difference off",
        )
        result.checks.add(small)
        events.check(small)
    if "unset" in result.languages:
        result.limitations.append(
            f"{result.languages['unset']} row(s) give no 'language': tune trains them with the "
            "language the base model detects on the training clips (its majority), and records it"
        )


def summarise(result: SttPrepareResult) -> list[str]:
    lines = [f"outcome: {result.outcome.value}"]
    if result.split_path is not None:
        lines.append(
            f"  {result.train} training and {result.heldout} held-out clips "
            f"({result.seconds.get('train', 0):.0f} s and {result.seconds.get('heldout', 0):.0f} s)"
        )
        lines.append(f"  {result.split_path}")
    for check in result.checks.checks:
        if check.outcome != Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name}: {check.detail}")
    for text in result.limitations:
        lines.append(f"  note: {text}")
    return lines
