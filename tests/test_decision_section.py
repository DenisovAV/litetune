"""The decision section script, run for real against a toy `litert_lm_builder`.

The toy builder writes a file with the real layout's one fact the script relies
on -- the header's end as a little-endian u64 at byte 24 -- then a JSON header
naming each section's type, items and byte offsets, then the payloads. `unpack`
writes a `model.toml` and one file per section as the real one does; `pack`
reads them back by `data_path`. So the script's own reads -- the header end,
the payload by its offsets, the round trip -- run against bytes it cannot
fake.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from litetune import decision_section
from litetune.calibration import Fit
from litetune.decision_section import (
    SECTION_NAME,
    dart_call,
    dart_string,
    payload_bytes,
    remove_section,
    write_section,
)
from litetune.decision_verify import SCORER, decision_of_section, section_payload
from litetune.events import EventStream

TOY_BUILDER = r"""
import json
import os
import struct
from pathlib import Path

import tomllib

MAGIC = b"LITERTLM"


def _entry(key, value):
    return f'  {{ key = {json.dumps(key)}, value_type = "String", value = {json.dumps(value)} }},'


def _read(path):
    raw = Path(path).read_bytes()
    end = struct.unpack("<Q", raw[24:32])[0]
    header = json.loads(raw[32:end].decode("utf-8"))
    return raw, header


def unpack(litertlm_path, output_dir, jinja_prompt_template_path=None):
    raw, header = _read(litertlm_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["[system_metadata]", "entries = ["]
    for e in header["system"]:
        lines.append(_entry(e["key"], e["value"]))
    lines += ["]", ""]
    for i, s in enumerate(header["sections"]):
        name = f"Section{i}_{s['type']}.bin"
        (out / name).write_bytes(raw[s["begin"]:s["end"]])
        lines += ["[[section]]", f'section_type = "{s["type"]}"', f'data_path = "{name}"']
        if s["items"]:
            lines.append("additional_metadata = [")
            for it in s["items"]:
                lines.append(_entry(it["key"], it["value"]))
            lines.append("]")
        lines.append("")
    (out / "model.toml").write_text("\n".join(lines), encoding="utf-8")
    return str(out / "model.toml")


def pack(toml_path, output_path, jinja_prompt_template_path=None, weights_in_model_graph=False):
    # 0.21.0's default moves the weights out of the graph.
    if not weights_in_model_graph:
        raise ValueError("packed without weights_in_model_graph=True")
    toml_path = Path(toml_path)
    doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    system = [e for e in doc.get("system_metadata", {}).get("entries", [])
              if e["key"] not in ("uuid", "creation_timestamp")]
    system += [
        {"key": "uuid", "value": os.urandom(4).hex()},
        {"key": "creation_timestamp", "value": "now"},
    ]
    payloads, sections = [], []
    for s in doc.get("section", []):
        p = Path(s["data_path"])
        p = p if p.is_absolute() else toml_path.parent / p
        payloads.append(p.read_bytes())
        items = [{"key": e["key"], "value": e["value"]} for e in s.get("additional_metadata", [])]
        sections.append({"type": s["section_type"], "items": items})
    # Offsets depend on the header's length, which depends on the offsets' digits: settle it.
    end = 32
    for _ in range(5):
        offset = end
        for s, data in zip(sections, payloads):
            s["begin"], s["end"] = offset, offset + len(data)
            offset += len(data)
        body = json.dumps({"system": system, "sections": sections}).encode("utf-8")
        end = 32 + len(body)
    Path(output_path).write_bytes(
        MAGIC + b"\0" * 16 + struct.pack("<Q", end) + body + b"".join(payloads)
    )
    return str(output_path)
"""

# The builder's names for its section types, as far as the scripts ask: the toy's are
# its own strings, none of them a type the real builder names, so no section reads as an
# LlmMetadataProto and no tool_call_config is looked for in the toy's text metadata.
TOY_CORE = """

def any_section_data_type_to_string(kind):
    raise ValueError(kind)
"""

TOY_PEEK = r"""
import json
import struct
from pathlib import Path


class _Item:
    def __init__(self, d):
        self.d = d


class _Object:
    def __init__(self, s):
        self.s = s

    def BeginOffset(self):
        return self.s["begin"]

    def DataType(self):
        return self.s.get("type")

    def EndOffset(self):
        return self.s["end"]

    def ItemsLength(self):
        return len(self.s["items"])

    def Items(self, j):
        return _Item(self.s["items"][j])


class _Sections:
    def __init__(self, sections):
        self.sections = sections

    def ObjectsLength(self):
        return len(self.sections)

    def Objects(self, i):
        return _Object(self.sections[i])


class _Header:
    def __init__(self, header):
        self.header = header

    def SectionMetadata(self):
        return _Sections(self.header["sections"])


def read_litertlm_header(path, stream):
    raw = Path(path).read_bytes()
    end = struct.unpack("<Q", raw[24:32])[0]
    return _Header(json.loads(raw[32:end].decode("utf-8")))


def kvp_to_dict(item):
    return {"key": item.d["key"], "value": item.d["value"], "value_type": "String"}
"""


@pytest.fixture(autouse=True)
def no_real_environment(monkeypatch):
    """A test that reaches a real stage environment fails at once, rather than provisioning one.

    A refusal that regresses would otherwise carry a CLI test on to the export
    environment, and on to installing it. Tests that need an environment patch
    in the toy builder (`_patch_section_env`) or pass their own.
    """
    from litetune import envs

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"the test reached the real {self.name} environment")

    monkeypatch.setattr(envs.StageEnv, "provision", refuse)
    monkeypatch.setattr(envs.StageEnv, "run", refuse)


@pytest.fixture
def toy(tmp_path):
    """The toy builder on a path, and a bundle it packed with two ordinary sections."""
    shim = tmp_path / "shim"
    package = shim / "litert_lm_builder"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "litertlm_builder.py").write_text(TOY_BUILDER, encoding="utf-8")
    (package / "litertlm_peek.py").write_text(TOY_PEEK, encoding="utf-8")
    (package / "litertlm_core.py").write_text("HEADER_END_LOCATION_BYTE_OFFSET = 24\n" + TOY_CORE)
    source = tmp_path / "source"
    source.mkdir()
    (source / "meta.pbtext").write_bytes(b'jinja_prompt_template: "t"\n')
    (source / "model.tflite").write_bytes(b"\x01" * 4096)
    (source / "model.toml").write_text(
        "[system_metadata]\nentries = []\n\n"
        '[[section]]\nsection_type = "LlmMetadata"\ndata_path = "meta.pbtext"\n\n'
        '[[section]]\nsection_type = "TFLiteModel"\ndata_path = "model.tflite"\n'
        "additional_metadata = [\n"
        '  { key = "model_type", value_type = "String", value = "prefill_decode" },\n]\n',
        encoding="utf-8",
    )
    bundle = tmp_path / "model.litertlm"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from litert_lm_builder import litertlm_builder as lb; "
            "lb.pack(sys.argv[1], sys.argv[2], weights_in_model_graph=True)",
            str(source / "model.toml"),
            str(bundle),
        ],
        env={**os.environ, "PYTHONPATH": str(shim)},
        check=True,
    )
    return shim, bundle


class ShimEnv:
    """A stage environment that runs the command with the toy builder importable."""

    name = "export"

    def __init__(self, shim: Path):
        self.shim = shim

    def provision(self, events=None, force: bool = False):
        return None

    def run(self, argv, timeout=None, env=None):
        return subprocess.run(
            [sys.executable, *argv[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": str(self.shim)},
        )


def sha_of(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def sections_of(bundle: Path) -> list[dict]:
    raw = bundle.read_bytes()
    end = struct.unpack("<Q", raw[24:32])[0]
    header = json.loads(raw[32:end])
    for s in header["sections"]:
        s["payload"] = raw[s["begin"] : s["end"]]
    return header["sections"]


PAYLOAD = {
    "contract_version": 1,
    "type": "choice",
    "question": "Which emotion?",
    "options": [{"id": "joy"}, {"id": "anger", "description": "cross"}],
    "none_option": "none_of_these",
    "scoring": "unique_prefix",
    "terminator": "<end_of_turn>",
    "scored_lengths": [1, 1, 1],
    "temperature": 1.37,
    "abstain_rule": "reject_target",
    "abstain_below": 0.78,
}


def test_the_payload_has_every_key_flutter_edge_ai_requires_of_a_section():
    """`_sectionKeys` and `_optionalSectionKeys` in flutter_edge_ai 2.9.6's
    lib/src/decision/option_scoring_decider.dart."""
    required = {
        *("contract_version", "type", "question", "options", "none_option", "scoring"),
        *("terminator", "scored_lengths", "temperature", "abstain_rule", "abstain_below"),
    }
    written = section_payload(
        decision_of_section(PAYLOAD),
        Fit(
            1.37, "reject_target", 0.78, in_scope_rows=9, out_of_scope_rows=9, nll=0.1, nll_at_1=0.2
        ),
        PAYLOAD["scored_lengths"],
        PAYLOAD["terminator"],
        "rewind",
    )

    assert set(PAYLOAD) == required
    assert written == {**PAYLOAD, "method": "rewind"}


def test_the_section_is_written_and_reads_back_byte_for_byte(toy):
    shim, bundle = toy
    before = sections_of(bundle)

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert written.written, written.reason
    after = sections_of(bundle)
    assert [s["payload"] for s in after[:2]] == [s["payload"] for s in before]
    assert after[2]["type"] == "GenericBinaryData"
    assert after[2]["items"] == [{"key": "name", "value": SECTION_NAME}]
    assert after[2]["payload"] == payload_bytes(PAYLOAD)
    assert json.loads(after[2]["payload"]) == PAYLOAD
    assert written.report["replaced"] == 0
    assert written.report["header_end"] > written.report["header_end_before"]


def test_a_second_build_replaces_the_section_rather_than_adding_one(toy):
    shim, bundle = toy
    write_section(bundle, PAYLOAD, env=ShimEnv(shim))
    changed = dict(PAYLOAD, temperature=2.0)

    written = write_section(bundle, changed, env=ShimEnv(shim))

    assert written.written, written.reason
    named = [s for s in sections_of(bundle) if s["type"] == "GenericBinaryData"]
    assert len(named) == 1
    assert json.loads(named[0]["payload"])["temperature"] == 2.0
    assert written.report["replaced"] == 1


def test_a_header_past_the_runtimes_limit_is_refused_and_the_file_left_alone(toy, monkeypatch):
    shim, bundle = toy
    original = bundle.read_bytes()
    monkeypatch.setattr(decision_section, "HEADER_MAX", 64)

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert not written.written
    assert "LiteRT-LM does not read past" in str(written.reason)
    assert bundle.read_bytes() == original


def test_a_cut_bundle_is_refused(toy):
    shim, bundle = toy
    bundle.write_bytes(bundle.read_bytes()[:-100])

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert not written.written
    assert "past the end" in str(written.reason)


def test_a_failing_script_is_reported_with_its_last_line(toy, tmp_path):
    _, bundle = toy

    written = write_section(bundle, PAYLOAD, env=ShimEnv(tmp_path / "nowhere"))

    assert not written.written
    assert "exited 1" in str(written.reason)
    assert "litert_lm_builder" in str(written.reason)


def test_removing_takes_every_decision_section_out_and_keeps_the_rest(toy):
    shim, bundle = toy
    before = [(s["type"], s["payload"]) for s in sections_of(bundle)]
    write_section(bundle, PAYLOAD, env=ShimEnv(shim))
    assert [s["type"] for s in sections_of(bundle)].count("GenericBinaryData") == 1

    removed = remove_section(bundle, env=ShimEnv(shim))

    assert removed.reason is None
    assert removed.removed == 1
    assert [(s["type"], s["payload"]) for s in sections_of(bundle)] == before


def test_removing_from_a_file_without_a_section_leaves_its_bytes(toy):
    shim, bundle = toy
    original = bundle.read_bytes()

    removed = remove_section(bundle, env=ShimEnv(shim))

    assert removed.reason is None
    assert removed.removed == 0
    assert bundle.read_bytes() == original


def test_removing_from_a_cut_bundle_says_why(toy):
    shim, bundle = toy
    bundle.write_bytes(bundle.read_bytes()[:-100])

    removed = remove_section(bundle, env=ShimEnv(shim))

    assert removed.removed == 0
    assert "past the end" in str(removed.reason)


def test_a_failing_removal_is_reported_with_its_last_line(toy, tmp_path):
    _, bundle = toy

    removed = remove_section(bundle, env=ShimEnv(tmp_path / "nowhere"))

    assert "exited 1" in str(removed.reason)
    assert "litert_lm_builder" in str(removed.reason)


def test_the_payload_is_compact_utf8_json_in_the_order_written():
    payload = {"b": "é", "a": 1}
    assert payload_bytes(payload) == '{"b":"é","a":1}'.encode()


def test_the_dart_call_lists_the_trained_options_in_order_without_the_none_option():
    assert dart_call(PAYLOAD) == (
        "final decider = await model.createDecider(\n"
        "  question: 'Which emotion?',\n"
        "  options: [DeciderOption('joy'), DeciderOption('anger')],\n"
        "  calibration: const InferenceDeciderCalibration.fromModel(),\n"
        ");"
    )


def test_a_section_scored_by_rewinding_prints_create_decider_as_one_without_a_method_does():
    assert dart_call({**PAYLOAD, "method": "rewind"}) == dart_call(PAYLOAD)


def test_a_section_scored_on_fresh_engines_prints_a_call_that_does_not_create_a_decider():
    """flutter_edge_ai 2.9.6's `DecisionSection.parse` refuses method `fresh_engine`."""
    call = dart_call({**PAYLOAD, "question": "Does it's $5 fit?", "method": "fresh_engine"})

    assert "createDecider" not in call
    assert "\n".join(line for line in call.splitlines() if not line.startswith("//")) == (
        "final session = await model.openSession(topK: 1);\n"
        "final String answer;\n"
        "try {\n"
        "  await session.addQueryChunk(\n"
        "    Message.text(\n"
        "      text:\n"
        "          '$text\\n\\n'\n"
        "          'Question: Does it\\'s \\$5 fit?\\n'\n"
        "          'Options:\\n'\n"
        "          '- joy\\n'\n"
        "          '- anger: cross\\n'\n"
        "          '- none_of_these\\n'\n"
        "          'Answer with the id of one option.',\n"
        "      isUser: true,\n"
        "    ),\n"
        "  );\n"
        "  answer = (await session.getResponse()).trim();\n"
        "} finally {\n"
        "  await session.close();\n"
        "}"
    )


def dart_text(call, state):
    """What the adjacent string literals of a printed message hold, `$text` being `state`."""

    def unescaped(match):
        code, other = match.groups()
        return chr(int(code, 16)) if code else {"n": "\n"}.get(other, other)

    literals = re.findall(r"^          '((?:[^'\\]|\\.)*)',?$", call, re.M)
    assert literals[0].startswith("$text")
    assert not any(re.search(r"(?<!\\)(?:\\\\)*\$", x) for x in literals[1:]), "interpolates"
    literals[0] = literals[0].removeprefix("$text")
    return state + "".join(
        re.sub(r"\\(?:u\{([0-9A-F]+)\}|(.))", unescaped, literal) for literal in literals
    )


@pytest.mark.parametrize(
    "changed",
    [
        {},
        {
            "question": 'Where\'s "$5" \\ caf\u00e9?',
            "options": [
                {"id": "it's"},
                {"id": "$x \\n \u00e9", "description": "a ${b} 'c' \\ \U0001f600"},
                {"id": "x\u00a0y"},
            ],
            "none_option": "none'$",
        },
    ],
    ids=["plain", "characters Dart reads"],
)
def test_the_generating_call_holds_the_prompt_the_decision_renders(changed):
    payload = {**PAYLOAD, **changed, "method": "fresh_engine"}
    call = dart_call(payload)

    assert call.isascii()
    assert dart_text(call, "a state") == decision_of_section(payload).render("a state")


def test_the_call_in_the_docs_is_the_one_printed_for_the_question_beside_it():
    """docs/tasks.md writes the call over more lines and gives an option's description."""
    page = (Path(__file__).parent.parent / "docs" / "tasks.md").read_text(encoding="utf-8")
    question = json.loads(
        re.search(r'^\{"type": "choice", "question": .*?\}$', page, re.M | re.S).group()
    )
    shown = re.search(r"final decider = await model\.createDecider\(.*?\n  \);", page, re.S).group()

    printed = dart_call(question)
    for option in question["options"]:
        if "description" in option:
            literal = dart_string(option["id"])
            described = f"{literal}, description: {dart_string(option['description'])}"
            assert printed.count(f"({literal})") == 1
            printed = printed.replace(f"({literal})", f"({described})")

    def laid_out(code):
        """The code without its layout, and every string literal as written."""
        literal = r"('(?:[^'\\]|\\.)*')"
        between = [re.sub(r"\s+", "", part) for part in re.split(literal, code)[::2]]
        joined = "'".join(between)
        return re.sub(r",(?=[\])])", "", joined), re.findall(literal, code)

    assert laid_out(shown) == laid_out(printed)


@pytest.mark.parametrize(
    ("text", "literal"),
    [("joy", "'joy'"), ("it's", "'it\\'s'"), ("$x", "'\\$x'"), ("a\\b", "'a\\\\b'")],
)
def test_ids_are_written_as_dart_literals_that_mean_themselves(text, literal):
    assert dart_string(text) == literal


# ---------------------------------------------------------------------------
# Through `build_bundle` and the CLI
# ---------------------------------------------------------------------------

REVISION = "0123456789abcdef0123456789abcdef01234567"


def a_contract():
    from litetune.bundle import Contract
    from litetune.prompt_mode import PromptMode

    return Contract(
        prompt_mode=PromptMode.RUNTIME_RENDERED,
        established_against={"litert-lm": "0.18.0"},
        base_model="google/gemma-3-270m-it",
        base_model_revision=REVISION,
    )


def test_a_decision_bundle_carries_the_section_in_its_copy_and_says_how_to_call_it(toy, tmp_path):
    from litetune.bundle import BundleRequest, build_bundle

    shim, model = toy
    original = model.read_bytes()

    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=model,
            declarations=None,
            contract=a_contract(),
            decision=PAYLOAD,
            section_env=ShimEnv(shim),
            verified_sha256=sha_of(model),
        )
    )

    section = next(c for c in result.checks.checks if c.name == "decision section")
    assert section.outcome.value == "passed", section.detail
    assert model.read_bytes() == original, "the caller's file is never rewritten"
    shipped = tmp_path / "bundle" / model.name
    named = [s for s in sections_of(shipped) if s["type"] == "GenericBinaryData"]
    assert [json.loads(s["payload"]) for s in named] == [PAYLOAD]
    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text())
    assert contract["decision"]["section"] == SECTION_NAME
    assert contract["decision"]["payload"] == PAYLOAD
    assert contract["decision"]["dart"] == dart_call(PAYLOAD)
    assert contract["decision"]["create_decider"] == dart_call(PAYLOAD)
    assert contract["declarations_sha256"] is None
    assert not (tmp_path / "bundle" / "declarations.json").exists()
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert report["use"] == {"dart": dart_call(PAYLOAD)}
    member = next(m for m in result.members if m.name == model.name)
    assert member.content_sha256 != f"sha256:{__import__('hashlib').sha256(original).hexdigest()}"


def test_a_decision_bundle_of_a_checkpoint_directory_is_refused(toy, tmp_path):
    from litetune.bundle import BundleRequest, build_bundle

    shim, _ = toy
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")

    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=checkpoint,
            declarations=None,
            contract=a_contract(),
            decision=PAYLOAD,
            section_env=ShimEnv(shim),
        )
    )

    section = next(c for c in result.checks.checks if c.name == "decision section")
    assert section.outcome.value == "failed"
    assert "is not a .litertlm" in section.detail
    assert result.status.value == "failed_harness"


@pytest.mark.parametrize(
    ("declarations", "decision", "message"),
    [(None, None, "or, for a decision model"), ("tools.json", PAYLOAD, "not both")],
)
def test_a_bundle_carries_declarations_or_a_decision(tmp_path, declarations, decision, message):
    from litetune.bundle import BundleError, BundleRequest

    with pytest.raises(BundleError, match=message):
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=tmp_path / "m.litertlm",
            declarations=tmp_path / declarations if declarations else None,
            contract=a_contract(),
            decision=decision,
        )


def _decision_manifest(
    tmp_path,
    model_sha256: str | None = None,
    *,
    status="passed",
    decision_sha256="payload's",
    payload=PAYLOAD,
    fit=None,
) -> Path:
    """A decision manifest as verify writes it; `decision_sha256=None` leaves the digest out."""
    if decision_sha256 == "payload's":
        decision_sha256 = decision_of_section(PAYLOAD).digest()
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema": "litetune.verify/1",
                "status": status,
                "model": {"sha256": model_sha256} if model_sha256 else {},
                "scorer": {"name": SCORER},
                "decision": {
                    "section": {"name": SECTION_NAME, "payload": payload},
                    **({"fit": fit} if fit is not None else {}),
                    **({"decision_sha256": decision_sha256} if decision_sha256 else {}),
                },
                "measurements": {
                    "candidate": {
                        "accuracy": 0.9,
                        "engine": {
                            "engine": "litert-lm",
                            "runtime_version": "0.18.0",
                            "cpu": {"model": "a CPU"},
                        },
                    },
                    "reference": {"accuracy": 0.91},
                },
                "limitations": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def _bundle_argv(tmp_path, model, manifest, *extra):
    return [
        "bundle",
        "--output-dir",
        str(tmp_path / "bundle"),
        "--model",
        str(model),
        "--verify-manifest",
        str(manifest),
        "--base-model",
        "google/gemma-3-270m-it",
        "--base-model-revision",
        REVISION,
        "--prompt-mode",
        "runtime_rendered",
        *extra,
    ]


def test_the_cli_bundles_a_decision_model_without_declarations(toy, tmp_path, monkeypatch, capsys):
    from litetune import envs
    from litetune.cli import main

    shim, model = toy
    runner = ShimEnv(shim)
    monkeypatch.setattr(
        envs.StageEnv, "run", lambda self, argv, timeout=None, env=None: runner.run(argv, timeout)
    )
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None, force=False: None)

    measured = hashlib.sha256(model.read_bytes()).hexdigest()
    code = main(_bundle_argv(tmp_path, model, _decision_manifest(tmp_path, measured)))

    out = capsys.readouterr().out
    assert code == 0, out
    assert "  use it with:" in out
    assert "    options: [DeciderOption('joy'), DeciderOption('anger')]," in out
    assert "--wire-convention was not given" not in out


def test_a_bundle_scored_on_fresh_engines_says_how_to_have_the_model_answer(
    toy, tmp_path, monkeypatch, capsys
):
    from litetune import envs
    from litetune.cli import main

    shim, model = toy
    runner = ShimEnv(shim)
    monkeypatch.setattr(
        envs.StageEnv, "run", lambda self, argv, timeout=None, env=None: runner.run(argv, timeout)
    )
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None, force=False: None)
    payload = {**PAYLOAD, "method": "fresh_engine"}
    manifest = _decision_manifest(tmp_path, sha_of(model), payload=payload)

    code = main(_bundle_argv(tmp_path, model, manifest))

    out = capsys.readouterr().out
    assert code == 0, out
    call = dart_call(payload)
    printed = "\n".join(f"    {line}" for line in call.splitlines())
    assert f"  use it with:\n{printed}\n" in out
    assert "createDecider" not in printed
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert report["use"] == {"dart": call}
    contract = json.loads((tmp_path / "bundle" / "contract.json").read_text())
    assert contract["decision"]["dart"] == call
    assert "create_decider" not in contract["decision"]
    assert "scores each option" not in contract["prompt_mode_meaning"]
    assert "decision.dart" in contract["prompt_mode_meaning"]


def contract_0133(payload):
    """A contract as litetune 0.13.3 wrote it: one call, `create_decider`, for every method."""
    return {
        "schema": "litetune.contract/1",
        "prompt_mode": "runtime_rendered",
        "established_against": {"litert-lm": "0.21.0"},
        "base_model": "google/gemma-3-270m-it",
        "base_model_revision": "ac82b4e8",
        "decision": {
            "section": SECTION_NAME,
            "payload": payload,
            "section_sha256": "sha256:" + "0" * 64,
            "create_decider": "final decider = await model.createDecider(\n"
            "  options: [DeciderOption('joy'), DeciderOption('anger')],\n);",
        },
    }


@pytest.mark.parametrize(
    ("method", "keys"),
    [("rewind", ["dart", "create_decider"]), ("fresh_engine", ["dart"])],
)
def test_a_contract_of_0_13_3_is_read_with_the_calls_its_payload_gives(method, keys):
    from litetune.bundle import Contract

    payload = {**PAYLOAD, "method": method}
    old = contract_0133(payload)
    read = Contract.read(old).as_dict()

    assert {k: v for k, v in read["decision"].items() if k not in old["decision"]} == {
        "dart": dart_call(payload)
    }
    assert [k for k in ("dart", "create_decider") if k in read["decision"]] == keys
    assert all(read["decision"][k] == dart_call(payload) for k in keys)
    assert ("decision.dart" in read["prompt_mode_meaning"]) == (method == "fresh_engine")
    assert Contract.read(read).as_dict() == read


def test_a_contract_that_records_its_calls_keeps_them_as_written():
    from litetune.bundle import Contract

    written = contract_0133({**PAYLOAD, "method": "rewind"})
    written["decision"] = {
        **written["decision"],
        "dart": "the call it was written with",
        "create_decider": "the call it was written with",
    }

    assert Contract.read(written).as_dict()["decision"] == written["decision"]


@pytest.mark.parametrize("payload", [None, {}, {"method": "fresh_engine"}])
def test_an_old_contract_without_a_decision_in_it_is_refused_by_name(payload):
    from litetune.bundle import Contract, ContractError

    with pytest.raises(ContractError, match=r"contract\.decision\.payload"):
        Contract.read(contract_0133(payload))


def test_the_cli_refuses_declarations_beside_a_decision_manifest(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    tools = tmp_path / "tools.json"
    tools.write_text("[]")

    code = main(
        _bundle_argv(
            tmp_path,
            model,
            _decision_manifest(tmp_path, sha_of(model)),
            "--declarations",
            str(tools),
        )
    )

    assert code == 4
    assert "drop --declarations" in capsys.readouterr().err


def test_the_cli_still_requires_declarations_for_any_other_model(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = tmp_path / "plain.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "passed",
                "model": {"sha256": sha_of(model)},
                "scorer": {"name": "tool-call"},
            }
        )
    )

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 4
    assert "--declarations is required" in capsys.readouterr().err


class ResultEnv:
    """A stage environment whose section script 'succeeds' with a result of the test's choosing."""

    name = "export"

    def __init__(self, result: dict):
        self.result = result

    def provision(self, events=None, force: bool = False):
        return None

    def run(self, argv, timeout=None, env=None):
        Path(argv[3]).write_text(json.dumps(self.result), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")


def test_a_section_whose_digest_is_not_the_payloads_is_not_taken_as_written(tmp_path):
    env = ResultEnv({"written": True, "reason": None, "payload_sha256": "0" * 64})

    written = write_section(tmp_path / "m.litertlm", PAYLOAD, env=env)

    assert not written.written
    assert "not the payload written" in str(written.reason)


TOY_CORRUPTING = TOY_BUILDER.replace(
    "        payloads.append(p.read_bytes())",
    "        data = p.read_bytes()\n"
    "        if s['section_type'] == 'GenericBinaryData':\n"
    "            data = data[:-1] + b'!'\n"
    "        payloads.append(data)",
)


def test_a_payload_the_builder_changed_is_refused_by_the_read_back(toy):
    shim, bundle = toy
    (shim / "litert_lm_builder" / "litertlm_builder.py").write_text(TOY_CORRUPTING)
    original = bundle.read_bytes()

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert not written.written
    assert f"named {SECTION_NAME} read back" in str(written.reason)
    assert bundle.read_bytes() == original


TOY_PEEK_PHANTOM = TOY_PEEK.replace(
    '    return _Header(json.loads(raw[32:end].decode("utf-8")))',
    '    header = json.loads(raw[32:end].decode("utf-8"))\n'
    '    header["sections"].append(\n'
    '        {"begin": 0, "end": 0, "items": [{"key": "name", "value": "litetune.decision"}]}\n'
    "    )\n"
    "    return _Header(header)",
)


def test_a_removal_the_header_reader_does_not_confirm_leaves_the_file(toy):
    shim, bundle = toy
    write_section(bundle, PAYLOAD, env=ShimEnv(shim))
    sectioned = bundle.read_bytes()
    # A reader that still finds a section named litetune.decision after the rebuild.
    (shim / "litert_lm_builder" / "litertlm_peek.py").write_text(TOY_PEEK_PHANTOM)

    removed = remove_section(bundle, env=ShimEnv(shim))

    assert removed.removed == 0
    assert f"named {SECTION_NAME} read back, after taking them out" in str(removed.reason)
    assert bundle.read_bytes() == sectioned


def test_a_file_unpack_finds_clean_is_not_taken_as_clean_when_its_header_names_one(toy):
    shim, bundle = toy
    original = bundle.read_bytes()
    (shim / "litert_lm_builder" / "litertlm_peek.py").write_text(TOY_PEEK_PHANTOM)

    removed = remove_section(bundle, env=ShimEnv(shim))

    assert removed.removed == 0
    assert f"the header names 1 section(s) {SECTION_NAME} that unpack did not list" in str(
        removed.reason
    )
    assert bundle.read_bytes() == original


@pytest.mark.parametrize("count", [None, True, "1"])
def test_a_removal_without_a_count_is_not_taken_as_done(tmp_path, count):
    result = {"written": True, "reason": None}
    if count is not None:
        result["replaced"] = count

    removed = remove_section(tmp_path / "m.litertlm", env=ResultEnv(result))

    assert removed.removed == 0
    assert "reported no count" in str(removed.reason)


def test_a_payload_that_is_not_finite_is_refused_rather_than_written_as_infinity():
    with pytest.raises(ValueError):
        payload_bytes({"abstain_below": float("-inf")})


def test_a_decision_bundle_of_another_file_than_the_verified_one_is_refused(toy, tmp_path):
    from litetune.bundle import BundleRequest, build_bundle

    shim, model = toy

    result = build_bundle(
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=model,
            declarations=None,
            contract=a_contract(),
            decision=PAYLOAD,
            section_env=ShimEnv(shim),
            verified_sha256="sha256:" + "0" * 64,
        )
    )

    section = next(c for c in result.checks.checks if c.name == "decision section")
    assert section.outcome.value == "failed"
    assert "is not the file verify measured" in section.detail
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert report["use"] is None, "no call is printed for a file without the section"
    included = next(c for c in result.checks.checks if c.name == "model included")
    assert "with the decision section" not in included.detail
    assert included.observed["bytes"] == model.stat().st_size


def test_the_section_is_built_beside_the_artifact_not_in_the_system_temp(toy):
    """The script ends with an os.replace onto the artifact, which crosses no filesystem."""
    shim, bundle = toy
    seen = {}

    class Recording(ShimEnv):
        def run(self, argv, timeout=None, env=None):
            seen["work"] = Path(json.loads(Path(argv[2]).read_text())["work"])
            return super().run(argv, timeout, env)

    written = write_section(bundle, PAYLOAD, env=Recording(shim))

    assert written.written, written.reason
    assert seen["work"].parent == bundle.parent.absolute()
    assert seen["work"].name.startswith(".model-section-")
    assert not seen["work"].exists(), "the work directory is removed afterwards"


def test_the_cli_refuses_to_put_a_decision_into_a_file_verify_did_not_measure(
    toy, tmp_path, monkeypatch, capsys
):
    from litetune import envs
    from litetune.cli import main

    shim, model = toy
    runner = ShimEnv(shim)
    monkeypatch.setattr(
        envs.StageEnv, "run", lambda self, argv, timeout=None, env=None: runner.run(argv, timeout)
    )
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None, force=False: None)

    code = main(_bundle_argv(tmp_path, model, _decision_manifest(tmp_path, "ab" * 32)))

    captured = capsys.readouterr()
    assert code == 4, captured.out
    # Refused before anything is written, as for every model (`bundle`'s digest check).
    assert "is not the file verify measured" in captured.err
    assert "use it with:" not in captured.out
    assert not (tmp_path / "bundle").exists()


# ---------------------------------------------------------------------------
# What the bundle reports about the file it ships
# ---------------------------------------------------------------------------


class RecordingEvents(EventStream):
    """An event stream that keeps the checks it was handed, for comparing with the report."""

    def __init__(self) -> None:
        super().__init__(echo_json=False)
        self.checks: list = []

    def check(self, check) -> None:
        self.checks.append(check)
        super().check(check)


def _bundled(tmp_path, shim, model, events=None, **overrides):
    from litetune.bundle import BundleRequest, build_bundle

    fields = {
        "output_dir": tmp_path / "bundle",
        "model": model,
        "declarations": None,
        "contract": a_contract(),
        "decision": PAYLOAD,
        "section_env": ShimEnv(shim),
    }
    # Hashed only when not given: a directory or a missing file has no sha256.
    if "verified_sha256" not in overrides:
        fields["verified_sha256"] = sha_of(model)
    return build_bundle(BundleRequest(**{**fields, **overrides}), events=events)


def _check(result, name):
    return next(c for c in result.checks.checks if c.name == name)


def _has_section(bundle: Path) -> bool:
    return any(s["type"] == "GenericBinaryData" for s in sections_of(bundle))


def test_the_model_check_counts_the_bytes_after_the_section_in_events_and_report(toy, tmp_path):
    shim, model = toy
    events = RecordingEvents()

    result = _bundled(tmp_path, shim, model, events=events)

    shipped = tmp_path / "bundle" / model.name
    size = shipped.stat().st_size
    assert size != model.stat().st_size, "the section added bytes"
    included = _check(result, "model included")
    assert included.observed["bytes"] == size
    assert included.detail.endswith(", with the decision section")
    streamed = next(c for c in events.checks if c.name == "model included")
    assert streamed.observed["bytes"] == size
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    reported = next(c for c in report["checks"]["checks"] if c["name"] == "model included")
    assert reported["observed"]["bytes"] == size
    member = next(m for m in report["members"] if m["name"] == model.name)
    assert member["bytes"] == size
    assert member["content_sha256"] == sha_of(shipped)


def test_the_bundle_says_the_shipped_file_was_not_scored_again(toy, tmp_path):
    shim, model = toy

    result = _bundled(tmp_path, shim, model)

    assert any(
        text.startswith("the shipped .litertlm is the file verify measured with one section added")
        and "which the LLM runtime does not map" in text
        and "not measured again on the shipped bytes" in text
        for text in result.limitations
    )


@pytest.mark.parametrize("verified", ["the bundled file", "another file"])
def test_a_decision_bundle_carries_the_bundle_limitations_whether_or_not_it_gets_a_section(
    toy, tmp_path, verified
):
    # Their wording is pinned in test_bundle.py; this holds that the decision
    # path carries the same two texts, not texts of its own.
    from litetune.bundle import NO_MANIFEST, NOT_VERIFIED

    shim, model = toy
    other = {} if verified == "the bundled file" else {"verified_sha256": "sha256:" + "0" * 64}

    result = _bundled(tmp_path, shim, model, **other)

    assert _check(result, "decision section").outcome.value == (
        "passed" if verified == "the bundled file" else "failed"
    )
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert report["limitations"][0] == NOT_VERIFIED
    assert NO_MANIFEST in report["limitations"]


def test_a_section_that_was_not_written_is_not_claimed_by_the_model_check(toy, tmp_path):
    shim, model = toy
    events = RecordingEvents()

    result = _bundled(tmp_path, shim, model, events=events, verified_sha256="sha256:" + "0" * 64)

    assert _check(result, "decision section").outcome.value == "failed"
    included = _check(result, "model included")
    assert "with the decision section" not in included.detail
    streamed = next(c for c in events.checks if c.name == "model included")
    assert "with the decision section" not in streamed.detail
    assert not any("not measured again" in text for text in result.limitations)
    assert not _has_section(tmp_path / "bundle" / model.name)


def test_a_manifest_that_records_no_digest_for_its_file_gives_no_section(toy, tmp_path):
    shim, model = toy

    result = _bundled(tmp_path, shim, model, verified_sha256=None)

    section = _check(result, "decision section")
    assert section.outcome.value == "failed"
    assert "records no sha256 for the file it measured" in section.detail
    assert "belong to that file" in section.detail
    assert not _has_section(tmp_path / "bundle" / model.name)
    assert result.status.value == "failed_harness"


@pytest.mark.parametrize(
    "status", ["failed_smoke", "failed_gate", "unmeasured", "failed_harness", "error"]
)
def test_a_decision_whose_verify_failed_is_not_given_its_section(toy, tmp_path, status):
    from litetune.manifest import RunStatus

    shim, model = toy

    result = _bundled(tmp_path, shim, model, status=RunStatus(status))

    section = result.withheld_section
    assert section is not None
    assert section.outcome.value == "failed"
    assert f"verify's status is {status}" in section.detail
    assert "createDecider would refuse the file" in section.detail
    assert section.observed == {"verify_status": status, "removed": 0}
    assert not _has_section(tmp_path / "bundle" / model.name)
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert report["use"] is None
    assert report["withheld_section"] == json.loads(json.dumps(section.as_dict(), default=str))
    assert "with the decision section" not in _check(result, "model included").detail
    assert any(
        "carries no litetune.decision section" in t and f"because verify's status is {status}" in t
        for t in report["limitations"]
    )
    # Verify's verdict, carried: withholding the section is not a bundle that
    # could not be assembled, so it is kept out of the packaging checks.
    assert "decision section" not in [c.name for c in result.checks.checks]
    assert result.complete
    assert result.status.value == status
    assert report["status"] == status


def test_a_failed_verify_takes_out_the_section_an_earlier_bundle_left(toy, tmp_path):
    from litetune.manifest import RunStatus

    shim, model = toy
    # A file verify measured after an earlier bundle had already given it a section.
    write_section(model, {**PAYLOAD, "temperature": 9.0}, env=ShimEnv(shim))

    result = _bundled(tmp_path, shim, model, status=RunStatus.FAILED_GATE)

    assert not _has_section(tmp_path / "bundle" / model.name)
    section = result.withheld_section
    assert section is not None
    assert section.observed == {"verify_status": "failed_gate", "removed": 1}
    assert "the 1 litetune.decision section(s) the file already carried were taken out" in (
        section.detail
    )
    assert result.status.value == "failed_gate"
    shipped = tmp_path / "bundle" / model.name
    included = _check(result, "model included")
    assert included.observed["bytes"] == shipped.stat().st_size, "counted after the removal"


@pytest.mark.parametrize("status", ["failed_gate", "failed_harness"])
def test_a_failed_verify_of_a_checkpoint_directory_is_still_refused(toy, tmp_path, status):
    from litetune.manifest import RunStatus

    shim, model = toy
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")

    result = _bundled(
        tmp_path, shim, checkpoint, verified_sha256=sha_of(model), status=RunStatus(status)
    )

    section = _check(result, "decision section")
    assert section.outcome.value == "failed"
    assert "is not a .litertlm" in section.detail
    assert result.withheld_section is None
    assert result.status.value == "failed_harness"
    report = json.loads((tmp_path / "bundle" / "report.json").read_text())
    assert not any("carries no litetune.decision section" in t for t in report["limitations"])


def test_a_failed_verify_of_another_file_is_refused_as_another_file(toy, tmp_path):
    from litetune.manifest import RunStatus

    shim, model = toy

    result = _bundled(
        tmp_path,
        shim,
        model,
        status=RunStatus.FAILED_GATE,
        verified_sha256="sha256:" + "0" * 64,
    )

    section = _check(result, "decision section")
    assert "is not the file verify measured" in section.detail
    assert result.withheld_section is None
    assert result.status.value == "failed_harness"


def test_a_failed_verify_of_a_missing_model_claims_no_shipped_file(toy, tmp_path):
    from litetune.manifest import RunStatus

    shim, model = toy
    gone = tmp_path / "gone.litertlm"

    result = _bundled(
        tmp_path, shim, gone, verified_sha256=sha_of(model), status=RunStatus.FAILED_GATE
    )

    assert "the model is not in the bundle" in _check(result, "decision section").detail
    assert result.withheld_section is None
    assert result.status.value == "failed_harness"
    assert not any("carries no litetune.decision section" in t for t in result.limitations)


def test_a_failed_verify_whose_file_cannot_be_checked_for_a_section_is_refused(toy, tmp_path):
    from litetune.manifest import RunStatus

    _, model = toy

    result = _bundled(
        tmp_path,
        tmp_path / "nowhere",
        model,
        status=RunStatus.FAILED_GATE,
    )

    section = _check(result, "decision section")
    assert "could not be checked for an earlier one" in section.detail
    assert "exited 1" in section.detail
    assert section.observed["verify_status"] == "failed_gate"
    assert result.withheld_section is None
    assert result.status.value == "failed_harness"


def test_an_inconclusive_verify_still_gets_its_section(toy, tmp_path):
    from litetune.manifest import RunStatus

    shim, model = toy

    result = _bundled(tmp_path, shim, model, status=RunStatus.INCONCLUSIVE)

    assert _check(result, "decision section").outcome.value == "passed"
    assert _has_section(tmp_path / "bundle" / model.name)


def test_a_decision_bundle_does_not_miss_the_untuned_base_it_never_measures(toy, tmp_path):
    shim, model = toy
    point = {"accuracy": 0.9}

    result = _bundled(
        tmp_path, shim, model, measurements={"tuned_float": point, "tuned_converted": point}
    )

    assert result.missing_measurements == []
    assert not any("base_float" in text for text in result.limitations)
    assert result.coverage is not None and result.coverage.outcome.value == "passed"


def test_a_decision_bundle_still_says_when_a_point_it_does_measure_is_missing(toy, tmp_path):
    shim, model = toy

    result = _bundled(tmp_path, shim, model, measurements={"tuned_converted": {"accuracy": 0.9}})

    assert result.missing_measurements == ["tuned_float"]
    assert any("'tuned_float'" in text for text in result.limitations)


def test_an_empty_decision_payload_is_refused_at_the_request(tmp_path):
    from litetune.bundle import BundleError, BundleRequest

    with pytest.raises(BundleError, match="decision section is empty"):
        BundleRequest(
            output_dir=tmp_path / "bundle",
            model=tmp_path / "m.litertlm",
            declarations=None,
            contract=a_contract(),
            decision={},
        )


def test_a_contract_that_already_holds_a_decision_is_refused(toy, tmp_path):
    from dataclasses import replace

    from litetune.bundle import BundleError

    shim, model = toy
    contract = replace(a_contract(), decision={"section": SECTION_NAME})

    with pytest.raises(BundleError, match="contract already holds a decision section"):
        _bundled(tmp_path, shim, model, contract=contract)
    assert not (tmp_path / "bundle").exists(), "refused before anything was written"


# ---------------------------------------------------------------------------
# The CLI's cross-checks of the decision it was handed
# ---------------------------------------------------------------------------


def _patch_section_env(monkeypatch, shim):
    from litetune import envs

    runner = ShimEnv(shim)
    monkeypatch.setattr(
        envs.StageEnv, "run", lambda self, argv, timeout=None, env=None: runner.run(argv, timeout)
    )
    monkeypatch.setattr(envs.StageEnv, "provision", lambda self, events=None, force=False: None)


def test_the_cli_gives_a_manifest_with_no_model_digest_no_section(
    toy, tmp_path, monkeypatch, capsys
):
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)

    code = main(_bundle_argv(tmp_path, model, _decision_manifest(tmp_path)))

    captured = capsys.readouterr()
    assert code == 4, captured.out
    assert "records no sha256 for the file it measured" in captured.err
    assert "use it with:" not in captured.out
    assert not (tmp_path / "bundle").exists()


def test_the_cli_gives_a_failed_verify_no_section_and_prints_no_call(
    toy, tmp_path, monkeypatch, capsys
):
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    manifest = _decision_manifest(tmp_path, sha_of(model), status="failed_gate")

    code = main(_bundle_argv(tmp_path, model, manifest))

    captured = capsys.readouterr()
    assert code == 1, captured
    # The summary's own line on stdout, not the limitation that repeats its reason,
    # and the check on stderr, from the event stream.
    assert "decision section withheld — verify's status is failed_gate" in captured.out
    assert "✗ decision section — verify's status is failed_gate" in captured.err
    assert "bundle: failed_gate" in captured.err
    assert "use it with:" not in captured.out + captured.err
    assert not _has_section(tmp_path / "bundle" / model.name)


CERTIFIED_FIT = {
    "rule": "error_budget",
    "abstain_below": 0.78,
    "certification": {"rows": 350, "answered": 300, "errors": 6},
}


@pytest.mark.parametrize("status", ["passed", "inconclusive", "failed_gate"])
def test_an_error_budget_payload_without_a_threshold_is_refused_whatever_the_status(
    toy, tmp_path, monkeypatch, capsys, status
):
    """Verify certified no threshold: there is no decision to bundle, not one without abstention."""
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    uncertified = {**PAYLOAD, "abstain_rule": "error_budget", "abstain_below": None}
    fit = {**CERTIFIED_FIT, "abstain_below": None}
    manifest = _decision_manifest(
        tmp_path, sha_of(model), status=status, payload=uncertified, fit=fit
    )

    code = main(_bundle_argv(tmp_path, model, manifest))

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert code == 4, out
    assert "carries no abstain threshold" in out
    assert "prepare --calibration-size" in out
    assert not (tmp_path / "bundle" / model.name).exists()  # refused before bundling


@pytest.mark.parametrize("status", ["passed", "inconclusive"])
def test_a_threshold_verified_before_certification_is_refused(
    toy, tmp_path, monkeypatch, capsys, status
):
    """A manifest written before #163: the error-budget threshold carries no certification."""
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    payload = {**PAYLOAD, "abstain_rule": "error_budget"}
    fit = {k: v for k, v in CERTIFIED_FIT.items() if k != "certification"}
    manifest = _decision_manifest(tmp_path, sha_of(model), status=status, payload=payload, fit=fit)

    code = main(_bundle_argv(tmp_path, model, manifest))

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert code == 4, out
    assert "verified before thresholds were certified" in out
    assert "run verify again" in out
    assert not (tmp_path / "bundle" / model.name).exists()  # refused before bundling


def test_a_certified_error_budget_threshold_is_bundled(toy, tmp_path, monkeypatch, capsys):
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    payload = {**PAYLOAD, "abstain_rule": "error_budget"}
    manifest = _decision_manifest(tmp_path, sha_of(model), payload=payload, fit=CERTIFIED_FIT)

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 0, capsys.readouterr().out
    assert _has_section(tmp_path / "bundle" / model.name)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        ("failed_smoke", 1),
        ("failed_gate", 1),
        ("unmeasured", 3),
        ("failed_harness", 4),
        ("error", 4),
    ],
)
def test_the_cli_exits_with_the_status_verify_recorded_when_it_withholds_the_section(
    toy, tmp_path, monkeypatch, capsys, status, code
):
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    manifest = _decision_manifest(tmp_path, sha_of(model), status=status)

    assert main(_bundle_argv(tmp_path, model, manifest)) == code
    out = capsys.readouterr().out
    assert f"status: {status}" in out
    assert "use it with:" not in out
    assert not _has_section(tmp_path / "bundle" / model.name)


def test_the_cli_refuses_a_status_that_overrides_a_failed_decision_verify(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model), status="failed_gate")

    code = main(_bundle_argv(tmp_path, model, manifest, "--status", "passed"))

    err = capsys.readouterr().err
    assert code == 4
    # Refused before the decision's own rule is reached: no bundle takes a better status than
    # verify recorded (`test_cli.test_status_cannot_better_the_verify_manifest`).
    assert "--status passed: verify recorded failed_gate" in err
    assert not (tmp_path / "bundle").exists()


def test_the_cli_refuses_any_status_given_beside_a_decision_manifest(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model), status="passed")

    code = main(_bundle_argv(tmp_path, model, manifest, "--status", "passed"))

    assert code == 4
    assert "--status does not replace it" in capsys.readouterr().err


def test_the_cli_refuses_a_decision_manifest_that_records_no_status(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model))
    doc = json.loads(manifest.read_text())
    del doc["status"]
    manifest.write_text(json.dumps(doc), encoding="utf-8")

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 4
    assert "the verify manifest records no status" in capsys.readouterr().err
    assert not (tmp_path / "bundle").exists()


def test_the_cli_refuses_a_decision_for_a_model_that_was_not_trained_runtime_rendered(
    toy, tmp_path, capsys
):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model))

    code = main(_bundle_argv(tmp_path, model, manifest, "--prompt-mode", "prerendered"))

    assert code == 4
    err = capsys.readouterr().err
    assert "prompt mode is prerendered" in err
    assert "tune trains a decision only in runtime_rendered" in err
    assert not (tmp_path / "bundle").exists()


def test_the_cli_refuses_a_section_whose_decision_is_not_the_one_the_manifest_names(
    toy, tmp_path, capsys
):
    from litetune.cli import main

    _, model = toy
    other = "sha256:" + "1" * 64
    manifest = _decision_manifest(tmp_path, sha_of(model), decision_sha256=other)

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 4
    err = capsys.readouterr().err
    digest = decision_of_section(PAYLOAD).digest()
    assert digest in err and other in err and "the verify manifest" in err
    assert not (tmp_path / "bundle").exists()


def test_the_cli_refuses_a_section_whose_decision_is_not_the_one_the_run_trained(
    toy, tmp_path, capsys
):
    from litetune.cli import main

    _, model = toy
    digest = decision_of_section(PAYLOAD).digest()
    manifest = _decision_manifest(tmp_path, sha_of(model), decision_sha256=digest)
    other = "sha256:" + "2" * 64
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"prompt_mode": "runtime_rendered", "decision_sha256": other}),
        encoding="utf-8",
    )

    code = main(_bundle_argv(tmp_path, model, manifest, "--train-metrics", str(metrics)))

    assert code == 4
    err = capsys.readouterr().err
    assert digest in err and other in err and str(metrics) in err


def test_the_cli_refuses_a_decision_manifest_that_records_no_digest(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model), decision_sha256=None)

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 4
    assert "the verify manifest records no decision digest" in capsys.readouterr().err
    assert not (tmp_path / "bundle").exists()


def test_the_cli_refuses_metrics_from_a_run_that_trained_no_decision(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = _decision_manifest(tmp_path, sha_of(model))
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"prompt_mode": "runtime_rendered", "decision_sha256": None}),
        encoding="utf-8",
    )

    code = main(_bundle_argv(tmp_path, model, manifest, "--train-metrics", str(metrics)))

    assert code == 4
    assert f"{metrics} records no decision digest" in capsys.readouterr().err


def test_the_cli_bundles_a_decision_whose_digests_all_agree(toy, tmp_path, monkeypatch, capsys):
    from litetune.cli import main

    shim, model = toy
    _patch_section_env(monkeypatch, shim)
    digest = decision_of_section(PAYLOAD).digest()
    manifest = _decision_manifest(tmp_path, sha_of(model), decision_sha256=digest)
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"prompt_mode": "runtime_rendered", "decision_sha256": digest}),
        encoding="utf-8",
    )

    code = main(_bundle_argv(tmp_path, model, manifest, "--train-metrics", str(metrics)))

    assert code == 0, capsys.readouterr().out
    assert _has_section(tmp_path / "bundle" / model.name)


def test_a_decision_manifest_with_no_section_is_refused_with_a_sentence(toy, tmp_path, capsys):
    from litetune.cli import main

    _, model = toy
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "litetune.verify/1",
                "status": "failed_harness",
                "model": {"sha256": sha_of(model)},
                "scorer": {"name": SCORER},
                "decision": {"decision": {"question": "Q?"}},
                "limitations": [],
            }
        )
    )

    code = main(_bundle_argv(tmp_path, model, manifest))

    assert code == 4
    assert "carries no decision section" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The section script
# ---------------------------------------------------------------------------

_ITEMS = '[{"key": e["key"], "value": e["value"]} for e in s.get("additional_metadata", [])]'
TOY_LOSSY = TOY_BUILDER.replace(
    f"        items = {_ITEMS}",
    f'        items = [] if s["section_type"] == "TFLiteModel" else {_ITEMS}',
)


def test_a_rebuild_that_loses_a_sections_metadata_is_refused_by_the_round_trip(toy):
    assert TOY_LOSSY != TOY_BUILDER
    shim, bundle = toy
    (shim / "litert_lm_builder" / "litertlm_builder.py").write_text(TOY_LOSSY)
    original = bundle.read_bytes()

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert not written.written
    assert "unpacks to something else" in str(written.reason)
    assert bundle.read_bytes() == original


@pytest.mark.parametrize("size", [16, 30])
def test_a_file_cut_inside_its_header_gets_the_cut_file_sentence_not_a_struct_error(toy, size):
    shim, bundle = toy
    bundle.write_bytes(bundle.read_bytes()[:size])

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert not written.written
    assert "cut short inside its header" in str(written.reason)
    assert "struct" not in str(written.reason)


def test_the_script_reads_the_header_end_where_the_builders_constant_says(toy):
    shim, bundle = toy
    real = struct.unpack("<Q", bundle.read_bytes()[24:32])[0]
    # The toy's bytes 16..24 are zero, so a script that reads where the builder
    # says reads a header end of 0; one that reads a literal 24 reads `real`.
    (shim / "litert_lm_builder" / "litertlm_core.py").write_text(
        "HEADER_END_LOCATION_BYTE_OFFSET = 16\n" + TOY_CORE
    )

    written = write_section(bundle, PAYLOAD, env=ShimEnv(shim))

    assert written.report["header_end_before"] == 0 != real


class RaisingEnv:
    name = "export"

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def provision(self, events=None, force: bool = False):
        return None

    def run(self, argv, timeout=None, env=None):
        raise self.error


def test_a_timeout_keeps_the_end_of_the_childs_stderr(tmp_path):
    stderr = "x" * 5000 + "\nthe last thing it said"
    env = RaisingEnv(subprocess.TimeoutExpired(["python"], 7, stderr=stderr))

    written = write_section(tmp_path / "m.litertlm", PAYLOAD, env=env, timeout=7)

    assert not written.written
    assert "no result after 7 s (timeout)" in str(written.reason)
    assert "the last thing it said" in str(written.reason)
    assert len(str(written.reason)) < 2300, "the tail is bounded"


def test_a_timeout_with_stderr_as_bytes_keeps_it_too(tmp_path):
    env = RaisingEnv(subprocess.TimeoutExpired(["python"], 7, stderr=b"unpacking\n"))

    written = write_section(tmp_path / "m.litertlm", PAYLOAD, env=env)

    assert "unpacking" in str(written.reason)


def test_a_missing_interpreter_is_a_failed_write_not_an_exception(tmp_path):
    env = RaisingEnv(FileNotFoundError(2, "No such file or directory", "python"))

    written = write_section(tmp_path / "m.litertlm", PAYLOAD, env=env)

    assert not written.written
    assert "could not be started" in str(written.reason)
    assert "FileNotFoundError" in str(written.reason)


# ---------------------------------------------------------------------------
# The Dart call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "literal"),
    [
        ("café", "'caf\\u{E9}'"),
        ("a b", "'a\\u{2028}b'"),
        ("a\nb", "'a\\u{A}b'"),
        ("\U0001f600", "'\\u{1F600}'"),
        ("it's $5 \\", "'it\\'s \\$5 \\\\'"),
    ],
)
def test_a_character_that_is_not_printable_ascii_is_written_as_a_dart_code_point(text, literal):
    assert dart_string(text) == literal


def test_the_printed_call_survives_splitlines_whatever_the_ids_hold():
    payload = {
        "question": "Où\u2028?",
        "options": [
            {"id": "café", "description": "a b"},
            {"id": "x y\u0085z"},
        ],
    }

    call = dart_call(payload)

    assert call.isascii()
    assert call.splitlines() == [
        "final decider = await model.createDecider(",
        "  question: 'O\\u{F9}\\u{2028}?',",
        "  options: [DeciderOption('caf\\u{E9}'), DeciderOption('x\\u{2028}y\\u{85}z')],",
        "  calibration: const InferenceDeciderCalibration.fromModel(),",
        ");",
    ]
