"""scripts/outdated_pins.py: what counts as newer, and which pins it reads."""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path

import pytest
from packaging.version import Version

_PATH = Path(__file__).parent.parent / "scripts" / "outdated_pins.py"
_spec = importlib.util.spec_from_file_location("outdated_pins", _PATH)
assert _spec is not None and _spec.loader is not None
outdated = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(outdated)

TODAY = dt.date(2026, 12, 20)


@pytest.mark.parametrize(
    ("pinned", "listed", "kind"),
    [
        ("2.4.1", {"2.4.1": "2026-12-01", "2.5.0": "2026-12-17"}, "newer"),
        ("0.9.0", {"0.9.0": "2026-12-01", "0.10.0": "2026-12-02"}, "newer"),
        ("1.0.0", {"1.0.0": "2026-12-01", "1.1.0rc1": "2026-12-02"}, "current"),
        ("1.0.0.dev1", {"1.0.0.dev1": "2026-12-01", "1.0.0.dev2": "2026-12-02"}, "newer"),
        ("0.10.1", {"0.10.0": "2026-09-01", "0.10.1": "2026-10-08"}, "quiet"),
        ("0.10.1", {"0.10.1": "2026-12-08"}, "current"),
    ],
)
def test_verdict(pinned, listed, kind):
    out = {Version(v): day for v, day in listed.items()}
    assert outdated.verdict(pinned, out, TODAY)[0] == kind


def test_it_reads_every_stage_environments_pins():
    found = outdated.pins()
    assert {"vla", "vla-sim"} <= set(found[("lerobot", "0.7.1")])
    assert found[("hf-libero", "0.1.6")] == [
        "vla-sim",
        "vla-groot-sim",
        "vla-pi05-sim",
        "vla-pi05-sim-cuda",
    ]
    # The CUDA sets swap onnxruntime for onnxruntime-gpu at the same version.
    assert set(found[("onnxruntime-gpu", "1.32.0")]) >= {"vla-pi05-cuda", "vla-pi05-sim-cuda"}


def test_a_yanked_release_is_not_listed(monkeypatch):
    import io
    import json

    files = {"1.0": [{"upload_time": "2026-01-01T00:00:00", "yanked": False}]}
    files["2.0"] = [{"upload_time": "2026-02-01T00:00:00", "yanked": True}]
    reply = io.BytesIO(json.dumps({"releases": files}).encode())
    monkeypatch.setattr(outdated.urllib.request, "urlopen", lambda *a, **k: reply)
    assert outdated.releases("x") == {Version("1.0"): "2026-01-01"}


def test_an_unknown_argument_is_refused_before_anything_is_read(monkeypatch):
    monkeypatch.setattr(outdated, "releases", lambda name: pytest.fail("read PyPI"))
    with pytest.raises(SystemExit) as stop:
        outdated.main(["--alll"])
    assert stop.value.code == 2
