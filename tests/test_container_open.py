"""`container.open_plain` on every platform, Windows included: no stand-in docker here."""

from __future__ import annotations

import os

from litetune import container


def test_a_plain_file_opens_in_binary_where_the_os_has_the_flag(tmp_path, monkeypatch):
    plain = tmp_path / "report.json"
    plain.write_text("{}\n", encoding="utf-8")
    seen: list[int] = []
    real = os.open
    monkeypatch.setattr(container.os, "O_BINARY", 0x8000, raising=False)

    def spy(path, flags, *rest):
        seen.append(flags)
        return real(path, flags & ~0x8000, *rest)

    monkeypatch.setattr(container.os, "open", spy)
    with container.open_plain(plain) as handle:
        assert handle.read() == "{}\n"
    assert seen and seen[0] & 0x8000
