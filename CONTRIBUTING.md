# Contributing to litetune

Issues and pull requests welcome; the README says which measurements are most
wanted.

Run the checks with `pytest`, `ruff check`, `ruff format --check` and a bare
`mypy`, as CI runs it: it checks `tests/` too.

`scripts/ci-local.sh` runs what CI runs on Linux, on the platform CI runs it
on: the two interpreters, 3.12 and 3.13, in Linux containers, then the wheel job. CI's macOS
job needs a Mac with uv 0.10.6; the script's header gives its commands. It needs podman or
`ENGINE=docker`, and writes nothing to your working tree. Worth the minute
before sending anything that touches processes, signals or paths — a green
suite on macOS and a red CI run happened on the same commit twice, because
`os.waitid` is absent from CPython there before 3.13 and the same test took a
different branch on each.
