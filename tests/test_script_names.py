"""Every name a generated training script reads at module scope is defined there.

The scripts are assembled from text (`progress.PROGRESS_SCRIPT_SOURCE`,
`devices.MPS_SCRIPT_SOURCE`, ...) and run only inside a stage environment, so
a misspelt global -- in a progress line, say -- would surface as a NameError
hours into a run. `symtable` reads the scopes without running anything.
"""

from __future__ import annotations

import builtins
import symtable

import pytest

from litetune.embedding_tune import (
    _EMBED_IMAGE_MULTITASK_SCRIPT,
    _EMBED_IMAGE_SCRIPT,
    _EMBED_TRAIN_SCRIPT,
)
from litetune.tune import _TRAIN_SCRIPT

# Set by the interpreter for a script, not by the script.
_MODULE_DUNDERS = {"__file__", "__name__", "__doc__"}


def _undefined_globals(source: str, name: str) -> set[str]:
    top = symtable.symtable(source, name, "exec")
    defined = {
        symbol.get_name()
        for symbol in top.get_symbols()
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
    }
    known = defined | set(dir(builtins)) | _MODULE_DUNDERS
    missing: set[str] = set()

    def walk(table: symtable.SymbolTable) -> None:
        for symbol in table.get_symbols():
            if not symbol.is_referenced():
                continue
            at_top = table is top
            if (at_top or symbol.is_global()) and symbol.get_name() not in known:
                missing.add(f"{table.get_name()}: {symbol.get_name()}")
        for child in table.get_children():
            walk(child)

    walk(top)
    return missing


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("train_script.py", _TRAIN_SCRIPT),
        ("embed_train_script.py", _EMBED_TRAIN_SCRIPT),
        ("embed_image_train_script.py", _EMBED_IMAGE_SCRIPT),
        ("embed_image_multitask_train_script.py", _EMBED_IMAGE_MULTITASK_SCRIPT),
    ],
    # Named by the file alone: an id holding the source goes into the
    # PYTEST_CURRENT_TEST variable, which Windows refuses past 32767 characters.
    ids=lambda value: value if value.endswith(".py") else "",
)
def test_every_global_a_training_script_reads_is_defined(name, source):
    compile(source, name, "exec")
    assert _undefined_globals(source, name) == set()


def test_the_check_finds_an_undefined_global():
    source = "import json\n\ndef main():\n    return json.dumps(PROGRES_EVERY_S)\n"
    assert _undefined_globals(source, "s.py") == {"main: PROGRES_EVERY_S"}
