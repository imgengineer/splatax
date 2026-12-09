# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Every name in the ``__all__`` of a public splatax module has an API reference entry.

The Sphinx sources are parsed statically, so this check runs on CPU without Sphinx. A name is
documented when an ``auto*`` directive documents the same object under the same name, possibly
through another public module that re-exports it. A module listed in ``__all__`` is documented
when a page declares it with ``.. py:module::``. Whether the entries render is checked by
``sphinx-build -W`` in the Docs workflow.
"""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path

import pytest

import splatax

DOCS = Path(__file__).resolve().parents[1] / "docs"
PACKAGE = Path(splatax.__file__).resolve().parent
# GPU kernel packages, documented through the operators that dispatch to them.
KERNEL_PACKAGES = {"kernels", "pallas", "cuda"}
DIRECTIVE = re.compile(
    r"^\s*\.\. (?:py:)?(currentmodule|module|autofunction|autoclass|autodata|autoexception)"
    r"::\s*([\w.]+)",
    re.MULTILINE,
)


def public_modules():
    """Import every module outside private and GPU kernel packages."""
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts and (parts[0] in KERNEL_PACKAGES or any(p.startswith("_") for p in parts)):
            continue
        yield importlib.import_module(".".join(("splatax", *parts)))


def api_entries(source: str) -> tuple[set[tuple[str, str]], set[str]]:
    """Return the ``(module, name)`` targets and the modules declared in one Sphinx tree."""
    targets, modules = set(), set()
    for page in sorted((DOCS / source).rglob("*.rst")):
        current = None
        for kind, target in DIRECTIVE.findall(page.read_text(encoding="utf-8")):
            if kind in ("currentmodule", "module"):
                current = target
                if kind == "module":
                    modules.add(target)
            elif "." in target:
                targets.add(tuple(target.rsplit(".", 1)))
            else:
                assert current, f"{page}: {target} precedes any module directive"
                targets.add((current, target))
    return targets, modules


@pytest.mark.parametrize("source", ["source", "source_en"])
def test_every_public_name_has_an_api_entry(source):
    targets, modules = api_entries(source)
    documented = {}
    for module, name in targets:
        documented.setdefault(name, []).append(getattr(importlib.import_module(module), name))
    missing = []
    for module in public_modules():
        for name in getattr(module, "__all__", ()):
            if name.startswith("_") and not name.startswith("__"):
                continue  # private by naming convention, even when exported
            obj = getattr(module, name)
            if inspect.ismodule(obj):
                found = obj.__name__ in modules
            else:
                found = any(entry is obj for entry in documented.get(name, ()))
            if not found:
                missing.append(f"{module.__name__}.{name}")
    assert not missing, f"docs/{source} lacks {len(missing)} entries:\n" + "\n".join(missing)


def test_chinese_and_english_api_entries_match():
    assert api_entries("source") == api_entries("source_en")
