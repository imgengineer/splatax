# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Autodoc adjustments shared by the Chinese and English Sphinx configurations."""

from __future__ import annotations

from sphinx.util.docstrings import prepare_docstring


def drop_inherited_data_docstrings(app, what, name, obj, options, lines):
    """Drop the docstring that a module-level constant or alias inherits from its type.

    Without a ``#:`` comment, autodoc would describe ``__version__ = '0.1.1'`` with the
    docstring of ``str``, and a ``dict[str, ...]`` alias with the docstring of ``dict``.
    """
    doc = getattr(obj, "__doc__", None)
    if what == "data" and doc and lines == prepare_docstring(doc):
        lines.clear()


def setup(app):
    # Run before sphinx.ext.napoleon (priority 500) so that the check sees the raw docstring.
    app.connect("autodoc-process-docstring", drop_inherited_data_docstrings, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
