# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Autodoc adjustments shared by the Chinese and English Sphinx configurations."""

from __future__ import annotations

from sphinx.util.docstrings import prepare_docstring

# Docstring math that reStructuredText misreads as markup: ``|x|`` as a substitution reference
# and ``*S`` as emphasis. Each fragment is rendered as an inline literal instead. A fragment no
# longer matches once its docstring is rewritten in the source, and can then be removed here.
MATH_FRAGMENTS = (
    "sign(x) * log1p(|x|)",
    "sign(y) * expm1(|y|)",
    "2 * acos(clamp(|dot(q1n, q2n)|, 0, 1))",
    "|pred| > eps",
    "|gt| > eps",
    "relu(|positions| - cuboid_dims / 2)",
    "||M - I_{r x c}||_F",
    "(B, r*c, *S)",
)


def quote_math_fragments(app, what, name, obj, options, lines):
    """Render the fragments in ``MATH_FRAGMENTS`` as inline literals."""
    for i, line in enumerate(lines):
        for fragment in MATH_FRAGMENTS:
            line = line.replace(fragment, f"``{fragment}``")
        lines[i] = line


def drop_inherited_data_docstrings(app, what, name, obj, options, lines):
    """Drop the docstring that a module-level constant or alias inherits from its type.

    Without a ``#:`` comment, autodoc would describe ``DEFAULT_NUM_WORKERS = 4`` with the
    docstring of ``int``, and a ``dict[str, ...]`` alias with the docstring of ``dict``.
    """
    doc = getattr(obj, "__doc__", None)
    if what == "data" and doc and lines == prepare_docstring(doc):
        lines.clear()


def setup(app):
    # Run before sphinx.ext.napoleon (priority 500) so that both see the raw docstring.
    app.connect("autodoc-process-docstring", quote_math_fragments, priority=400)
    app.connect("autodoc-process-docstring", drop_inherited_data_docstrings, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
