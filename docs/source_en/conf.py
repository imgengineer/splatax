# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for splatax English documentation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure CPU platform during doc builds so autodoc imports cleanly on GPU-less CI runners.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "docs" / "_ext"))

from splatax.version import __version__ as _splatax_version  # noqa: E402

# -- Project information -----------------------------------------------------

project = "splatax"
copyright = "2026, splatax contributors"
author = "splatax contributors"

version = _splatax_version if _splatax_version.isalpha() else f"v{_splatax_version}"
release = _splatax_version
language = "en"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.bibtex",
    "splatax_autodoc",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
}
intersphinx_disabled_domains = ["std"]

templates_path = ["../source/_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for autodoc / napoleon ------------------------------------------

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = ["cutlass", "cuda", "ncore"]
add_module_names = False

# -- Options for HTML output (Furo) ------------------------------------------

html_theme = "furo"
html_title = f"splatax {version}"
html_favicon = "../source/assets/splatax-mark.svg"
html_static_path = ["../source/assets"]
html_context = {"doc_lang": "en"}
html_theme_options = {
    "light_logo": "splatax-logo.svg",
    "dark_logo": "splatax-logo-dark.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/imgengineer/splatax/",
    "source_branch": "main",
    "source_directory": "docs/source_en/",
    "light_css_variables": {
        "color-brand-primary": "#0284C7",
        "color-brand-content": "#2563EB",
    },
    "dark_css_variables": {
        "color-brand-primary": "#38BDF8",
        "color-brand-content": "#60A5FA",
    },
}

# Ignore >>> and $ prompts when copying code
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# Citations
bibtex_bibfiles = ["../source/references.bib"]
bibtex_default_style = "unsrt"

# Suppress benign warnings from optional/mocked annotations & cross-references
suppress_warnings = ["myst.xref_missing"]
