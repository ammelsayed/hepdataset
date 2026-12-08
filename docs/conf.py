"""Sphinx configuration for the hepdataset documentation."""

import sys
from pathlib import Path

# The package is not installed on the documentation build machine, so the
# sources are read straight from the checkout. Only the docstrings matter here.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

project = "hepdataset"
author = "A.M.M. Elsayed and Y. Wu"
copyright = "2026, A.M.M. Elsayed"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

# Pages are Markdown, reStructuredText is accepted for the generated API pages.
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# MyST options. dollar math is enabled so formulas can be written inline.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
]
myst_heading_anchors = 3

# ROOT and Delphes are absent from the build machine. Modules that import them
# would abort the build, so the imports are replaced by stubs while autodoc
# reads the docstrings.
autodoc_mock_imports = ["ROOT"]
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}

html_theme = "sphinx_rtd_theme"
html_title = "hepdataset"