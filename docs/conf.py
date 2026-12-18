"""Sphinx configuration for the DeepEarth manual.

Build locally:  pip install -r docs/requirements.txt && sphinx-build -W docs docs/_build/html
"""
import os
import sys

sys.path.insert(0, os.path.abspath('..'))

project = 'deepearth'
author = 'Vivek Bhavsar'
copyright = '2026, Vivek Bhavsar'
try:
    import deepearth
    release = deepearth.__version__
except Exception:            # docs build without PETSc: read the version line
    import re
    with open(os.path.join('..', 'deepearth', '__init__.py')) as f:
        release = re.search(r'__version__ = "([^"]+)"', f.read()).group(1)
version = release

extensions = [
    'myst_parser',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_copybutton',
]
myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence', 'deflist']
myst_heading_anchors = 3
source_suffix = {'.md': 'markdown', '.rst': 'restructuredtext'}
exclude_patterns = ['_build', 'figures/*.md']

# The manual also builds where PETSc, MPI or gmsh are missing: mock only those.
def _missing(names):
    import importlib.util
    return [n for n in names if importlib.util.find_spec(n) is None]


autodoc_mock_imports = _missing(['petsc4py', 'mpi4py', 'gmsh', 'h5py'])
autodoc_member_order = 'bysource'
autodoc_default_options = {'members': True, 'undoc-members': False}

html_theme = 'furo'
html_title = f'deepearth {release}'
html_static_path = ['_static']
html_theme_options = {
    'source_repository': 'https://github.com/vbhavsar16/DeepEarth',
    'source_branch': 'main',
    'source_directory': 'docs/',
}
