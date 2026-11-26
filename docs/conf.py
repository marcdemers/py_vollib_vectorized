# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import re
import sys
import datetime
import tomllib
sys.path.insert(0, os.path.abspath('..'))


# -- Project information -----------------------------------------------------

project = 'py_vollib_vectorized'
copyright = '{}, Marc Demers'.format(datetime.datetime.now().year)
author = 'Marc Demers'

# The full version, including alpha/beta/rc tags
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Cargo.toml'), 'rb') as manifest:
    release = tomllib.load(manifest)['package']['version']
version = release


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc'
]

autodoc_type_aliases = {'IntoExpr': 'IntoExpr', 'Model': 'Model'}

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

html_theme_options = {
    'collapse_navigation': True,
    'prev_next_buttons_location': 'both',
    'style_external_links': True
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']


class TypeAliasNames:
    """
    Sphinx prints an alias of `autodoc_type_aliases` that is part of a union, as in `IntoExpr | None`,
    as `TypeAliasForwardRef('IntoExpr')`. This puts the name of the alias back into the signatures.
    """

    unresolved = re.compile(r"TypeAliasForwardRef\('([^']+)'\)")

    @classmethod
    def restore(cls, _app, _what, _name, _obj, _options, signature, return_annotation):
        if signature is None:
            return None
        return tuple(cls.unresolved.sub(r"\1", text or '') for text in (signature, return_annotation))


def setup(app):
    app.add_css_file('theme.css')
    app.connect('autodoc-process-signature', TypeAliasNames.restore)
