:github_url: https://github.com/marcdemers/py_vollib_vectorized

The functions in the API are provided as a convenience to the user who would prefer not to use the :obj:`vollib` syntax.

API functions
=============

.. automodule:: py_vollib_vectorized.api
   :members:
   :undoc-members:
   :show-inheritance:

The patch of vollib
===================

Importing :obj:`py_vollib_vectorized` applies the patch, unless the environment variable ``PY_VOLLIB_VECTORIZED_PATCH_VOLLIB`` is ``0`` (see :doc:`../quick_start`).

.. autofunction:: py_vollib_vectorized.patch_vollib

.. autofunction:: py_vollib_vectorized.unpatch_vollib
