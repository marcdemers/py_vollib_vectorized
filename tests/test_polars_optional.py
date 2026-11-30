import os
import subprocess
import sys

import pytest

import py_vollib_vectorized


class Interpreter:
    """A new interpreter that finds the packages this one finds."""

    without_polars = "import sys\nsys.modules['polars'] = None\n"

    @staticmethod
    def run(code):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment)
        assert completed.returncode == 0, completed.stderr
        return completed.stdout.strip()


class TestPolarsIsOptional:
    def test_importing_the_package_does_not_import_polars(self):
        assert Interpreter.run("import sys, py_vollib_vectorized; print('polars' in sys.modules)") == "False"

    def test_the_pandas_api_works_without_polars(self):
        code = Interpreter.without_polars + (
            "import py_vollib_vectorized\n"
            "print(py_vollib_vectorized.vectorized_black_scholes('c', 100.0, 90.0, 0.5, 0.01, 0.2, return_as='numpy'))"
        )
        expected = py_vollib_vectorized.vectorized_black_scholes("c", 100.0, 90.0, 0.5, 0.01, 0.2, return_as="numpy")
        assert Interpreter.run(code) == str(expected)

    def test_the_polars_module_says_how_to_install_polars(self):
        code = Interpreter.without_polars + (
            "try:\n"
            "    import py_vollib_vectorized.polars\n"
            "except ImportError as error:\n"
            "    print(error)"
        )
        message = Interpreter.run(code)
        assert "requires Polars" in message
        assert 'pip install "py_vollib_vectorized[polars]"' in message


class TestThePolarsModule:
    names = {
        "black", "black_scholes", "black_scholes_merton", "implied_volatility", "implied_volatility_black",
        "delta", "gamma", "theta", "rho", "vega", "all_greeks", "price_dataframe",
    }

    def test_star_import_exports_the_public_api(self):
        pytest.importorskip("polars")
        namespace = {}
        exec("from py_vollib_vectorized.polars import *", namespace)
        assert self.names == set(namespace) - {"__builtins__"}

    def test_importing_it_patches_vollib_like_the_package(self):
        pytest.importorskip("polars")
        code = "import py_vollib_vectorized.polars, vollib.black_scholes; print(vollib.black_scholes.black_scholes)"
        assert Interpreter.run(code) == "Vectorized implementation of <black_scholes(flag, S, K, t, r, sigma)>"

    def test_the_compiled_library_has_the_version_of_the_package(self):
        compiled = pytest.importorskip("py_vollib_vectorized._internal")
        assert compiled.__version__ == py_vollib_vectorized.__version__
