# python compile.py build_ext --inplace
from setuptools import setup
from Cython.Build import cythonize
setup(
    ext_modules = cythonize(["worker.py"], compiler_directives={'language_level' : "3"})
)