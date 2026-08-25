import os
import re
import sys

import numpy as np
from setuptools import Extension

try:
    import torch
    from torch.utils.cpp_extension import CppExtension, CUDAExtension, BuildExtension, CUDA_HOME
except ImportError:
    torch = None
    CppExtension = None
    CUDAExtension = None
    BuildExtension = None
    CUDA_HOME = None

native_flags = ['/O2', '/arch:AVX2', '/fp:fast'] if sys.platform == 'win32' else [
    '-O3', '-mavx2', '-mfma', '-ffast-math']
extensions = [Extension('dtcwt._native', ['dtcwt/_native.c'],
                        include_dirs=[np.get_include()],
                        extra_compile_args=native_flags)]
if CppExtension is not None:
    torch_flags = ['/std:c++20'] if sys.platform == 'win32' else ['-std=c++20']
    if sys.platform == 'win32':
        torch_flags += ['/O2', '/arch:AVX2', '/fp:fast']
    else:
        torch_flags += ['-O3', '-mavx2', '-mfma', '-ffast-math']
    extensions.append(CppExtension('dtcwt._torch_native', ['dtcwt/_torch_native.cpp'],
                                   extra_compile_args=torch_flags))
    if CUDAExtension is not None and CUDA_HOME is not None and torch.version.cuda is not None:
        extensions.append(CUDAExtension(
            'dtcwt._torch_cuda',
            ['dtcwt/_torch_cuda.cpp', 'dtcwt/_torch_cuda_kernel.cu'],
            extra_compile_args={
                'cxx': torch_flags,
                'nvcc': ['-std=c++20', '--use_fast_math', '--allow-unsupported-compiler'],
            }))

from setuptools import setup, find_packages

# Utility function to read the README file.
# Used for the long_description.  It's nice, because now 1) we have a top level
# README file and 2) it's easier to type in the README file than to put a raw
# string in below ...
def read(fname):
    return open(os.path.join(os.path.dirname(__file__), fname)).read()

# Read metadata from version file
metadata_file = open(os.path.join(os.path.dirname(__file__), 'dtcwt', '_version.py')).read()
metadata = dict(re.findall("__([a-z]+)__ = '([^']+)'", metadata_file))

setup(
    name = 'dtcwt',
    version = metadata['version'],
    author = "Rich Wareham",
    author_email = "rich.dtcwt@richwareham.com",
    description = ("A port of the Dual-Tree Complex Wavelet Transform MATLAB toolbox."),
    license = "Free To Use But Restricted",
    keywords = "numpy, wavelet, complex wavelet, DT-CWT",
    url = "https://github.com/rjw57/dtcwt",
    packages=find_packages(exclude=["*.tests", "*.tests.*", "tests.*", "tests"]),
    ext_modules=extensions,
    cmdclass={'build_ext': BuildExtension} if BuildExtension is not None else {},
    long_description=read('README.rst'),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "License :: Free To Use But Restricted",
        "Programming Language :: Python :: 2",
        "Programming Language :: Python :: 3",
    ],
    package_data = {
        'dtcwt': ['data/*.npz',],
    },

    install_requires=[ 'numpy', 'scipy', 'six', ],

    extras_require={
        'docs': [ 'sphinx', 'docutils', 'matplotlib', 'ipython', ],
        'opencl': [ 'pyopencl', ],
        'torch': [ 'torch', ],
    },

    tests_require=[ 'coverage', 'pytest<8,>=7'],
)

# vim:sw=4:sts=4:et
