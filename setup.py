# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import ast
import os

import setuptools

NAME = "flow_matching"
DESCRIPTION = "Flow Matching for Generative Modeling"
URL = "https://github.com/facebookresearch/flow_matching"
EMAIL = "ylipman@meta.com"
# Alphabetical
AUTHOR = ",".join(
    [
        "Brian Karrer",
        "David Lopez-Paz",
        "Heli Ben-Hamu",
        "Itai Gat",
        "Marton Havasi",
        "Matthew Le",
        "Neta Shaul",
        "Peter Holderrieth",
        "Ricky T.Q. Chen",
        "Yaron Lipman",
    ]
)
REQUIRES_PYTHON = ">=3.10.0"

_ROOT_DIR = os.path.dirname(os.path.realpath(__file__))


def _read_version(init_path: str) -> str:
    """Parse __version__ safely from AST without executing package source."""
    with open(init_path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=init_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, str):
                        raise ValueError(
                            f"__version__ must be a string literal, got {type(value).__name__}."
                        )
                    return value
    raise RuntimeError(f"Could not find __version__ assignment in {init_path}.")


VERSION = _read_version(os.path.join(_ROOT_DIR, "flow_matching", "__init__.py"))

readme_path = os.path.join(_ROOT_DIR, "README.md")

try:
    with open(readme_path, encoding="utf-8") as f:
        long_description = "\n" + f.read()
except FileNotFoundError:
    long_description = DESCRIPTION

if __name__ == "__main__":
    setuptools.setup(
        name=NAME,
        version=VERSION,
        description=DESCRIPTION,
        long_description=long_description,
        long_description_content_type="text/markdown",
        author=AUTHOR,
        author_email=EMAIL,
        python_requires=REQUIRES_PYTHON,
        url=URL,
        packages=setuptools.find_packages(include=["flow_matching", "flow_matching.*"]),
        extras_require={
            "dev": [
                "pre-commit",
                "black==26.10.1",
                "usort==1.0.4",
                "ufmt==2.3.0",
                "flake8==7.0.0",
                "pydoclint==0.5.9",
                "tqdm",
            ],
        },
        install_requires=["numpy", "torch", "torchdiffeq>=0.2.4"],
        license="CC-by-NC",
        classifiers=[
            # Trove classifiers
            # Full list: https://pypi.python.org/pypi?%3Aaction=list_classifiers
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
            "Programming Language :: Python :: 3 :: Only",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
            "Programming Language :: Python :: 3.13",
        ],
    )
