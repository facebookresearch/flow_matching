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
AUTHOR = ", ".join(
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
    version = None
    for node in tree.body:
        value_node = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets
            ):
                value_node = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__version__"
            and node.value is not None
        ):
            value_node = node.value
        if value_node is not None:
            parsed = ast.literal_eval(value_node)
            if not isinstance(parsed, str) or not parsed.strip():
                raise ValueError(
                    "__version__ must be a non-empty string literal, "
                    f"got {parsed!r}."
                )
            version = parsed
    if version is None:
        raise RuntimeError(f"Could not find __version__ assignment in {init_path}.")
    return version


VERSION = _read_version(os.path.join(_ROOT_DIR, "flow_matching", "__init__.py"))

readme_path = os.path.join(_ROOT_DIR, "README.md")

try:
    with open(readme_path, encoding="utf-8") as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = DESCRIPTION

PROJECT_URLS = {
    "Homepage": URL,
    "Documentation": "https://facebookresearch.github.io/flow_matching/",
    "Repository": URL,
    "Changelog": f"{URL}/blob/main/CHANGELOG.md",
    "Issue Tracker": f"{URL}/issues",
    "Paper": "https://arxiv.org/abs/2412.06264",
}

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
    project_urls=PROJECT_URLS,
    keywords=[
        "flow matching",
        "generative modeling",
        "pytorch",
        "ode",
        "sde",
        "riemannian",
        "discrete flow matching",
        "optimal transport",
    ],
    packages=setuptools.find_packages(include=["flow_matching", "flow_matching.*"]),
    package_data={"flow_matching": ["py.typed"]},
    extras_require={
        "dev": [
            "pre-commit",
            "black==26.10.1",
            "usort==1.0.4",
            "ufmt==2.3.0",
            "flake8==7.0.0",
            "pydoclint==0.5.9",
            "mypy",
            "pytest",
            "coverage",
            "ruff",
            "tqdm",
        ],
    },
    install_requires=["numpy", "torch>=2.1.2", "torchdiffeq>=0.2.4"],
    license="CC-by-NC",
    classifiers=[
        # Trove classifiers
        # Full list: https://pypi.python.org/pypi?%3Aaction=list_classifiers
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Typing :: Typed",
    ],
)
