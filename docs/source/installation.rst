Installation
============

This repository requires Python 3.10 or later and PyTorch 2.1.2 or later (if using PyTorch 2.1.2–2.2.x, pin ``numpy<2`` for PyTorch NumPy interop and ``scipy_solver``; PyTorch 2.3+ supports NumPy 2.x). To install the latest release run:

.. code-block:: bash

    pip install flow-matching

Development
-----------

Install the package in editable mode with development tools:

.. code-block:: bash

    pip install -e ".[dev]"

Or create a conda environment with all required dependencies:

.. code-block:: bash

    conda env create -f environment.yml
    conda activate flow_matching
    pip install -e .

Install the pre-commit hooks so formatting and lint checks run on each commit:

.. code-block:: bash

    pre-commit install

Run the test suite locally:

.. code-block:: bash

    python -m unittest discover tests -v
