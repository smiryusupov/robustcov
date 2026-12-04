Geometry, precision, and kernels API
====================================

Robust sparse precision matrices
--------------------------------

.. automodule:: robustcov.sparse_precision
   :members:
   :show-inheritance:

Geometry utilities
------------------

.. automodule:: robustcov.geometry
   :members:
   :show-inheritance:

Robust input metrics and kernels
--------------------------------

.. automodule:: robustcov.metrics
   :members:

.. automodule:: robustcov.kernels
   :members:

Scikit-learn kernel adapters
----------------------------

.. automodule:: robustcov.sklearn_kernels
   :members:

GPyTorch kernel adapters
------------------------

The adapters use a frozen full precision matrix and one scalar lengthscale per
GPyTorch batch. Standard ``batch_shape`` and ``diag=True`` calls are supported.
Per-feature ``ard_num_dims > 1`` is rejected: broadcasting a feature-lengthscale
vector over pairwise covariance entries can produce a nonsymmetric matrix.
Adding a different anisotropic parameterization would require a separately
documented model contract. The Matérn adapter accepts ``nu`` equal to 0.5, 1.5,
2.5 or positive infinity.

.. automodule:: robustcov.gpytorch_kernels
   :members:
