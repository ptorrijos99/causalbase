################
Cumulant methods
################

The functions behind :class:`~causalbase.lingam.RCD`. Each takes the
statistics, not the data, except :func:`~causalbase.lingam.rcd_exact`.
``Cumulants`` and ``MomentSums`` are the dictionaries they pass around,
``Pruning`` and ``LambdaSelection`` the values of the estimator's options of
the same names.

.. currentmodule:: causalbase

Causal order
============

.. autosummary::
   :toctree: generated/
   :template: function.rst

   lingam.rcd
   lingam.rcd_exact
   lingam.exact_order

.. autosummary::
   :toctree: generated/
   :template: class.rst

   lingam.RCDResult

Statistics
==========

.. autosummary::
   :toctree: generated/
   :template: function.rst

   lingam.moment_sums
   lingam.cumulants_from_sums
   lingam.tau_matrix_3rd
   lingam.tau_matrix_4th

Coefficients
============

.. autosummary::
   :toctree: generated/
   :template: function.rst

   lingam.estimate_b_from_cov
   lingam.estimate_b_lasso_from_cov
