#######################
Constraint-based search
#######################

The functions behind :class:`~causalbase.constraint.PC`,
:class:`~causalbase.constraint.CDNOD` and :class:`~causalbase.constraint.FCI`, and the conditional independence tests
they take. ``CITest`` is the interface a test of one's own implements;
``make_ci_test`` builds a test by the names in ``CI_TESTS``.

.. currentmodule:: causalbase

.. autosummary::
   :toctree: generated/
   :template: function.rst

   constraint.pc
   constraint.cdnod
   constraint.fci
   constraint.make_ci_test

.. autosummary::
   :toctree: generated/
   :template: class.rst

   constraint.PCResult
   constraint.CDNODResult
   constraint.FCIResult
   constraint.CITest
   constraint.CITestResult
   constraint.FisherZ
   constraint.ChiSquare
   constraint.GSquare
   constraint.MixedTest
   constraint.DSeparation
