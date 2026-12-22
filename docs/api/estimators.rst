##########
Estimators
##########

Every estimator is importable from ``causalbase`` itself. Hyperparameters go
to the constructor, :meth:`fit` learns, and the results end in an underscore.
They share one interface: the score's parameters first (``criterion``
names the score), ``n_jobs`` and ``knowledge`` last, ``fit(X, initial_graph=None, interventions=None)``, and the
same results. Each runs a function listed under :doc:`searches`, which
returns a :class:`~causalbase.search.SearchResult`. :class:`~causalbase.constraint.PC`,
:class:`~causalbase.constraint.CDNOD` and :class:`~causalbase.constraint.FCI` take a conditional independence test
by name instead (``test``) and a significance level (``alpha``); their functions
are under :doc:`constraint`.

.. currentmodule:: causalbase

.. autosummary::
   :toctree: generated/
   :template: estimator.rst

   search.GES
   search.GIES
   search.XGES
   order.OrderSearch
   order.FLOP
   search.HillClimbing
   exact.ExactSearch
   lingam.RCD
   constraint.PC
   constraint.CDNOD
   constraint.FCI

Background knowledge
====================

.. autosummary::
   :toctree: generated/
   :template: class.rst

   Knowledge

Compilation
===========

.. autosummary::
   :toctree: generated/
   :template: function.rst

   compile_kernels
