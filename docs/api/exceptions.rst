##########
Exceptions
##########

A cycle in a DAG, reading an estimator's results before ``fit`` and an effect
that the graph does not determine raise a
:class:`~causalbase.exceptions.CausalBaseError`, which also derives from the
built-in exception a caller would expect. An invalid argument or input raises
``ValueError`` (or ``ConfigurationError``, which is one), and the wrong kind
of input ``TypeError``.

.. currentmodule:: causalbase

.. autosummary::
   :toctree: generated/
   :template: class.rst

   exceptions.CausalBaseError
   exceptions.ConfigurationError
   exceptions.CycleError
   exceptions.NotFittedError
   exceptions.NotIdentifiedError
