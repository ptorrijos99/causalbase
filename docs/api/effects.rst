##############
Causal effects
##############

How much a variable changes when another is set to a value, given the causal
graph or a class of graphs, and which variables to adjust for. The
:doc:`algorithms </algorithms>` page says what the estimates assume.

.. currentmodule:: causalbase

.. autosummary::
   :toctree: generated/
   :template: function.rst

   effects.total_effect
   effects.possible_effects
   effects.adjustment_set
   effects.is_adjustment_set

.. autosummary::
   :toctree: generated/
   :template: class.rst

   effects.Effect
