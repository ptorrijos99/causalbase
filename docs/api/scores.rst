######
Scores
######

``Score`` is the interface every search reads; a new score implements it,
usually by subclassing :class:`~causalbase.scores.FamilyScore`, which adds the
cache, the batching and the structure prior. ``Prior`` names the structure
priors of BDeu and BDs (``"bernoulli"`` and ``"tetrad"``), ``ScoreName`` the
scores ``make_score`` builds and ``CONTINUOUS_SCORES`` those of them that take
continuous data. Every search takes every score.

.. currentmodule:: causalbase

Score classes
=============

.. autosummary::
   :toctree: generated/
   :template: class.rst

   scores.Score
   scores.FamilyScore
   scores.BDeuScore
   scores.BICScore
   scores.GaussianBICScore
   scores.BGeScore
   scores.MixedBICScore

Functions
=========

.. autosummary::
   :toctree: generated/
   :template: function.rst

   scores.make_score
   scores.log_likelihood
