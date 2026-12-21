################
Search functions
################

The function behind each score-based estimator. It takes a score object
instead of the data, so that one score can serve several searches and a
search can start where another ended, and returns a
:class:`~causalbase.search.SearchResult`.

.. currentmodule:: causalbase

Searches
========

.. autosummary::
   :toctree: generated/
   :template: function.rst

   search.ges
   search.xges
   order.order_search
   order.flop
   search.hill_climbing
   exact.exact_search

Results and knowledge
=====================

.. autosummary::
   :toctree: generated/
   :template: class.rst

   search.SearchResult
   search.Knowledge

Building blocks of the order searches
=====================================

.. autosummary::
   :toctree: generated/
   :template: class.rst

   order.OrderScorer
   order.OrderResult
   order.InsertionSearch
   order.IteratedLocalSearch
   order.ILSResult

.. autosummary::
   :toctree: generated/
   :template: function.rst

   order.pair_polish
