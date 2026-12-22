.. _api:

#############
API reference
#############

Everything listed here is public. Modules, functions, methods and attributes
whose names start with an underscore, and names a module does not list in its
``__all__``, are implementation details and may change without notice.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Estimators
      :link: api/estimators
      :link-type: doc

      ``GES``, ``XGES``, ``OrderSearch``, ``FLOP``, ``HillClimbing``,
      ``ExactSearch``, ``RCD``, ``PC``, ``CDNOD`` and ``FCI``: hyperparameters in
      the constructor, ``fit`` to learn.

   .. grid-item-card:: Search functions
      :link: api/searches
      :link-type: doc

      The functions behind the estimators, which take a score object, and the
      building blocks of the order searches.

   .. grid-item-card:: Constraint-based search
      :link: api/constraint
      :link-type: doc

      ``pc``, ``cdnod`` and ``fci``, the functions behind the estimators, and the
      conditional independence tests they take.

   .. grid-item-card:: Scores
      :link: api/scores
      :link-type: doc

      BDeu, BDs, BIC, the Gaussian BIC, BGe and the mixed BIC, and the interface a new score
      implements.

   .. grid-item-card:: Resampling
      :link: api/resampling
      :link-type: doc

      ``Bootstrap``: how often each edge comes back when the rows are drawn
      again.

   .. grid-item-card:: Causal effects
      :link: api/effects
      :link-type: doc

      What to adjust for, and how much one variable changes another, in a graph
      or in a class of them.

   .. grid-item-card:: Cumulant methods
      :link: api/lingam
      :link-type: doc

      The functions behind ``RCD``, for linear models with non-Gaussian noise.

   .. grid-item-card:: Data and networks
      :link: api/data
      :link-type: doc

      Datasets, the benchmark networks, and reading and sampling networks.

   .. grid-item-card:: Graphs and metrics
      :link: api/graphs
      :link-type: doc

      DAGs, PDAGs and PAGs, and the distances between a learned graph and the true
      one.

   .. grid-item-card:: Figures
      :link: api/plot
      :link-type: doc

      Learned networks drawn against the truth, and how searches improve.

   .. grid-item-card:: Exceptions
      :link: api/exceptions
      :link-type: doc

      What causalbase raises, and what each derives from.

.. toctree::
   :hidden:
   :maxdepth: 2

   api/estimators
   api/searches
   api/constraint
   api/scores
   api/resampling
   api/effects
   api/lingam
   api/data
   api/graphs
   api/plot
   api/exceptions

Stability
=========

causalbase follows `semantic versioning <https://semver.org/>`_ from 1.0.0;
before that, a minor release may change the API, and the changelog says how.
From 1.0.0, within a major version, the names listed here keep their
signatures and meaning. What a minor release may still change is the exact
structure learned when two operators or two orders score the same up to
rounding, since a faster kernel may sum the same terms in another order; such
changes are listed in the changelog. The score of a given structure on given
data does not change beyond rounding.

The score objects cache what they compute and are not safe to share between
threads; use one per thread, or processes.
