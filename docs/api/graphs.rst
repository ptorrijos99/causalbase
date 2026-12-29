##################
Graphs and metrics
##################

.. currentmodule:: causalbase

Graphs
======

``to_dot`` writes a graph for Graphviz, and ``to_networkx`` hands it to
networkx.

.. autosummary::
   :toctree: generated/
   :template: class.rst

   graph.DAG
   graph.PDAG
   graph.PAG

.. autosummary::
   :toctree: generated/
   :template: function.rst

   graph.dag_to_cpdag
   graph.dag_to_pag
   graph.moralize
   graph.mcs_order
   graph.fill_in
   graph.maximal_cliques
   graph.treewidth

Metrics
=======

.. autosummary::
   :toctree: generated/
   :template: function.rst

   metrics.shd
   metrics.shd_skeleton
   metrics.smhd
   metrics.smhd_graphs
   metrics.sid
   metrics.fsim
   metrics.smallest_fusion
   metrics.fusion
   metrics.fusion_order
   metrics.minimal_imap
   metrics.edge_scores
   metrics.compare_edges
   metrics.graph_record

.. autosummary::
   :toctree: generated/
   :template: class.rst

   metrics.EdgeScores
   metrics.EdgeComparison
   metrics.FsimResult
   metrics.FusionResult
