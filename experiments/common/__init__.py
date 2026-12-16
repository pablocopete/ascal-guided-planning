"""Helpers shared by the planners under ``experiments/`` and the baselines.

Importers put ``<repo>/experiments`` on ``sys.path`` and then ``import
common.<module>``. Note the direction: ``baselines/blind`` imports from here, so
the baseline depends on ``experiments/`` and not the reverse. That is deliberate
— the blind arm is our own implementation, not third-party code, and one shared
definition of how a benchmark instance is located matters more for
reproducibility than tree independence. The OLAM and NOAM wrappers do not import
from here at all; they only wrap their upstream clones.
"""
