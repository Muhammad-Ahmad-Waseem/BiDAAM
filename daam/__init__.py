"""
daam - Forward Deep Attention Attribution Maps

A package for analyzing Stable Diffusion attention maps to understand
word-to-region attributions in generated images (forward direction).

Public API:
    - run_forward_daam: Analyze which regions a word contributed to
    - ForwardDAAMAnalyzer: Stateful analyzer for interactive applications
"""

__version__ = "0.1.0"

from .analysis.forward import run_forward_daam
from .ui.analyzer import ForwardDAAMAnalyzer

__all__ = [
    "run_forward_daam",
    "ForwardDAAMAnalyzer",
]
