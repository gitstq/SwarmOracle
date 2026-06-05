"""
SwarmOracle - Lightweight Swarm Intelligence Prediction Engine

A zero-dependency Python CLI tool for numerical prediction,
classification, and trend analysis using swarm intelligence algorithms.
"""

__version__ = "1.0.0"
__author__ = "SwarmOracle Team"

from swarm_oracle.core import (
    ParticleSwarmOptimizer,
    AntColonyOptimizer,
    FireflyOptimizer,
    ArtificialFishSwarm,
    SwarmOracle,
)
from swarm_oracle.predictor import (
    NumericalPredictor,
    ClassificationPredictor,
    TrendPredictor,
)
from swarm_oracle.visualizer import TerminalVisualizer
from swarm_oracle.config import Config

__all__ = [
    "ParticleSwarmOptimizer",
    "AntColonyOptimizer",
    "FireflyOptimizer",
    "ArtificialFishSwarm",
    "SwarmOracle",
    "NumericalPredictor",
    "ClassificationPredictor",
    "TrendPredictor",
    "TerminalVisualizer",
    "Config",
]
