"""
Unit tests for swarm intelligence algorithms.

Tests PSO, ACO, FA, and AFSA on standard benchmark functions.
"""

import math
import random
import unittest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm_oracle.core import (
    ParticleSwarmOptimizer,
    AntColonyOptimizer,
    FireflyOptimizer,
    ArtificialFishSwarm,
    SwarmOracle,
)


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

def sphere(x):
    """Sphere function: f(x) = sum(x_i^2). Minimum at x=0, f(0)=0."""
    return sum(xi ** 2 for xi in x)


def sum_abs(x):
    """Sum of absolute values: f(x) = sum(|x_i|). Minimum at x=0, f(0)=0."""
    return sum(abs(xi) for xi in x)


def constant_fn(x):
    """Constant function for edge case testing."""
    return 42.0


# ===========================================================================
# PSO Tests
# ===========================================================================

class TestPSO(unittest.TestCase):
    """Tests for Particle Swarm Optimization."""

    def test_pso_finds_minimum_on_sphere(self):
        """PSO should find a good approximation of the sphere minimum."""
        random.seed(42)
        pso = ParticleSwarmOptimizer(num_particles=20, max_iter=50)
        result = pso.optimize(sphere, [(-10, 10), (-10, 10)], minimize=True)
        self.assertIsInstance(result, dict)
        self.assertIn("best_position", result)
        self.assertIn("best_fitness", result)
        self.assertIn("history", result)
        self.assertLess(result["best_fitness"], 1.0)
        self.assertEqual(len(result["best_position"]), 2)
        self.assertEqual(len(result["history"]), 51)  # initial + 50 iterations

    def test_pso_maximize(self):
        """PSO should work in maximization mode."""
        random.seed(42)
        pso = ParticleSwarmOptimizer(num_particles=20, max_iter=30)
        result = pso.optimize(
            lambda x: -(x[0] ** 2 + x[1] ** 2),
            [(-10, 10), (-10, 10)],
            minimize=False,
        )
        self.assertGreater(result["best_fitness"], -1.0)

    def test_pso_single_dimension(self):
        """PSO should work with 1D problems."""
        random.seed(42)
        pso = ParticleSwarmOptimizer(num_particles=10, max_iter=30)
        result = pso.optimize(lambda x: x[0] ** 2, [(-5, 5)], minimize=True)
        self.assertLess(result["best_fitness"], 0.5)
        self.assertEqual(len(result["best_position"]), 1)

    def test_pso_high_dimension(self):
        """PSO should work with higher dimensions."""
        random.seed(42)
        dim = 5
        bounds = [(-5, 5)] * dim
        pso = ParticleSwarmOptimizer(num_particles=30, max_iter=50)
        result = pso.optimize(sphere, bounds, minimize=True)
        self.assertLess(result["best_fitness"], 5.0)
        self.assertEqual(len(result["best_position"]), dim)

    def test_pso_history_improves(self):
        """PSO history should generally improve (decrease for minimization)."""
        random.seed(42)
        pso = ParticleSwarmOptimizer(num_particles=20, max_iter=30)
        result = pso.optimize(sphere, [(-10, 10), (-10, 10)], minimize=True)
        # First value should be worse (higher) than last
        self.assertGreater(result["history"][0], result["history"][-1])

    def test_pso_constant_function(self):
        """PSO should handle constant objective functions gracefully."""
        random.seed(42)
        pso = ParticleSwarmOptimizer(num_particles=10, max_iter=10)
        result = pso.optimize(constant_fn, [(-10, 10)], minimize=True)
        self.assertAlmostEqual(result["best_fitness"], 42.0)


# ===========================================================================
# ACO Tests
# ===========================================================================

class TestACO(unittest.TestCase):
    """Tests for Ant Colony Optimization."""

    def test_aco_finds_minimum_on_sphere(self):
        """ACO should find a reasonable approximation of the sphere minimum."""
        random.seed(42)
        aco = AntColonyOptimizer(num_ants=15, max_iter=50)
        result = aco.optimize(sphere, [(-10, 10), (-10, 10)], minimize=True)
        self.assertIsInstance(result, dict)
        self.assertIn("best_position", result)
        self.assertIn("best_fitness", result)
        self.assertIn("history", result)
        self.assertLess(result["best_fitness"], 5.0)

    def test_aco_maximize(self):
        """ACO should work in maximization mode."""
        random.seed(42)
        aco = AntColonyOptimizer(num_ants=15, max_iter=30)
        result = aco.optimize(
            lambda x: -(x[0] ** 2 + x[1] ** 2),
            [(-10, 10), (-10, 10)],
            minimize=False,
        )
        self.assertGreater(result["best_fitness"], -5.0)

    def test_aco_single_dimension(self):
        """ACO should work with 1D problems."""
        random.seed(42)
        aco = AntColonyOptimizer(num_ants=10, max_iter=30)
        result = aco.optimize(lambda x: x[0] ** 2, [(-5, 5)], minimize=True)
        self.assertLess(result["best_fitness"], 2.0)

    def test_aco_history_length(self):
        """ACO history should have correct length."""
        random.seed(42)
        aco = AntColonyOptimizer(num_ants=10, max_iter=20)
        result = aco.optimize(sphere, [(-10, 10)], minimize=True)
        self.assertEqual(len(result["history"]), 21)  # initial + 20 iterations


# ===========================================================================
# FA Tests
# ===========================================================================

class TestFA(unittest.TestCase):
    """Tests for Firefly Algorithm."""

    def test_fa_finds_minimum_on_sphere(self):
        """FA should find a reasonable approximation of the sphere minimum."""
        random.seed(42)
        fa = FireflyOptimizer(num_fireflies=15, max_iter=50)
        result = fa.optimize(sphere, [(-10, 10), (-10, 10)], minimize=True)
        self.assertIsInstance(result, dict)
        self.assertIn("best_position", result)
        self.assertIn("best_fitness", result)
        self.assertIn("history", result)
        self.assertLess(result["best_fitness"], 5.0)

    def test_fa_maximize(self):
        """FA should work in maximization mode."""
        random.seed(42)
        fa = FireflyOptimizer(num_fireflies=15, max_iter=30)
        result = fa.optimize(
            lambda x: -(x[0] ** 2 + x[1] ** 2),
            [(-10, 10), (-10, 10)],
            minimize=False,
        )
        self.assertGreater(result["best_fitness"], -5.0)

    def test_fa_single_dimension(self):
        """FA should work with 1D problems."""
        random.seed(42)
        fa = FireflyOptimizer(num_fireflies=10, max_iter=30)
        result = fa.optimize(lambda x: x[0] ** 2, [(-5, 5)], minimize=True)
        self.assertLess(result["best_fitness"], 2.0)

    def test_fa_history_length(self):
        """FA history should have correct length."""
        random.seed(42)
        fa = FireflyOptimizer(num_fireflies=10, max_iter=20)
        result = fa.optimize(sphere, [(-10, 10)], minimize=True)
        self.assertEqual(len(result["history"]), 21)


# ===========================================================================
# AFSA Tests
# ===========================================================================

class TestAFSA(unittest.TestCase):
    """Tests for Artificial Fish Swarm Algorithm."""

    def test_afsa_finds_minimum_on_sphere(self):
        """AFSA should find a reasonable approximation of the sphere minimum."""
        random.seed(42)
        afsa = ArtificialFishSwarm(num_fish=15, max_iter=50)
        result = afsa.optimize(sphere, [(-10, 10), (-10, 10)], minimize=True)
        self.assertIsInstance(result, dict)
        self.assertIn("best_position", result)
        self.assertIn("best_fitness", result)
        self.assertIn("history", result)
        self.assertLess(result["best_fitness"], 5.0)

    def test_afsa_maximize(self):
        """AFSA should work in maximization mode."""
        random.seed(42)
        afsa = ArtificialFishSwarm(num_fish=15, max_iter=30)
        result = afsa.optimize(
            lambda x: -(x[0] ** 2 + x[1] ** 2),
            [(-10, 10), (-10, 10)],
            minimize=False,
        )
        self.assertGreater(result["best_fitness"], -5.0)

    def test_afsa_single_dimension(self):
        """AFSA should work with 1D problems."""
        random.seed(42)
        afsa = ArtificialFishSwarm(num_fish=10, max_iter=30)
        result = afsa.optimize(lambda x: x[0] ** 2, [(-5, 5)], minimize=True)
        self.assertLess(result["best_fitness"], 2.0)

    def test_afsa_history_length(self):
        """AFSA history should have correct length."""
        random.seed(42)
        afsa = ArtificialFishSwarm(num_fish=10, max_iter=20)
        result = afsa.optimize(sphere, [(-10, 10)], minimize=True)
        self.assertEqual(len(result["history"]), 21)


# ===========================================================================
# SwarmOracle Engine Tests
# ===========================================================================

class TestSwarmOracle(unittest.TestCase):
    """Tests for the SwarmOracle main engine."""

    def test_run_single_pso(self):
        """Engine should run a single algorithm."""
        random.seed(42)
        engine = SwarmOracle()
        result = engine.run_single("pso", sphere, [(-10, 10), (-10, 10)])
        self.assertIn("best_fitness", result)
        self.assertLess(result["best_fitness"], 5.0)

    def test_run_single_unknown_algorithm(self):
        """Engine should raise ValueError for unknown algorithms."""
        engine = SwarmOracle()
        with self.assertRaises(ValueError):
            engine.run_single("unknown", sphere, [(-10, 10)])

    def test_run_all(self):
        """Engine should run all algorithms."""
        random.seed(42)
        engine = SwarmOracle()
        results = engine.run_all(sphere, [(-10, 10), (-10, 10)])
        self.assertIn("pso", results)
        self.assertIn("aco", results)
        self.assertIn("fa", results)
        self.assertIn("afsa", results)
        for name, result in results.items():
            self.assertIn("best_fitness", result)
            self.assertLess(result["best_fitness"], 10.0)

    def test_benchmark(self):
        """Engine should benchmark all algorithms."""
        random.seed(42)
        engine = SwarmOracle()
        stats = engine.benchmark(sphere, [(-10, 10), (-10, 10)], num_runs=2)
        for name, stat in stats.items():
            self.assertIn("best_fitness", stat)
            self.assertIn("worst_fitness", stat)
            self.assertIn("avg_fitness", stat)
            self.assertIn("best_position", stat)
            self.assertEqual(stat["num_runs"], 2)

    def test_engine_with_config(self):
        """Engine should accept configuration."""
        random.seed(42)
        config = {"pso": {"num_particles": 10, "max_iter": 20}}
        engine = SwarmOracle(config)
        result = engine.run_single("pso", sphere, [(-10, 10)])
        self.assertIn("best_fitness", result)


if __name__ == "__main__":
    unittest.main()
