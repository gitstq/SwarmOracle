"""
Unit tests for utility functions.

Tests data loading, normalization, math helpers, and random seed management.
"""

import math
import random
import unittest
import sys
import os
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm_oracle.utils import (
    set_global_seed,
    get_global_seed,
    load_csv,
    load_json,
    load_data,
    min_max_normalize,
    z_score_normalize,
    normalize_features,
    euclidean_distance,
    manhattan_distance,
    mean,
    std_dev,
    median,
    clamp,
    sigmoid,
    mse,
    mae,
    accuracy,
    generate_random_vector,
    vec_add,
    vec_sub,
    vec_scale,
    vec_dot,
    vec_length,
)
from swarm_oracle.config import Config, DEFAULT_CONFIG


# ===========================================================================
# Seed management
# ===========================================================================

class TestSeedManagement(unittest.TestCase):
    """Tests for random seed management."""

    def test_set_and_get_seed(self):
        set_global_seed(42)
        self.assertEqual(get_global_seed(), 42)

    def test_seed_reproducibility(self):
        set_global_seed(123)
        a = random.random()
        set_global_seed(123)
        b = random.random()
        self.assertEqual(a, b)


# ===========================================================================
# Data loading
# ===========================================================================

class TestDataLoading(unittest.TestCase):
    """Tests for data loading functions."""

    def test_load_csv(self):
        """load_csv should correctly parse CSV files."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("name,age,score\n")
            fh.write("Alice,30,95.5\n")
            fh.write("Bob,25,87.0\n")
            fh.write("Charlie,35,92.3\n")
            tmp_path = fh.name

        try:
            data = load_csv(tmp_path)
            self.assertEqual(len(data), 3)
            self.assertEqual(data[0]["name"], "Alice")
            self.assertEqual(data[0]["age"], "30")
            self.assertEqual(data[1]["score"], "87.0")
        finally:
            os.unlink(tmp_path)

    def test_load_csv_no_header(self):
        """load_csv should work without headers."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("1,2,3\n")
            fh.write("4,5,6\n")
            tmp_path = fh.name

        try:
            data = load_csv(tmp_path, has_header=False)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[0], ["1", "2", "3"])
        finally:
            os.unlink(tmp_path)

    def test_load_json(self):
        """load_json should correctly parse JSON files."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            json.dump({"key": "value", "num": 42}, fh)
            tmp_path = fh.name

        try:
            data = load_json(tmp_path)
            self.assertEqual(data["key"], "value")
            self.assertEqual(data["num"], 42)
        finally:
            os.unlink(tmp_path)

    def test_load_data_csv(self):
        """load_data should auto-detect CSV."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("a,b\n1,2\n")
            tmp_path = fh.name

        try:
            data = load_data(tmp_path)
            self.assertEqual(len(data), 1)
        finally:
            os.unlink(tmp_path)

    def test_load_data_json(self):
        """load_data should auto-detect JSON."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            json.dump([1, 2, 3], fh)
            tmp_path = fh.name

        try:
            data = load_data(tmp_path)
            self.assertEqual(data, [1, 2, 3])
        finally:
            os.unlink(tmp_path)

    def test_load_data_unsupported(self):
        """load_data should raise ValueError for unsupported formats."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".xyz", delete=False, encoding="utf-8"
        ) as fh:
            fh.write("some data\n")
            tmp_path = fh.name

        try:
            with self.assertRaises(ValueError):
                load_data(tmp_path)
        finally:
            os.unlink(tmp_path)


# ===========================================================================
# Normalization
# ===========================================================================

class TestNormalization(unittest.TestCase):
    """Tests for normalization functions."""

    def test_min_max_normalize(self):
        """min_max_normalize should scale values to [0, 1]."""
        data = [1.0, 3.0, 5.0, 7.0, 9.0]
        result = min_max_normalize(data)
        self.assertAlmostEqual(result[0], 0.0)
        self.assertAlmostEqual(result[-1], 1.0)
        self.assertAlmostEqual(result[2], 0.5)

    def test_min_max_normalize_constant(self):
        """min_max_normalize should handle constant values."""
        data = [5.0, 5.0, 5.0]
        result = min_max_normalize(data)
        for v in result:
            self.assertAlmostEqual(v, 0.5)

    def test_min_max_normalize_empty(self):
        """min_max_normalize should handle empty list."""
        result = min_max_normalize([])
        self.assertEqual(result, [])

    def test_z_score_normalize(self):
        """z_score_normalize should produce zero-mean, unit-std data."""
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = z_score_normalize(data)
        m = mean(result)
        s = std_dev(result)
        self.assertAlmostEqual(m, 0.0, places=10)
        self.assertAlmostEqual(s, 1.0, places=10)

    def test_z_score_normalize_constant(self):
        """z_score_normalize should handle constant values."""
        data = [5.0, 5.0, 5.0]
        result = z_score_normalize(data)
        for v in result:
            self.assertAlmostEqual(v, 0.0)

    def test_normalize_features(self):
        """normalize_features should normalize columns independently."""
        features = [[1, 10], [2, 20], [3, 30]]
        result = normalize_features(features, method="minmax")
        self.assertAlmostEqual(result[0][0], 0.0)
        self.assertAlmostEqual(result[2][0], 1.0)
        self.assertAlmostEqual(result[0][1], 0.0)
        self.assertAlmostEqual(result[2][1], 1.0)

    def test_normalize_features_empty(self):
        """normalize_features should handle empty input."""
        result = normalize_features([])
        self.assertEqual(result, [])


# ===========================================================================
# Math utilities
# ===========================================================================

class TestMathUtilities(unittest.TestCase):
    """Tests for math utility functions."""

    def test_euclidean_distance(self):
        """Euclidean distance should be correct."""
        d = euclidean_distance([0, 0], [3, 4])
        self.assertAlmostEqual(d, 5.0)

    def test_euclidean_distance_zero(self):
        """Distance from point to itself should be zero."""
        d = euclidean_distance([1, 2, 3], [1, 2, 3])
        self.assertAlmostEqual(d, 0.0)

    def test_manhattan_distance(self):
        """Manhattan distance should be correct."""
        d = manhattan_distance([0, 0], [3, 4])
        self.assertAlmostEqual(d, 7.0)

    def test_mean(self):
        """Mean should be computed correctly."""
        self.assertAlmostEqual(mean([1, 2, 3, 4, 5]), 3.0)
        self.assertAlmostEqual(mean([]), 0.0)

    def test_std_dev(self):
        """Standard deviation should be computed correctly."""
        self.assertAlmostEqual(std_dev([2, 4, 4, 4, 5, 5, 7, 9]), 2.0, places=1)

    def test_median(self):
        """Median should be computed correctly."""
        self.assertAlmostEqual(median([1, 3, 5]), 3.0)
        self.assertAlmostEqual(median([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(median([]), 0.0)

    def test_clamp(self):
        """Clamp should constrain values to range."""
        self.assertAlmostEqual(clamp(5, 0, 10), 5.0)
        self.assertAlmostEqual(clamp(-1, 0, 10), 0.0)
        self.assertAlmostEqual(clamp(15, 0, 10), 10.0)

    def test_sigmoid(self):
        """Sigmoid should produce values in (0, 1)."""
        self.assertAlmostEqual(sigmoid(0), 0.5, places=5)
        self.assertGreater(sigmoid(100), 0.99)
        self.assertLess(sigmoid(-100), 0.01)

    def test_mse(self):
        """MSE should be computed correctly."""
        actual = [1, 2, 3]
        predicted = [1, 3, 3]
        self.assertAlmostEqual(mse(actual, predicted), 1.0 / 3.0)

    def test_mse_empty(self):
        """MSE should return inf for empty lists."""
        self.assertEqual(mse([], []), float("inf"))

    def test_mae(self):
        """MAE should be computed correctly."""
        actual = [1, 2, 3]
        predicted = [2, 2, 5]
        self.assertAlmostEqual(mae(actual, predicted), 1.0)

    def test_accuracy(self):
        """Accuracy should be computed correctly."""
        actual = [1, 0, 1, 1, 0]
        predicted = [1, 0, 0, 1, 1]
        self.assertAlmostEqual(accuracy(actual, predicted), 0.6)

    def test_accuracy_empty(self):
        """Accuracy should return 0 for empty lists."""
        self.assertEqual(accuracy([], []), 0.0)


# ===========================================================================
# Vector operations
# ===========================================================================

class TestVectorOperations(unittest.TestCase):
    """Tests for vector utility functions."""

    def test_generate_random_vector(self):
        """generate_random_vector should produce values within bounds."""
        random.seed(42)
        bounds = [(-1, 1), (0, 10), (-5, 5)]
        vec = generate_random_vector(bounds)
        self.assertEqual(len(vec), 3)
        for i, (lo, hi) in enumerate(bounds):
            self.assertGreaterEqual(vec[i], lo)
            self.assertLessEqual(vec[i], hi)

    def test_vec_add(self):
        """Vector addition should be correct."""
        result = vec_add([1, 2, 3], [4, 5, 6])
        self.assertEqual(result, [5, 7, 9])

    def test_vec_sub(self):
        """Vector subtraction should be correct."""
        result = vec_sub([4, 5, 6], [1, 2, 3])
        self.assertEqual(result, [3, 3, 3])

    def test_vec_scale(self):
        """Vector scaling should be correct."""
        result = vec_scale([1, 2, 3], 2.0)
        self.assertEqual(result, [2.0, 4.0, 6.0])

    def test_vec_dot(self):
        """Dot product should be correct."""
        result = vec_dot([1, 2, 3], [4, 5, 6])
        self.assertEqual(result, 32)

    def test_vec_length(self):
        """Vector length should be correct."""
        result = vec_length([3, 4])
        self.assertAlmostEqual(result, 5.0)


# ===========================================================================
# Config
# ===========================================================================

class TestConfig(unittest.TestCase):
    """Tests for configuration management."""

    def test_default_config(self):
        """Default config should have all required keys."""
        config = Config()
        self.assertIsNotNone(config.get("pso"))
        self.assertIsNotNone(config.get("aco"))
        self.assertIsNotNone(config.get("fa"))
        self.assertIsNotNone(config.get("afsa"))

    def test_get_dotted_key(self):
        """get should support dotted key access."""
        config = Config()
        val = config.get("pso.num_particles")
        self.assertEqual(val, 30)

    def test_set_dotted_key(self):
        """set should support dotted key access."""
        config = Config()
        config.set("pso.num_particles", 50)
        self.assertEqual(config.get("pso.num_particles"), 50)

    def test_update(self):
        """update should deep-merge dicts."""
        config = Config()
        config.update({"pso": {"num_particles": 100}})
        self.assertEqual(config.get("pso.num_particles"), 100)
        # Other values should remain
        self.assertEqual(config.get("pso.max_iter"), 100)

    def test_validate_good_config(self):
        """Valid config should pass validation."""
        config = Config()
        config.validate()  # Should not raise

    def test_validate_bad_config(self):
        """Invalid config should raise ValueError."""
        config = Config()
        config.set("pso.num_particles", 1)
        with self.assertRaises(ValueError):
            config.validate()

    def test_from_dict(self):
        """from_dict should create config from dict."""
        config = Config.from_dict({"pso": {"num_particles": 50}})
        self.assertEqual(config.get("pso.num_particles"), 50)

    def test_to_dict(self):
        """to_dict should return a copy."""
        config = Config()
        d = config.to_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("pso", d)
        # Modifying the copy should not affect the original
        d["pso"]["num_particles"] = 999
        self.assertNotEqual(config.get("pso.num_particles"), 999)

    def test_from_json(self):
        """from_json should load config from JSON file."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as fh:
            json.dump({"pso": {"num_particles": 77}}, fh)
            tmp_path = fh.name

        try:
            config = Config.from_json(tmp_path)
            self.assertEqual(config.get("pso.num_particles"), 77)
        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
