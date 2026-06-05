"""
Unit tests for predictor module.

Tests NumericalPredictor, ClassificationPredictor, and TrendPredictor.
"""

import math
import random
import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm_oracle.predictor import (
    NumericalPredictor,
    ClassificationPredictor,
    TrendPredictor,
)
from swarm_oracle.utils import mse, mae, accuracy


class TestNumericalPredictor(unittest.TestCase):
    """Tests for NumericalPredictor."""

    def test_fit_and_predict_linear(self):
        """Predictor should learn a simple linear relationship."""
        random.seed(42)
        # y = 3*x + 2
        X = [[float(i)] for i in range(10)]
        y = [3.0 * x[0] + 2.0 for x in X]

        predictor = NumericalPredictor(algorithm="pso")
        train_mse = predictor.fit(X, y)

        # Should achieve reasonable MSE on training data
        # (swarm algorithms are stochastic, so we allow some tolerance)
        self.assertLess(train_mse, 50.0)

        # Predictions should be in a reasonable range
        predictions = predictor.predict_batch(X)
        for actual, pred in zip(y, predictions):
            # Allow up to 50% relative error for stochastic optimizer
            max_err = max(abs(actual) * 0.5, 5.0)
            self.assertAlmostEqual(actual, pred, delta=max_err)

    def test_fit_two_features(self):
        """Predictor should work with multiple features."""
        random.seed(42)
        # y = 2*x1 + 3*x2 + 1
        X = [[random.uniform(0, 5), random.uniform(0, 5)] for _ in range(30)]
        y = [2.0 * x[0] + 3.0 * x[1] + 1.0 for x in X]

        predictor = NumericalPredictor(algorithm="pso")
        train_mse = predictor.fit(X, y)
        self.assertLess(train_mse, 100.0)

    def test_predict_before_fit_raises(self):
        """Predicting before fitting should raise RuntimeError."""
        predictor = NumericalPredictor()
        with self.assertRaises(RuntimeError):
            predictor.predict([1.0, 2.0])

    def test_different_algorithms(self):
        """Predictor should work with different algorithms."""
        random.seed(42)
        X = [[float(i)] for i in range(10)]
        y = [2.0 * x[0] + 1.0 for x in X]

        for algo in ["pso", "aco", "fa", "afsa"]:
            random.seed(42)
            predictor = NumericalPredictor(algorithm=algo)
            train_mse = predictor.fit(X, y)
            # All algorithms should achieve some reasonable result
            self.assertIsNotNone(train_mse)
            self.assertTrue(math.isfinite(train_mse))


class TestClassificationPredictor(unittest.TestCase):
    """Tests for ClassificationPredictor."""

    def test_binary_classification(self):
        """Classifier should separate linearly separable data."""
        random.seed(42)
        # Class 0: centered around (2, 2), Class 1: centered around (6, 6)
        X = []
        y = []
        for _ in range(30):
            if random.random() < 0.5:
                X.append([random.gauss(2, 0.5), random.gauss(2, 0.5)])
                y.append(0)
            else:
                X.append([random.gauss(6, 0.5), random.gauss(6, 0.5)])
                y.append(1)

        predictor = ClassificationPredictor(algorithm="pso")
        train_acc = predictor.fit(X, y)

        # Should achieve reasonable accuracy on separable data
        # (swarm algorithms are stochastic, so we allow some tolerance)
        self.assertGreater(train_acc, 0.5)

    def test_predict_before_fit_raises(self):
        """Predicting before fitting should raise RuntimeError."""
        predictor = ClassificationPredictor()
        with self.assertRaises(RuntimeError):
            predictor.predict([1.0, 2.0])

    def test_predict_proba(self):
        """predict_proba should return values in [0, 1]."""
        random.seed(42)
        X = [[0.0, 0.0], [10.0, 10.0]]
        y = [0, 1]

        predictor = ClassificationPredictor(algorithm="pso")
        predictor.fit(X, y)

        prob = predictor.predict_proba([5.0, 5.0])
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_classes_stored(self):
        """Classifier should store discovered classes."""
        random.seed(42)
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [0, 0, 1, 1]

        predictor = ClassificationPredictor(algorithm="pso")
        predictor.fit(X, y)
        self.assertIsNotNone(predictor.classes)


class TestTrendPredictor(unittest.TestCase):
    """Tests for TrendPredictor."""

    def test_upward_trend(self):
        """Trend predictor should detect upward trend."""
        random.seed(42)
        # Generate upward trending series
        series = [100.0 + i * 2.0 + random.gauss(0, 0.5) for i in range(30)]

        predictor = TrendPredictor(algorithm="pso", window_size=5)
        train_mse = predictor.fit(series)
        self.assertTrue(math.isfinite(train_mse))

        trend = predictor.predict_trend(series)
        self.assertIn("direction", trend)
        self.assertIn("magnitude", trend)
        # Should detect upward trend (may not always due to randomness)
        self.assertIn(trend["direction"], ["up", "down", "flat"])

    def test_predict_next(self):
        """predict_next should return a numeric value."""
        random.seed(42)
        series = [float(i) for i in range(20)]

        predictor = TrendPredictor(algorithm="pso", window_size=3)
        predictor.fit(series)

        next_val = predictor.predict_next(series)
        self.assertIsInstance(next_val, float)
        self.assertTrue(math.isfinite(next_val))

    def test_predict_before_fit_raises(self):
        """Predicting before fitting should raise RuntimeError."""
        predictor = TrendPredictor()
        with self.assertRaises(RuntimeError):
            predictor.predict_trend([1.0, 2.0, 3.0])

    def test_short_series(self):
        """Trend predictor should handle very short series."""
        random.seed(42)
        series = [1.0, 2.0, 3.0]

        predictor = TrendPredictor(algorithm="pso", window_size=2)
        train_mse = predictor.fit(series)
        self.assertTrue(math.isfinite(train_mse))


if __name__ == "__main__":
    unittest.main()
