"""
Predictor module for SwarmOracle.

Provides three predictor types:
- NumericalPredictor: Regression / numerical prediction
- ClassificationPredictor: Classification prediction
- TrendPredictor: Trend analysis and direction prediction

All predictors use swarm intelligence algorithms to find optimal model
parameters. Data can be loaded from CSV or JSON files.
"""

import math
import random
import json
import os

from swarm_oracle.core import SwarmOracle
from swarm_oracle.utils import (
    load_csv,
    load_json,
    load_data,
    min_max_normalize,
    z_score_normalize,
    normalize_features,
    mean,
    mse,
    mae,
    accuracy,
    sigmoid,
    clamp,
)


# ===========================================================================
# Numerical Predictor (Regression)
# ===========================================================================

class NumericalPredictor:
    """
    Numerical predictor using swarm intelligence for regression.

    Models the relationship: y = w0 + w1*x1 + w2*x2 + ... + wn*xn
    Uses swarm algorithms to find optimal weights that minimize prediction error.
    """

    def __init__(self, algorithm="pso", config=None):
        """
        Initialize numerical predictor.

        Args:
            algorithm: Which swarm algorithm to use ('pso', 'aco', 'fa', 'afsa').
            config: Optional Config instance.
        """
        self.algorithm = algorithm
        self.engine = SwarmOracle(config)
        self.weights = None
        self.bias = None
        self.feature_min = None
        self.feature_max = None
        self.target_min = None
        self.target_max = None

    def _linear_model(self, params, X_row):
        """Compute linear model output: bias + sum(w_i * x_i)."""
        bias = params[0]
        weights = params[1:]
        result = bias
        for i, x in enumerate(X_row):
            if i < len(weights):
                result += weights[i] * x
        return result

    def _objective_fn(self, params, X, y):
        """MSE objective function for optimization."""
        n = len(X)
        if n == 0:
            return float("inf")
        total_error = 0.0
        for i in range(n):
            predicted = self._linear_model(params, X[i])
            total_error += (predicted - y[i]) ** 2
        return total_error / n

    def fit(self, X, y, num_features=None):
        """
        Fit the model to training data.

        Args:
            X: List of feature vectors (list of lists).
            y: List of target values.
            num_features: Number of features (inferred if None).

        Returns:
            Training MSE.
        """
        if num_features is None:
            num_features = len(X[0]) if X else 0

        # Normalize features and store normalization parameters
        X_norm = normalize_features(X, method="minmax")
        # Store per-feature min/max for prediction normalization
        num_features_actual = len(X[0]) if X else 0
        self.feature_min = []
        self.feature_max = []
        for col_idx in range(num_features_actual):
            col_vals = [row[col_idx] for row in X]
            self.feature_min.append(min(col_vals))
            self.feature_max.append(max(col_vals))

        # Normalize targets
        self.target_min = min(y)
        self.target_max = max(y)
        if self.target_max == self.target_min:
            y_norm = [0.0 for _ in y]
        else:
            y_norm = [(v - self.target_min) / (self.target_max - self.target_min) for v in y]

        # Bounds: [bias, w1, w2, ..., wn]
        bounds = [(-10.0, 10.0)] + [(-10.0, 10.0) for _ in range(num_features)]

        # Create closure for objective
        def objective(params):
            return self._objective_fn(params, X_norm, y_norm)

        result = self.engine.run_single(self.algorithm, objective, bounds, minimize=True)

        self.weights = result["best_position"][1:]
        self.bias = result["best_position"][0]

        # Compute training MSE on original scale
        predictions = [self.predict(x) for x in X]
        return mse(y, predictions)

    def predict(self, X_row):
        """
        Predict a single value.

        Args:
            X_row: Feature vector (list of floats).

        Returns:
            Predicted value (on original scale).
        """
        if self.weights is None or self.bias is None:
            raise RuntimeError("Model has not been trained. Call fit() first.")

        # Normalize input using stored feature min/max
        n = len(X_row)
        x_norm = []
        for i in range(n):
            if i < len(self.feature_min):
                rng = self.feature_max[i] - self.feature_min[i]
                if rng > 0:
                    x_norm.append((X_row[i] - self.feature_min[i]) / rng)
                else:
                    x_norm.append(0.0)
            else:
                x_norm.append(X_row[i])

        # Compute prediction in normalized space
        raw = self.bias + sum(w * x for w, x in zip(self.weights, x_norm))

        # Denormalize
        if self.target_max != self.target_min:
            return raw * (self.target_max - self.target_min) + self.target_min
        return self.target_min

    def predict_batch(self, X):
        """
        Predict multiple values.

        Args:
            X: List of feature vectors.

        Returns:
            List of predicted values.
        """
        return [self.predict(row) for row in X]


# ===========================================================================
# Classification Predictor
# ===========================================================================

class ClassificationPredictor:
    """
    Classification predictor using swarm intelligence.

    Models a logistic regression-like classifier:
    P(class=1) = sigmoid(w0 + w1*x1 + w2*x2 + ... + wn*xn)

    Uses swarm algorithms to find optimal weights that maximize accuracy.
    """

    def __init__(self, algorithm="pso", config=None):
        """
        Initialize classification predictor.

        Args:
            algorithm: Which swarm algorithm to use.
            config: Optional Config instance.
        """
        self.algorithm = algorithm
        self.engine = SwarmOracle(config)
        self.weights = None
        self.bias = None
        self.classes = None
        self.threshold = 0.5
        self.feature_min = None
        self.feature_max = None

    def _objective_fn(self, params, X, y):
        """
        Cross-entropy-like loss for binary classification.

        Uses a simplified log-loss to guide optimization.
        """
        n = len(X)
        if n == 0:
            return float("inf")
        total_loss = 0.0
        eps = 1e-10
        for i in range(n):
            z = params[0]
            for j in range(len(X[i])):
                if j + 1 < len(params):
                    z += params[j + 1] * X[i][j]
            p = sigmoid(z)
            p = clamp(p, eps, 1.0 - eps)
            # Binary cross-entropy
            total_loss += -(y[i] * math.log(p) + (1 - y[i]) * math.log(1 - p))
        return total_loss / n

    def fit(self, X, y, num_features=None):
        """
        Fit the classifier to training data.

        Args:
            X: List of feature vectors.
            y: List of class labels (will be binarized to 0/1).

        Returns:
            Training accuracy.
        """
        if num_features is None:
            num_features = len(X[0]) if X else 0

        # Binarize labels
        unique_classes = sorted(set(y))
        self.classes = unique_classes
        if len(unique_classes) > 2:
            # For multi-class, use one-vs-rest with first class as positive
            y_bin = [1.0 if v == unique_classes[-1] else 0.0 for v in y]
        else:
            y_bin = [1.0 if v == unique_classes[-1] else 0.0 for v in y]

        # Normalize features and store normalization parameters
        X_norm = normalize_features(X, method="minmax")
        num_features_actual = len(X[0]) if X else 0
        self.feature_min = []
        self.feature_max = []
        for col_idx in range(num_features_actual):
            col_vals = [row[col_idx] for row in X]
            self.feature_min.append(min(col_vals))
            self.feature_max.append(max(col_vals))

        # Bounds
        bounds = [(-5.0, 5.0)] + [(-5.0, 5.0) for _ in range(num_features)]

        def objective(params):
            return self._objective_fn(params, X_norm, y_bin)

        result = self.engine.run_single(self.algorithm, objective, bounds, minimize=True)

        self.weights = result["best_position"][1:]
        self.bias = result["best_position"][0]

        # Compute training accuracy
        predictions = [self.predict(x) for x in X]
        return accuracy(y, predictions)

    def predict(self, X_row):
        """
        Predict class label for a single sample.

        Args:
            X_row: Feature vector.

        Returns:
            Predicted class label.
        """
        if self.weights is None or self.bias is None:
            raise RuntimeError("Model has not been trained. Call fit() first.")

        # Normalize input using stored feature min/max
        x_norm = []
        for i, v in enumerate(X_row):
            if i < len(self.feature_min):
                rng = self.feature_max[i] - self.feature_min[i]
                if rng > 0:
                    x_norm.append((v - self.feature_min[i]) / rng)
                else:
                    x_norm.append(0.0)
            else:
                x_norm.append(v)

        z = self.bias + sum(w * x for w, x in zip(self.weights, x_norm))
        p = sigmoid(z)
        if self.classes and len(self.classes) > 1:
            return self.classes[1] if p >= self.threshold else self.classes[0]
        return 1 if p >= self.threshold else 0

    def predict_batch(self, X):
        """Predict class labels for multiple samples."""
        return [self.predict(row) for row in X]

    def predict_proba(self, X_row):
        """
        Predict probability for a single sample.

        Returns:
            Probability of positive class.
        """
        if self.weights is None or self.bias is None:
            raise RuntimeError("Model has not been trained. Call fit() first.")

        z = self.bias + sum(w * x for w, x in zip(self.weights, X_row))
        return sigmoid(z)


# ===========================================================================
# Trend Predictor
# ===========================================================================

class TrendPredictor:
    """
    Trend predictor using swarm intelligence.

    Analyzes time-series data to predict trend direction (up/down/flat)
    and magnitude. Uses a weighted moving average model optimized by
    swarm algorithms.
    """

    def __init__(self, algorithm="pso", config=None, window_size=5):
        """
        Initialize trend predictor.

        Args:
            algorithm: Which swarm algorithm to use.
            config: Optional Config instance.
            window_size: Size of the lookback window for trend analysis.
        """
        self.algorithm = algorithm
        self.engine = SwarmOracle(config)
        self.window_size = window_size
        self.weights = None
        self.trend_threshold = 0.02  # threshold for "flat" classification

    def _extract_features(self, series, idx):
        """
        Extract features from a time series at a given index.

        Features include:
        - Recent values (window)
        - Rate of change
        - Moving average deviation
        """
        features = []
        start = max(0, idx - self.window_size)

        # Recent values (normalized by the mean of the window)
        window = series[start:idx]
        if window:
            m = mean(window)
            std = math.sqrt(
                sum((v - m) ** 2 for v in window) / len(window)
            ) if len(window) > 1 else 1.0
            std = max(std, 1e-10)
            features.extend([(v - m) / std for v in window])

        # Pad if not enough values
        while len(features) < self.window_size:
            features.append(0.0)
        features = features[:self.window_size]

        # Rate of change
        if idx > 0 and idx < len(series):
            if series[idx - 1] != 0:
                features.append((series[idx] - series[idx - 1]) / abs(series[idx - 1]))
            else:
                features.append(0.0)
        else:
            features.append(0.0)

        return features

    def _objective_fn(self, params, X, y):
        """MSE objective for trend prediction."""
        n = len(X)
        if n == 0:
            return float("inf")
        total_error = 0.0
        for i in range(n):
            predicted = params[0]
            for j in range(len(X[i])):
                if j + 1 < len(params):
                    predicted += params[j + 1] * X[i][j]
            total_error += (predicted - y[i]) ** 2
        return total_error / n

    def fit(self, series):
        """
        Fit the trend predictor to a time series.

        Args:
            series: List of numeric values (time series).

        Returns:
            Training MSE.
        """
        # Build feature matrix and targets
        X = []
        y = []
        for i in range(1, len(series)):
            features = self._extract_features(series, i)
            # Target: next value's rate of change
            if series[i - 1] != 0:
                target = (series[i] - series[i - 1]) / abs(series[i - 1])
            else:
                target = 0.0
            X.append(features)
            y.append(target)

        if not X:
            return 0.0

        num_features = len(X[0])

        # Normalize features
        X_norm = normalize_features(X, method="minmax")

        # Bounds
        bounds = [(-5.0, 5.0)] + [(-5.0, 5.0) for _ in range(num_features)]

        def objective(params):
            return self._objective_fn(params, X_norm, y)

        result = self.engine.run_single(self.algorithm, objective, bounds, minimize=True)

        self.weights = result["best_position"][1:]
        self.bias = result["best_position"][0]

        # Training MSE
        predictions = [self._predict_raw(f) for f in X_norm]
        return mse(y, predictions)

    def _predict_raw(self, features):
        """Predict raw trend value from normalized features."""
        if self.weights is None:
            return 0.0
        result = self.bias
        for i, f in enumerate(features):
            if i < len(self.weights):
                result += self.weights[i] * f
        return result

    def predict_trend(self, series):
        """
        Predict the trend direction of the next value.

        Args:
            series: Time series data (at least window_size + 1 values).

        Returns:
            A dict with:
            - 'direction': 'up', 'down', or 'flat'
            - 'magnitude': predicted rate of change
        """
        if self.weights is None:
            raise RuntimeError("Model has not been trained. Call fit() first.")

        features = self._extract_features(series, len(series) - 1)
        # Normalize
        m = mean(features)
        std = math.sqrt(sum((v - m) ** 2 for v in features) / len(features)) \
            if len(features) > 1 else 1.0
        std = max(std, 1e-10)
        features_norm = [(v - m) / std for v in features]

        magnitude = self._predict_raw(features_norm)

        if magnitude > self.trend_threshold:
            direction = "up"
        elif magnitude < -self.trend_threshold:
            direction = "down"
        else:
            direction = "flat"

        return {
            "direction": direction,
            "magnitude": magnitude,
        }

    def predict_next(self, series):
        """
        Predict the next value in the series.

        Args:
            series: Time series data.

        Returns:
            Predicted next value.
        """
        if not series:
            return 0.0
        trend = self.predict_trend(series)
        last_val = series[-1]
        predicted = last_val * (1 + trend["magnitude"])
        return predicted


# ===========================================================================
# Data loading helpers for predictors
# ===========================================================================

def load_prediction_data(filepath, feature_columns, target_column):
    """
    Load data from CSV or JSON for prediction tasks.

    Args:
        filepath: Path to data file.
        feature_columns: List of column names to use as features.
        target_column: Column name to use as target.

    Returns:
        Tuple of (X, y) where X is list of feature vectors and y is list of targets.
    """
    data = load_data(filepath)

    if isinstance(data, list):
        # CSV-like: list of dicts
        X = []
        y = []
        for row in data:
            features = []
            for col in feature_columns:
                val = row.get(col, 0)
                features.append(float(val))
            X.append(features)
            target = row.get(target_column, 0)
            y.append(float(target))
        return X, y

    elif isinstance(data, dict):
        # JSON-like: might have 'data' or 'features'/'target' keys
        if "features" in data and "target" in data:
            return data["features"], data["target"]
        elif "X" in data and "y" in data:
            return data["X"], data["y"]
        else:
            raise ValueError(
                "JSON data must have 'features'/'target' or 'X'/'y' keys"
            )

    raise ValueError(f"Unsupported data format in {filepath}")
