"""
Utility functions for SwarmOracle.

Provides data loading, normalization, math helpers, and random seed management.
All implementations use only the Python standard library.
"""

import csv
import json
import math
import random
import os


# ---------------------------------------------------------------------------
# Random seed management
# ---------------------------------------------------------------------------

_global_seed = None


def set_global_seed(seed):
    """Set the global random seed for reproducibility."""
    global _global_seed
    _global_seed = seed
    random.seed(seed)


def get_global_seed():
    """Return the current global random seed (may be None)."""
    return _global_seed


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_csv(filepath, delimiter=",", has_header=True):
    """
    Load a CSV file and return a list of row dicts.

    Args:
        filepath: Path to the CSV file.
        delimiter: Column delimiter character.
        has_header: Whether the first row is a header.

    Returns:
        A list of dicts mapping column names (or indices as str) to values.
    """
    rows = []
    with open(filepath, "r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        if has_header:
            headers = next(reader)
        else:
            headers = None

        for row in reader:
            if headers:
                record = {}
                for i, val in enumerate(row):
                    if i < len(headers):
                        record[headers[i]] = val
                rows.append(record)
            else:
                rows.append(row)
    return rows


def load_json(filepath):
    """
    Load a JSON file and return the parsed data.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Parsed JSON data (dict, list, etc.).
    """
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_data(filepath):
    """
    Auto-detect file format and load data.

    Args:
        filepath: Path to the data file.

    Returns:
        Loaded data structure.
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        return load_csv(filepath)
    elif ext in (".json",):
        return load_json(filepath)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


# ---------------------------------------------------------------------------
# Data normalization
# ---------------------------------------------------------------------------

def min_max_normalize(data):
    """
    Apply min-max normalization to a list of numeric values.

    Args:
        data: List of float/int values.

    Returns:
        List of normalized values in [0, 1].
    """
    if not data:
        return []
    min_val = min(data)
    max_val = max(data)
    if max_val == min_val:
        return [0.5 for _ in data]
    return [(x - min_val) / (max_val - min_val) for x in data]


def z_score_normalize(data):
    """
    Apply z-score (standard score) normalization to a list of numeric values.

    Args:
        data: List of float/int values.

    Returns:
        List of z-score normalized values.
    """
    if not data:
        return []
    n = len(data)
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / n
    std = math.sqrt(variance)
    if std == 0:
        return [0.0 for _ in data]
    return [(x - mean) / std for x in data]


def normalize_features(features, method="minmax"):
    """
    Normalize a 2D list of features column-wise.

    Args:
        features: List of lists (rows x cols).
        method: 'minmax' or 'zscore'.

    Returns:
        Normalized 2D list with the same shape.
    """
    if not features or not features[0]:
        return features
    num_cols = len(features[0])
    num_rows = len(features)
    # Initialize result as a list of empty lists (one per row)
    normalized = [[] for _ in range(num_rows)]
    for col_idx in range(num_cols):
        col_values = [features[row][col_idx] for row in range(num_rows)]
        if method == "zscore":
            norm_col = z_score_normalize(col_values)
        else:
            norm_col = min_max_normalize(col_values)
        for row_idx in range(num_rows):
            normalized[row_idx].append(norm_col[row_idx])
    return normalized


# ---------------------------------------------------------------------------
# Math utility functions
# ---------------------------------------------------------------------------

def euclidean_distance(a, b):
    """
    Compute Euclidean distance between two vectors.

    Args:
        a: List of numeric values.
        b: List of numeric values (same length as a).

    Returns:
        Euclidean distance as float.
    """
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def manhattan_distance(a, b):
    """
    Compute Manhattan distance between two vectors.

    Args:
        a: List of numeric values.
        b: List of numeric values (same length as a).

    Returns:
        Manhattan distance as float.
    """
    return sum(abs(ai - bi) for ai, bi in zip(a, b))


def mean(values):
    """Compute arithmetic mean of a list of numeric values."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def std_dev(values):
    """Compute population standard deviation."""
    if not values:
        return 0.0
    m = mean(values)
    variance = sum((x - m) ** 2 for x in values) / len(values)
    return math.sqrt(variance)


def median(values):
    """Compute median of a list of numeric values."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n % 2 == 1:
        return sorted_vals[n // 2]
    return (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0


def clamp(value, low, high):
    """Clamp a value to the range [low, high]."""
    return max(low, min(high, value))


def sigmoid(x):
    """Compute sigmoid function."""
    if x > 500:
        return 1.0
    if x < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def mse(actual, predicted):
    """Compute Mean Squared Error between two lists."""
    if not actual or len(actual) != len(predicted):
        return float("inf")
    return sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)


def mae(actual, predicted):
    """Compute Mean Absolute Error between two lists."""
    if not actual or len(actual) != len(predicted):
        return float("inf")
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def accuracy(actual, predicted):
    """Compute classification accuracy."""
    if not actual or len(actual) != len(predicted):
        return 0.0
    correct = sum(1 for a, p in zip(actual, predicted) if a == p)
    return correct / len(actual)


def generate_random_vector(bounds):
    """
    Generate a random vector within given bounds.

    Args:
        bounds: List of (min, max) tuples, one per dimension.

    Returns:
        List of random float values within the specified bounds.
    """
    return [random.uniform(lo, hi) for lo, hi in bounds]


def vec_add(a, b):
    """Element-wise addition of two vectors."""
    return [ai + bi for ai, bi in zip(a, b)]


def vec_sub(a, b):
    """Element-wise subtraction of two vectors."""
    return [ai - bi for ai, bi in zip(a, b)]


def vec_scale(a, s):
    """Scale a vector by a scalar."""
    return [ai * s for ai in a]


def vec_dot(a, b):
    """Dot product of two vectors."""
    return sum(ai * bi for ai, bi in zip(a, b))


def vec_length(a):
    """Euclidean length (norm) of a vector."""
    return math.sqrt(sum(x * x for x in a))
