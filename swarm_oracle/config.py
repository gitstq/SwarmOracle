"""
Configuration management for SwarmOracle.

Supports loading configuration from YAML-like structures, JSON files, or plain dicts.
All YAML handling uses only the standard library (no PyYAML dependency).
"""

import json
import os
import copy

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "pso": {
        "num_particles": 30,
        "max_iter": 100,
        "w": 0.7,           # inertia weight
        "c1": 1.5,          # cognitive coefficient
        "c2": 1.5,          # social coefficient
        "v_max_ratio": 0.2, # max velocity as ratio of search range
    },
    "aco": {
        "num_ants": 20,
        "max_iter": 100,
        "alpha": 1.0,       # pheromone importance
        "beta": 2.0,        # heuristic importance
        "rho": 0.5,         # evaporation rate
        "q": 100.0,         # pheromone deposit factor
    },
    "fa": {
        "num_fireflies": 25,
        "max_iter": 100,
        "alpha": 0.5,       # randomization parameter
        "beta0": 1.0,       # attractiveness at distance 0
        "gamma": 1.0,       # light absorption coefficient
    },
    "afsa": {
        "num_fish": 20,
        "max_iter": 100,
        "visual": 2.0,      # visual distance
        "step": 0.5,        # step size
        "crowd_factor": 0.618,  # crowding factor
        "try_number": 5,    # max attempts in prey behavior
    },
    "predictor": {
        "train_ratio": 0.8,
        "normalization": "minmax",
        "num_runs": 3,
    },
    "seed": None,
}


class Config:
    """
    Configuration manager for SwarmOracle.

    Supports loading from JSON files, dicts, or using defaults.
    Validates configuration values on load.
    """

    def __init__(self, config_dict=None):
        """
        Initialize configuration.

        Args:
            config_dict: Optional dict to override defaults.
        """
        self._data = copy.deepcopy(DEFAULT_CONFIG)
        if config_dict:
            self.update(config_dict)

    # -- Accessors ----------------------------------------------------------

    def get(self, key, default=None):
        """Get a config value by dotted key, e.g. 'pso.num_particles'."""
        keys = key.split(".")
        d = self._data
        for k in keys:
            if isinstance(d, dict) and k in d:
                d = d[k]
            else:
                return default
        return d

    def set(self, key, value):
        """Set a config value by dotted key."""
        keys = key.split(".")
        d = self._data
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    def update(self, config_dict):
        """
        Deep-merge a dict into the current configuration.

        Args:
            config_dict: Dict with values to merge.
        """
        self._data = _deep_merge(self._data, config_dict)
        self.validate()

    def to_dict(self):
        """Return a deep copy of the configuration as a plain dict."""
        return copy.deepcopy(self._data)

    # -- Loaders ------------------------------------------------------------

    @classmethod
    def from_dict(cls, config_dict):
        """Create a Config from a plain dict."""
        return cls(config_dict)

    @classmethod
    def from_json(cls, filepath):
        """
        Create a Config from a JSON file.

        Args:
            filepath: Path to the JSON configuration file.
        """
        with open(filepath, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data)

    @classmethod
    def from_yaml(cls, filepath):
        """
        Create a Config from a simple YAML-like file.

        Since we avoid external dependencies, this parser handles a subset
        of YAML: top-level key-value pairs with string/numeric values and
        nested sections indicated by indentation.

        Args:
            filepath: Path to the YAML configuration file.
        """
        data = _parse_simple_yaml(filepath)
        return cls(data)

    # -- Validation ---------------------------------------------------------

    def validate(self):
        """
        Validate the current configuration.

        Raises:
            ValueError: If any configuration value is invalid.
        """
        # Validate PSO
        pso = self._data.get("pso", {})
        if pso.get("num_particles", 0) < 2:
            raise ValueError("pso.num_particles must be >= 2")
        if pso.get("max_iter", 0) < 1:
            raise ValueError("pso.max_iter must be >= 1")
        if not (0 <= pso.get("w", 0) <= 2):
            raise ValueError("pso.w must be in [0, 2]")
        if pso.get("c1", 0) < 0:
            raise ValueError("pso.c1 must be >= 0")
        if pso.get("c2", 0) < 0:
            raise ValueError("pso.c2 must be >= 0")

        # Validate ACO
        aco = self._data.get("aco", {})
        if aco.get("num_ants", 0) < 2:
            raise ValueError("aco.num_ants must be >= 2")
        if aco.get("max_iter", 0) < 1:
            raise ValueError("aco.max_iter must be >= 1")
        if not (0 <= aco.get("rho", 0) <= 1):
            raise ValueError("aco.rho must be in [0, 1]")

        # Validate FA
        fa = self._data.get("fa", {})
        if fa.get("num_fireflies", 0) < 2:
            raise ValueError("fa.num_fireflies must be >= 2")
        if fa.get("max_iter", 0) < 1:
            raise ValueError("fa.max_iter must be >= 1")

        # Validate AFSA
        afsa = self._data.get("afsa", {})
        if afsa.get("num_fish", 0) < 2:
            raise ValueError("afsa.num_fish must be >= 2")
        if afsa.get("max_iter", 0) < 1:
            raise ValueError("afsa.max_iter must be >= 1")
        if afsa.get("visual", 0) <= 0:
            raise ValueError("afsa.visual must be > 0")
        if afsa.get("step", 0) <= 0:
            raise ValueError("afsa.step must be > 0")
        if not (0 < afsa.get("crowd_factor", 0) < 1):
            raise ValueError("afsa.crowd_factor must be in (0, 1)")

        # Validate predictor
        pred = self._data.get("predictor", {})
        if not (0 < pred.get("train_ratio", 0) < 1):
            raise ValueError("predictor.train_ratio must be in (0, 1)")

    # -- Representation -----------------------------------------------------

    def __repr__(self):
        return f"Config({json.dumps(self._data, indent=2)})"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _deep_merge(base, override):
    """Recursively merge override dict into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parse_simple_yaml(filepath):
    """
    Parse a simple YAML-like file (subset of YAML).

    Supports:
    - key: value pairs (string, int, float, bool, null)
    - nested sections via indentation (2 or 4 spaces)
    - comments starting with #

    Does NOT support:
    - lists, anchors, aliases, multi-line strings, etc.
    """
    data = {}
    stack = [(data, -1)]  # (dict, indent_level)

    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.rstrip()
            if not stripped or stripped.lstrip().startswith("#"):
                continue

            indent = len(line) - len(line.lstrip())
            content = stripped.strip()

            # Pop stack to find the right parent
            while len(stack) > 1 and stack[-1][1] >= indent:
                stack.pop()

            if ":" in content:
                key, _, value = content.partition(":")
                key = key.strip()
                value = value.strip()

                # Parse value
                parsed_value = _parse_yaml_value(value)

                parent_dict = stack[-1][0]
                if parsed_value is None and value == "":
                    # This is a section header (no value on this line)
                    new_dict = {}
                    parent_dict[key] = new_dict
                    stack.append((new_dict, indent))
                else:
                    parent_dict[key] = parsed_value

    return data


def _parse_yaml_value(value):
    """Parse a scalar YAML value string to a Python type."""
    if not value:
        return None

    # Boolean
    if value.lower() in ("true", "yes", "on"):
        return True
    if value.lower() in ("false", "no", "off"):
        return False

    # Null
    if value.lower() in ("null", "~", ""):
        return None

    # Number (int or float)
    try:
        int_val = int(value)
        return int_val
    except ValueError:
        pass
    try:
        float_val = float(value)
        return float_val
    except ValueError:
        pass

    # Quoted string
    if (value.startswith('"') and value.endswith('"')) or \
       (value.startswith("'") and value.endswith("'")):
        return value[1:-1]

    # Plain string
    return value
