"""
CLI entry point for SwarmOracle.

Provides command-line interface with subcommands:
- predict: Run prediction tasks
- benchmark: Compare algorithm performance
- visualize: Visualize prediction results
- config: Manage configuration
"""

import argparse
import sys
import json
import math
import random

from swarm_oracle import __version__
from swarm_oracle.core import SwarmOracle
from swarm_oracle.predictor import (
    NumericalPredictor,
    ClassificationPredictor,
    TrendPredictor,
)
from swarm_oracle.visualizer import TerminalVisualizer
from swarm_oracle.config import Config, DEFAULT_CONFIG
from swarm_oracle.utils import set_global_seed, load_data, load_csv


def cmd_predict(args):
    """Handle the 'predict' subcommand."""
    # Set random seed if provided
    if args.seed is not None:
        set_global_seed(args.seed)

    config = Config()
    if args.config_file:
        config = Config.from_json(args.config_file)

    if args.mode == "numerical":
        _predict_numerical(args, config)
    elif args.mode == "classification":
        _predict_classification(args, config)
    elif args.mode == "trend":
        _predict_trend(args, config)
    else:
        print(f"Unknown prediction mode: {args.mode}")
        sys.exit(1)


def _predict_numerical(args, config):
    """Run numerical prediction."""
    if not args.data:
        # Use built-in demo data
        print("=" * 50)
        print("  SwarmOracle - Numerical Prediction (Demo)")
        print("=" * 50)
        print("\n  Generating demo data: y = 2.5*x1 + 1.3*x2 + 0.5")

        random.seed(args.seed if args.seed is not None else 42)
        X = [[random.uniform(0, 10), random.uniform(0, 10)] for _ in range(50)]
        y = [2.5 * x[0] + 1.3 * x[1] + 0.5 + random.gauss(0, 0.5) for x in X]

        # Split train/test
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
    else:
        print(f"\n  Loading data from: {args.data}")
        data = load_csv(args.data)
        # Assume last column is target, rest are features
        headers = list(data[0].keys()) if data else []
        feature_cols = headers[:-1]
        target_col = headers[-1] if headers else "target"

        X = [[float(row.get(c, 0)) for c in feature_cols] for row in data]
        y = [float(row.get(target_col, 0)) for row in data]

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples:     {len(X_test)}")
    print(f"  Algorithm:        {args.algorithm}")
    print()

    predictor = NumericalPredictor(algorithm=args.algorithm, config=config)
    train_mse = predictor.fit(X_train, y_train)

    predictions = predictor.predict_batch(X_test)

    # Compute test error
    from swarm_oracle.utils import mse, mae
    test_mse = mse(y_test, predictions)
    test_mae = mae(y_test, predictions)

    print(f"  Training MSE:    {train_mse:.6f}")
    print(f"  Test MSE:         {test_mse:.6f}")
    print(f"  Test MAE:         {test_mae:.6f}")
    print()

    # Show some predictions
    print(f"  {'Actual':>10} {'Predicted':>10} {'Error':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10}")
    for i in range(min(10, len(y_test))):
        err = abs(y_test[i] - predictions[i])
        print(f"  {y_test[i]:>10.4f} {predictions[i]:>10.4f} {err:>10.4f}")

    if args.visualize:
        points = list(zip(y_test, predictions))
        TerminalVisualizer.plot_scatter(
            points, title="Actual vs Predicted (Numerical)"
        )


def _predict_classification(args, config):
    """Run classification prediction."""
    if not args.data:
        print("=" * 50)
        print("  SwarmOracle - Classification Prediction (Demo)")
        print("=" * 50)
        print("\n  Generating demo data: binary classification")

        random.seed(args.seed if args.seed is not None else 42)
        X = []
        y = []
        for _ in range(50):
            if random.random() < 0.5:
                x1 = random.gauss(2, 1)
                x2 = random.gauss(2, 1)
                y.append(0)
            else:
                x1 = random.gauss(6, 1)
                x2 = random.gauss(6, 1)
                y.append(1)
            X.append([x1, x2])

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
    else:
        print(f"\n  Loading data from: {args.data}")
        data = load_csv(args.data)
        headers = list(data[0].keys()) if data else []
        feature_cols = headers[:-1]
        target_col = headers[-1] if headers else "target"

        X = [[float(row.get(c, 0)) for c in feature_cols] for row in data]
        y = [row.get(target_col, 0) for row in data]

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples:     {len(X_test)}")
    print(f"  Algorithm:        {args.algorithm}")
    print()

    predictor = ClassificationPredictor(algorithm=args.algorithm, config=config)
    train_acc = predictor.fit(X_train, y_train)

    predictions = predictor.predict_batch(X_test)

    from swarm_oracle.utils import accuracy
    test_acc = accuracy(y_test, predictions)

    print(f"  Training Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy:     {test_acc:.4f}")
    print()

    print(f"  {'Actual':>10} {'Predicted':>10} {'Match':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10}")
    for i in range(min(10, len(y_test))):
        match = "Yes" if y_test[i] == predictions[i] else "No"
        print(f"  {str(y_test[i]):>10} {str(predictions[i]):>10} {match:>10}")


def _predict_trend(args, config):
    """Run trend prediction."""
    if not args.data:
        print("=" * 50)
        print("  SwarmOracle - Trend Prediction (Demo)")
        print("=" * 50)
        print("\n  Generating demo time series: upward trend with noise")

        random.seed(args.seed if args.seed is not None else 42)
        series = []
        val = 100.0
        for i in range(30):
            val += random.gauss(0.5, 1.0)  # upward trend
            series.append(val)
    else:
        print(f"\n  Loading data from: {args.data}")
        data = load_csv(args.data)
        headers = list(data[0].keys()) if data else []
        target_col = headers[-1] if headers else "value"
        series = [float(row.get(target_col, 0)) for row in data]

    print(f"  Series length:    {len(series)}")
    print(f"  Algorithm:         {args.algorithm}")
    print()

    predictor = TrendPredictor(algorithm=args.algorithm, config=config)
    train_mse = predictor.fit(series)

    # Predict trend
    trend = predictor.predict_trend(series)
    next_val = predictor.predict_next(series)

    print(f"  Training MSE:      {train_mse:.6f}")
    print(f"  Predicted trend:   {trend['direction']}")
    print(f"  Trend magnitude:   {trend['magnitude']:.6f}")
    print(f"  Last value:        {series[-1]:.4f}")
    print(f"  Predicted next:    {next_val:.4f}")
    print()

    # Show series
    print(f"  {'Index':>6} {'Value':>10} {'Change':>10}")
    print(f"  {'-' * 6} {'-' * 10} {'-' * 10}")
    for i in range(min(15, len(series))):
        change = series[i] - series[i - 1] if i > 0 else 0
        print(f"  {i:>6} {series[i]:>10.4f} {change:>10.4f}")

    if args.visualize:
        points = [(i, v) for i, v in enumerate(series)]
        TerminalVisualizer.plot_scatter(
            points, title="Time Series"
        )


def cmd_benchmark(args):
    """Handle the 'benchmark' subcommand."""
    if args.seed is not None:
        set_global_seed(args.seed)

    config = Config()
    if args.config_file:
        config = Config.from_json(args.config_file)

    print("=" * 50)
    print("  SwarmOracle - Algorithm Benchmark")
    print("=" * 50)
    print()

    # Define test functions
    def sphere(x):
        """Sphere function: sum of squares."""
        return sum(xi ** 2 for xi in x)

    def rastrigin(x):
        """Rastrigin function (simplified 2D)."""
        n = len(x)
        result = 10 * n
        for i in range(n):
            result += x[i] ** 2 - 10 * math.cos(2 * math.pi * x[i])
        return result

    test_functions = [
        ("Sphere (2D)", sphere, [(-5.12, 5.12), (-5.12, 5.12)]),
        ("Rastrigin (2D)", rastrigin, [(-5.12, 5.12), (-5.12, 5.12)]),
    ]

    if args.function == "sphere":
        test_functions = test_functions[:1]
    elif args.function == "rastrigin":
        test_functions = test_functions[1:]

    num_runs = args.runs
    engine = SwarmOracle(config)

    all_results = {}

    for func_name, func, bounds in test_functions:
        print(f"  Benchmarking: {func_name}")
        print(f"  Runs per algorithm: {num_runs}")
        print()

        stats = engine.benchmark(func, bounds, minimize=True, num_runs=num_runs)

        for algo_name, stat in stats.items():
            key = f"{func_name} - {algo_name}"
            all_results[key] = stat
            print(f"    {algo_name:<6} Best: {stat['best_fitness']:.6f}  "
                  f"Avg: {stat['avg_fitness']:.6f}  "
                  f"Worst: {stat['worst_fitness']:.6f}")
        print()

    # Summary
    print("  " + "=" * 50)
    print("  Summary")
    print("  " + "=" * 50)
    TerminalVisualizer.print_summary_table(all_results)

    if args.visualize:
        # Plot bar chart of best fitness
        bar_data = {k: v["best_fitness"] for k, v in all_results.items()}
        TerminalVisualizer.plot_bar_chart(
            bar_data, title="Best Fitness by Algorithm"
        )


def cmd_visualize(args):
    """Handle the 'visualize' subcommand."""
    if args.seed is not None:
        set_global_seed(args.seed)

    print("=" * 50)
    print("  SwarmOracle - Visualization")
    print("=" * 50)
    print()

    config = Config()
    if args.config_file:
        config = Config.from_json(args.config_file)

    engine = SwarmOracle(config)

    def sphere(x):
        return sum(xi ** 2 for xi in x)

    bounds = [(-5.12, 5.12), (-5.12, 5.12)]

    print("  Running all algorithms on Sphere function...")
    results = engine.run_all(sphere, bounds, minimize=True)

    # Plot individual convergence curves
    for name, result in results.items():
        TerminalVisualizer.plot_convergence(
            result["history"],
            title=f"{name.upper()} Convergence"
        )

    # Plot multi-line comparison
    histories = {name: r["history"] for name, r in results.items()}
    TerminalVisualizer.plot_multi_convergence(
        histories,
        title="All Algorithms Convergence Comparison"
    )

    # Summary table
    TerminalVisualizer.print_summary_table(results)

    # Bar chart
    bar_data = {name: r["best_fitness"] for name, r in results.items()}
    TerminalVisualizer.plot_bar_chart(
        bar_data, title="Best Fitness Comparison"
    )


def cmd_config(args):
    """Handle the 'config' subcommand."""
    if args.action == "show":
        _config_show(args)
    elif args.action == "export":
        _config_export(args)
    elif args.action == "validate":
        _config_validate(args)
    else:
        print(f"Unknown config action: {args.action}")
        sys.exit(1)


def _config_show(args):
    """Show current configuration."""
    if args.config_file:
        config = Config.from_json(args.config_file)
    else:
        config = Config()

    print("=" * 50)
    print("  SwarmOracle - Configuration")
    print("=" * 50)
    print()
    print(json.dumps(config.to_dict(), indent=2))
    print()


def _config_export(args):
    """Export configuration to a JSON file."""
    config = Config()
    if args.config_file:
        config = Config.from_json(args.config_file)

    output = args.output or "swarm_oracle_config.json"
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(config.to_dict(), fh, indent=2)

    print(f"  Configuration exported to: {output}")


def _config_validate(args):
    """Validate a configuration file."""
    if not args.config_file:
        print("  No configuration file specified. Using defaults.")
        config = Config()
    else:
        try:
            config = Config.from_json(args.config_file)
            config.validate()
            print(f"  Configuration is valid: {args.config_file}")
        except ValueError as e:
            print(f"  Configuration error: {e}")
            sys.exit(1)
        except FileNotFoundError:
            print(f"  File not found: {args.config_file}")
            sys.exit(1)


def build_parser():
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="swarm-oracle",
        description="SwarmOracle - Lightweight Swarm Intelligence Prediction Engine",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"SwarmOracle {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # -- predict subcommand -------------------------------------------------
    predict_parser = subparsers.add_parser(
        "predict", help="Run prediction tasks"
    )
    predict_parser.add_argument(
        "--mode", "-m",
        choices=["numerical", "classification", "trend"],
        default="numerical",
        help="Prediction mode (default: numerical)",
    )
    predict_parser.add_argument(
        "--algorithm", "-a",
        choices=["pso", "aco", "fa", "afsa"],
        default="pso",
        help="Swarm algorithm to use (default: pso)",
    )
    predict_parser.add_argument(
        "--data", "-d",
        type=str,
        default=None,
        help="Path to data file (CSV/JSON). Uses demo data if not provided.",
    )
    predict_parser.add_argument(
        "--seed", "-s",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    predict_parser.add_argument(
        "--config-file", "-c",
        type=str,
        default=None,
        help="Path to JSON configuration file",
    )
    predict_parser.add_argument(
        "--visualize", "-v",
        action="store_true",
        help="Show visualization of results",
    )

    # -- benchmark subcommand ------------------------------------------------
    bench_parser = subparsers.add_parser(
        "benchmark", help="Compare algorithm performance"
    )
    bench_parser.add_argument(
        "--function", "-f",
        choices=["sphere", "rastrigin", "all"],
        default="all",
        help="Test function to benchmark (default: all)",
    )
    bench_parser.add_argument(
        "--runs", "-r",
        type=int,
        default=3,
        help="Number of runs per algorithm (default: 3)",
    )
    bench_parser.add_argument(
        "--seed", "-s",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    bench_parser.add_argument(
        "--config-file", "-c",
        type=str,
        default=None,
        help="Path to JSON configuration file",
    )
    bench_parser.add_argument(
        "--visualize", "-v",
        action="store_true",
        help="Show visualization of results",
    )

    # -- visualize subcommand -----------------------------------------------
    viz_parser = subparsers.add_parser(
        "visualize", help="Visualize optimization results"
    )
    viz_parser.add_argument(
        "--seed", "-s",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    viz_parser.add_argument(
        "--config-file", "-c",
        type=str,
        default=None,
        help="Path to JSON configuration file",
    )

    # -- config subcommand --------------------------------------------------
    config_parser = subparsers.add_parser(
        "config", help="Manage configuration"
    )
    config_parser.add_argument(
        "action",
        choices=["show", "export", "validate"],
        default="show",
        nargs="?",
        help="Config action (default: show)",
    )
    config_parser.add_argument(
        "--config-file", "-c",
        type=str,
        default=None,
        help="Path to JSON configuration file",
    )
    config_parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path for export",
    )

    return parser


def main():
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "predict":
        cmd_predict(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "visualize":
        cmd_visualize(args)
    elif args.command == "config":
        cmd_config(args)


if __name__ == "__main__":
    main()
