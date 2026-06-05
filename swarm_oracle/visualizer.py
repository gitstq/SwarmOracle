"""
Terminal visualizer for SwarmOracle.

Provides pure terminal-based visualizations using only print statements:
- Convergence curves
- Bar charts for algorithm comparison
- Scatter plots
"""

import math


class TerminalVisualizer:
    """
    Terminal-based visualization using ASCII characters.

    All visualizations are printed directly to stdout.
    """

    WIDTH = 60   # default plot width
    HEIGHT = 15  # default plot height

    # -- Convergence curve ---------------------------------------------------

    @staticmethod
    def plot_convergence(history, title="Convergence Curve", width=60, height=15):
        """
        Plot a convergence curve in the terminal.

        Args:
            history: List of fitness values (one per iteration).
            title: Plot title.
            width: Character width of the plot.
            height: Character height of the plot.
        """
        if not history:
            print("  [No data to plot]")
            return

        n = len(history)
        min_val = min(history)
        max_val = max(history)

        if max_val == min_val:
            max_val = min_val + 1.0

        print()
        print(f"  {title}")
        print(f"  {'=' * (width + 4)}")

        # Y-axis labels
        for row in range(height - 1, -1, -1):
            y_val = min_val + (max_val - min_val) * row / (height - 1)
            label = f"  {y_val:12.4f} |"
            line = list(label)

            for col in range(width):
                # Map column to data index
                idx = int(col * (n - 1) / (width - 1)) if n > 1 else 0
                val = history[idx]

                # Check if this value falls in this row's range
                row_bottom = min_val + (max_val - min_val) * (row - 0.5) / (height - 1)
                row_top = min_val + (max_val - min_val) * (row + 0.5) / (height - 1)

                if row_bottom <= val <= row_top:
                    line.append("*")
                else:
                    line.append(" ")

            print("".join(line))

        # X-axis
        print(f"  {'':>12s} +{'-' * width}")
        x_label = f"  {'':>12s}  0"
        x_end = f"  Iter: {n - 1}"
        print(x_label + " " * (width - len(x_end) - 14) + x_end)
        print(f"  Best: {min(history):.6f}  |  Worst: {max(history):.6f}")
        print()

    # -- Bar chart -----------------------------------------------------------

    @staticmethod
    def plot_bar_chart(data, title="Algorithm Comparison", width=60):
        """
        Plot a horizontal bar chart in the terminal.

        Args:
            data: Dict mapping labels to numeric values.
            title: Chart title.
            width: Maximum character width for bars.
        """
        if not data:
            print("  [No data to plot]")
            return

        print()
        print(f"  {title}")
        print(f"  {'=' * (width + 20)}")

        max_val = max(abs(v) for v in data.values())
        if max_val == 0:
            max_val = 1.0

        max_label_len = max(len(str(k)) for k in data.keys())

        for label, value in data.items():
            bar_len = int(abs(value) / max_val * width)
            bar_len = max(bar_len, 1)

            # Create bar
            if value >= 0:
                bar = "#" * bar_len
            else:
                bar = "-" * bar_len

            padding = " " * (max_label_len - len(str(label)))
            print(f"  {padding}{label} | {bar} {value:.6f}")

        print(f"  {'=' * (width + 20)}")
        print()

    # -- Scatter plot --------------------------------------------------------

    @staticmethod
    def plot_scatter(points, title="Scatter Plot", width=60, height=15):
        """
        Plot a simple scatter plot in the terminal.

        Args:
            points: List of (x, y) tuples.
            title: Plot title.
            width: Character width.
            height: Character height.
        """
        if not points:
            print("  [No data to plot]")
            return

        x_vals = [p[0] for p in points]
        y_vals = [p[1] for p in points]

        x_min = min(x_vals)
        x_max = max(x_vals)
        y_min = min(y_vals)
        y_max = max(y_vals)

        if x_max == x_min:
            x_max = x_min + 1.0
        if y_max == y_min:
            y_max = y_min + 1.0

        print()
        print(f"  {title}")
        print(f"  {'=' * (width + 4)}")

        # Create canvas
        canvas = [[" " for _ in range(width)] for _ in range(height)]

        # Place points
        for px, py in points:
            col = int((px - x_min) / (x_max - x_min) * (width - 1))
            row = int((1 - (py - y_min) / (y_max - y_min)) * (height - 1))
            col = max(0, min(width - 1, col))
            row = max(0, min(height - 1, row))
            canvas[row][col] = "o"

        # Print canvas
        for row in range(height - 1, -1, -1):
            y_val = y_min + (y_max - y_min) * row / (height - 1)
            print(f"  {y_val:10.2f} |{''.join(canvas[row])}")

        # X-axis
        print(f"  {'':>10s} +{'-' * width}")
        print(f"  {x_min:10.2f} {'':>{width - 10}s}{x_max:.2f}")
        print()

    # -- Multi-line convergence ----------------------------------------------

    @staticmethod
    def plot_multi_convergence(histories, labels=None, title="Algorithm Comparison",
                               width=60, height=15):
        """
        Plot multiple convergence curves on the same chart.

        Args:
            histories: Dict mapping algorithm names to their history lists.
            labels: Optional list of label strings (uses dict keys if None).
            title: Chart title.
            width: Character width.
            height: Character height.
        """
        if not histories:
            print("  [No data to plot]")
            return

        if labels is None:
            labels = list(histories.keys())

        # Find global min/max
        all_vals = []
        for h in histories.values():
            all_vals.extend(h)

        if not all_vals:
            print("  [No data to plot]")
            return

        min_val = min(all_vals)
        max_val = max(all_vals)
        if max_val == min_val:
            max_val = min_val + 1.0

        markers = ["*", "+", "o", "#", "@", "~"]

        print()
        print(f"  {title}")
        print(f"  {'=' * (width + 4)}")

        # Legend
        legend_parts = []
        for i, label in enumerate(labels):
            marker = markers[i % len(markers)]
            legend_parts.append(f"{marker}={label}")
        print(f"  Legend: {' | '.join(legend_parts)}")
        print(f"  {'=' * (width + 4)}")

        for row in range(height - 1, -1, -1):
            y_val = min_val + (max_val - min_val) * row / (height - 1)
            label_str = f"  {y_val:12.4f} |"
            line = list(label_str)

            for col in range(width):
                line.append(" ")

            # Plot each history
            for i, (name, history) in enumerate(histories.items()):
                marker = markers[i % len(markers)]
                n = len(history)
                idx = int(col * (n - 1) / (width - 1)) if n > 1 else 0
                val = history[idx]

                row_bottom = min_val + (max_val - min_val) * (row - 0.5) / (height - 1)
                row_top = min_val + (max_val - min_val) * (row + 0.5) / (height - 1)

                if row_bottom <= val <= row_top:
                    # Only overwrite if empty or we found a closer match
                    base_pos = 14 + col  # position in line after label
                    if line[base_pos] == " ":
                        line[base_pos] = marker

            print("".join(line))

        print(f"  {'':>12s} +{'-' * width}")
        print(f"  Iterations: 0 -> {max(len(h) for h in histories.values()) - 1}")
        print()

    # -- Summary table -------------------------------------------------------

    @staticmethod
    def print_summary_table(results):
        """
        Print a formatted summary table of optimization results.

        Args:
            results: Dict mapping algorithm names to result dicts.
                     Each result dict should have 'best_fitness' and optionally
                     'best_position'.
        """
        if not results:
            print("  [No results to display]")
            return

        print()
        print(f"  {'Algorithm':<8} {'Best Fitness':>14} {'Position':>30}")
        print(f"  {'-' * 8} {'-' * 14} {'-' * 30}")

        for name, result in results.items():
            fitness = result.get("best_fitness", float("nan"))
            pos = result.get("best_position", [])
            pos_str = ", ".join(f"{v:.3f}" for v in pos[:3])
            if len(pos) > 3:
                pos_str += ", ..."
            print(f"  {name:<8} {fitness:>14.6f}   [{pos_str}]")

        print()

    # -- Progress bar --------------------------------------------------------

    @staticmethod
    def progress_bar(current, total, prefix="Progress", width=40):
        """
        Print a progress bar to the terminal.

        Args:
            current: Current progress value.
            total: Total progress value.
            prefix: Label prefix.
            width: Bar width in characters.
        """
        if total == 0:
            return
        ratio = current / total
        filled = int(width * ratio)
        bar = "#" * filled + "-" * (width - filled)
        pct = ratio * 100
        print(f"\r  {prefix}: [{bar}] {pct:.1f}% ({current}/{total})", end="")
        if current >= total:
            print()
