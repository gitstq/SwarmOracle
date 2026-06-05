"""
Core algorithm engine for SwarmOracle.

Implements four swarm intelligence algorithms:
- Particle Swarm Optimization (PSO)
- Ant Colony Optimization (ACO)
- Firefly Algorithm (FA)
- Artificial Fish Swarm Algorithm (AFSA)

Plus the SwarmOracle main engine that orchestrates all algorithms.
"""

import math
import random
import copy

from swarm_oracle.utils import (
    generate_random_vector,
    vec_add,
    vec_sub,
    vec_scale,
    clamp,
    euclidean_distance,
    vec_length,
)


# ===========================================================================
# Particle Swarm Optimization (PSO)
# ===========================================================================

class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization algorithm.

    Each particle has a position and velocity. Particles move through the
    search space influenced by their personal best and the global best
    positions found so far.
    """

    def __init__(self, num_particles=30, max_iter=100, w=0.7, c1=1.5, c2=1.5,
                 v_max_ratio=0.2):
        """
        Initialize PSO optimizer.

        Args:
            num_particles: Number of particles in the swarm.
            max_iter: Maximum number of iterations.
            w: Inertia weight.
            c1: Cognitive (personal) coefficient.
            c2: Social (global) coefficient.
            v_max_ratio: Max velocity as a ratio of the search range.
        """
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max_ratio = v_max_ratio
        self.history = []  # convergence history (best fitness per iteration)

    def optimize(self, objective_fn, bounds, minimize=True):
        """
        Run the PSO optimization.

        Args:
            objective_fn: A callable that takes a list of floats and returns a float.
            bounds: List of (min, max) tuples, one per dimension.
            minimize: If True, minimize the objective; else maximize.

        Returns:
            A dict with keys: 'best_position', 'best_fitness', 'history'.
        """
        dim = len(bounds)
        ranges = [hi - lo for lo, hi in bounds]

        # Initialize particles
        positions = [generate_random_vector(bounds) for _ in range(self.num_particles)]
        velocities = [
            [random.uniform(-r * self.v_max_ratio, r * self.v_max_ratio) for r in ranges]
            for _ in range(self.num_particles)
        ]

        # Evaluate initial fitness
        fitnesses = [objective_fn(p) for p in positions]

        # Personal bests
        p_best_positions = list(positions)
        p_best_fitnesses = list(fitnesses)

        # Global best
        if minimize:
            g_best_idx = min(range(self.num_particles), key=lambda i: fitnesses[i])
        else:
            g_best_idx = max(range(self.num_particles), key=lambda i: fitnesses[i])
        g_best_position = list(positions[g_best_idx])
        g_best_fitness = fitnesses[g_best_idx]

        self.history = [g_best_fitness]

        # Velocity bounds
        v_max = [r * self.v_max_ratio for r in ranges]

        for iteration in range(self.max_iter):
            for i in range(self.num_particles):
                # Update velocity
                r1 = random.random()
                r2 = random.random()

                cognitive = vec_scale(vec_sub(p_best_positions[i], positions[i]), self.c1 * r1)
                social = vec_scale(vec_sub(g_best_position, positions[i]), self.c2 * r2)
                inertia = vec_scale(velocities[i], self.w)

                new_vel = vec_add(vec_add(inertia, cognitive), social)

                # Clamp velocity
                for d in range(dim):
                    new_vel[d] = clamp(new_vel[d], -v_max[d], v_max[d])
                velocities[i] = new_vel

                # Update position
                new_pos = vec_add(positions[i], velocities[i])
                for d in range(dim):
                    new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
                positions[i] = new_pos

                # Evaluate
                fitness = objective_fn(positions[i])
                fitnesses[i] = fitness

                # Update personal best
                if minimize:
                    if fitness < p_best_fitnesses[i]:
                        p_best_fitnesses[i] = fitness
                        p_best_positions[i] = list(positions[i])
                else:
                    if fitness > p_best_fitnesses[i]:
                        p_best_fitnesses[i] = fitness
                        p_best_positions[i] = list(positions[i])

                # Update global best
                if minimize:
                    if fitness < g_best_fitness:
                        g_best_fitness = fitness
                        g_best_position = list(positions[i])
                else:
                    if fitness > g_best_fitness:
                        g_best_fitness = fitness
                        g_best_position = list(positions[i])

            self.history.append(g_best_fitness)

        return {
            "best_position": g_best_position,
            "best_fitness": g_best_fitness,
            "history": self.history,
        }


# ===========================================================================
# Ant Colony Optimization (ACO)
# ===========================================================================

class AntColonyOptimizer:
    """
    Ant Colony Optimization algorithm (continuous variant).

    Uses a Gaussian kernel-based pheromone model for continuous optimization.
    Ants sample solutions from a probability distribution shaped by pheromone
    deposits, then update the pheromone model based on solution quality.
    """

    def __init__(self, num_ants=20, max_iter=100, alpha=1.0, beta=2.0,
                 rho=0.5, q=100.0, num_samples=50):
        """
        Initialize ACO optimizer (continuous variant).

        Args:
            num_ants: Number of ants per iteration.
            max_iter: Maximum number of iterations.
            alpha: Pheromone influence factor.
            beta: Heuristic influence factor.
            rho: Evaporation rate (0 to 1).
            q: Pheromone deposit factor.
            num_samples: Number of archive samples to maintain.
        """
        self.num_ants = num_ants
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        self.num_samples = num_samples
        self.history = []

    def optimize(self, objective_fn, bounds, minimize=True):
        """
        Run the ACO continuous optimization.

        Args:
            objective_fn: A callable that takes a list of floats and returns a float.
            bounds: List of (min, max) tuples, one per dimension.
            minimize: If True, minimize the objective; else maximize.

        Returns:
            A dict with keys: 'best_position', 'best_fitness', 'history'.
        """
        dim = len(bounds)

        # Solution archive: list of (position, fitness, weight)
        archive = []

        # Initialize archive with random solutions
        for _ in range(self.num_samples):
            pos = generate_random_vector(bounds)
            fit = objective_fn(pos)
            archive.append([pos, fit])

        # Sort archive by fitness
        archive.sort(key=lambda x: x[1] if minimize else -x[1])

        # Track global best
        g_best_position = list(archive[0][0])
        g_best_fitness = archive[0][1]

        self.history = [g_best_fitness]

        for iteration in range(self.max_iter):
            new_solutions = []

            # Compute weights using rank-based selection
            weights = []
            for i in range(len(archive)):
                w = 1.0 / (self.q * math.sqrt(2 * math.pi)) * math.exp(
                    -(i ** 2) / (2 * self.q ** 2)
                )
                weights.append(w)

            total_weight = sum(weights)
            if total_weight > 0:
                weights = [w / total_weight for w in weights]

            # Ants construct new solutions
            for ant in range(self.num_ants):
                new_pos = []
                for d in range(dim):
                    # Weighted combination of archive solutions
                    val = 0.0
                    for k in range(len(archive)):
                        val += weights[k] * archive[k][0][d]
                    # Add Gaussian perturbation
                    sigma = sum(
                        weights[k] * abs(archive[k][0][d] - val)
                        for k in range(len(archive))
                    )
                    sigma = max(sigma, 1e-10)
                    val += random.gauss(0, sigma * self.alpha)
                    val = clamp(val, bounds[d][0], bounds[d][1])
                    new_pos.append(val)

                fit = objective_fn(new_pos)
                new_solutions.append([new_pos, fit])

                # Update global best
                if minimize:
                    if fit < g_best_fitness:
                        g_best_fitness = fit
                        g_best_position = list(new_pos)
                else:
                    if fit > g_best_fitness:
                        g_best_fitness = fit
                        g_best_position = list(new_pos)

            # Merge new solutions into archive
            archive.extend(new_solutions)
            archive.sort(key=lambda x: x[1] if minimize else -x[1])

            # Keep only the best solutions (evaporation by truncation)
            archive = archive[:self.num_samples]

            self.history.append(g_best_fitness)

        return {
            "best_position": g_best_position,
            "best_fitness": g_best_fitness,
            "history": self.history,
        }


# ===========================================================================
# Firefly Algorithm (FA)
# ===========================================================================

class FireflyOptimizer:
    """
    Firefly Algorithm for optimization.

    Fireflies are attracted to brighter fireflies. The attractiveness
    decreases with distance. Each firefly moves toward brighter neighbors
    and also performs random movement.
    """

    def __init__(self, num_fireflies=25, max_iter=100, alpha=0.5, beta0=1.0,
                 gamma=1.0):
        """
        Initialize Firefly optimizer.

        Args:
            num_fireflies: Number of fireflies.
            max_iter: Maximum number of iterations.
            alpha: Randomization parameter.
            beta0: Base attractiveness at distance 0.
            gamma: Light absorption coefficient.
        """
        self.num_fireflies = num_fireflies
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta0 = beta0
        self.gamma = gamma
        self.history = []

    def optimize(self, objective_fn, bounds, minimize=True):
        """
        Run the Firefly Algorithm optimization.

        Args:
            objective_fn: A callable that takes a list of floats and returns a float.
            bounds: List of (min, max) tuples, one per dimension.
            minimize: If True, minimize the objective; else maximize.

        Returns:
            A dict with keys: 'best_position', 'best_fitness', 'history'.
        """
        dim = len(bounds)
        n = self.num_fireflies

        # Initialize fireflies
        fireflies = [generate_random_vector(bounds) for _ in range(n)]
        fitnesses = [objective_fn(f) for f in fireflies]

        # For maximization, negate fitness so that "brighter" = lower value
        if not minimize:
            fitnesses = [-f for f in fitnesses]

        self.history = [min(fitnesses) if minimize else -min(fitnesses)]

        for iteration in range(self.max_iter):
            # Decrease alpha gradually for better convergence
            current_alpha = self.alpha * (1.0 - iteration / self.max_iter)
            current_alpha = max(current_alpha, 0.01)

            for i in range(n):
                for j in range(n):
                    if fitnesses[j] < fitnesses[i]:  # j is brighter than i
                        # Compute distance
                        r = euclidean_distance(fireflies[i], fireflies[j])

                        # Compute attractiveness
                        beta = self.beta0 * math.exp(-self.gamma * r * r)

                        # Move firefly i toward firefly j
                        for d in range(dim):
                            attraction = beta * (fireflies[j][d] - fireflies[i][d])
                            rand_component = current_alpha * (
                                random.random() - 0.5
                            ) * (bounds[d][1] - bounds[d][0])
                            fireflies[i][d] += attraction + rand_component
                            fireflies[i][d] = clamp(
                                fireflies[i][d], bounds[d][0], bounds[d][1]
                            )

                        # Re-evaluate
                        fitnesses[i] = objective_fn(fireflies[i])
                        if not minimize:
                            fitnesses[i] = -fitnesses[i]

            # Random walk for all fireflies (small perturbation)
            for i in range(n):
                for d in range(dim):
                    fireflies[i][d] += current_alpha * (
                        random.random() - 0.5
                    ) * 0.1 * (bounds[d][1] - bounds[d][0])
                    fireflies[i][d] = clamp(
                        fireflies[i][d], bounds[d][0], bounds[d][1]
                    )
                fitnesses[i] = objective_fn(fireflies[i])
                if not minimize:
                    fitnesses[i] = -fitnesses[i]

            best_idx = min(range(n), key=lambda i: fitnesses[i])
            best_fitness = fitnesses[best_idx] if minimize else -fitnesses[best_idx]
            self.history.append(best_fitness)

        best_idx = min(range(n), key=lambda i: fitnesses[i])
        return {
            "best_position": list(fireflies[best_idx]),
            "best_fitness": fitnesses[best_idx] if minimize else -fitnesses[best_idx],
            "history": self.history,
        }


# ===========================================================================
# Artificial Fish Swarm Algorithm (AFSA)
# ===========================================================================

class ArtificialFishSwarm:
    """
    Artificial Fish Swarm Algorithm for optimization.

    Each artificial fish exhibits four behaviors:
    - Prey (foraging): Search for food in the visual field
    - Swarm: Move toward the center of nearby fish
    - Follow: Move toward the best nearby fish
    - Random: Random movement when no better option exists
    """

    def __init__(self, num_fish=20, max_iter=100, visual=2.0, step=0.5,
                 crowd_factor=0.618, try_number=5):
        """
        Initialize AFSA optimizer.

        Args:
            num_fish: Number of artificial fish.
            max_iter: Maximum number of iterations.
            visual: Visual distance (perception range).
            step: Maximum step size.
            crowd_factor: Crowding factor (threshold for swarm/follow).
            try_number: Max random attempts in prey behavior.
        """
        self.num_fish = num_fish
        self.max_iter = max_iter
        self.visual = visual
        self.step = step
        self.crowd_factor = crowd_factor
        self.try_number = try_number
        self.history = []

    def _prey_behavior(self, fish_idx, fish_positions, fish_fitnesses,
                      objective_fn, bounds, minimize):
        """Prey (foraging) behavior: search for better food in visual range."""
        dim = len(bounds)
        current = fish_positions[fish_idx]
        current_fit = fish_fitnesses[fish_idx]

        for _ in range(self.try_number):
            # Generate a random position within visual range
            new_pos = []
            for d in range(dim):
                new_pos.append(
                    current[d] + random.uniform(-self.visual, self.visual)
                )
                new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])

            new_fit = objective_fn(new_pos)
            if minimize:
                if new_fit < current_fit:
                    return new_pos, new_fit
            else:
                if new_fit > current_fit:
                    return new_pos, new_fit

        return current, current_fit

    def _swarm_behavior(self, fish_idx, fish_positions, fish_fitnesses,
                         objective_fn, bounds, minimize):
        """Swarm behavior: move toward center of nearby fish."""
        dim = len(bounds)
        n = len(fish_positions)
        current = fish_positions[fish_idx]
        current_fit = fish_fitnesses[fish_idx]

        # Find neighbors within visual distance
        neighbors = []
        for j in range(n):
            if j == fish_idx:
                continue
            dist = euclidean_distance(current, fish_positions[j])
            if dist < self.visual:
                neighbors.append(j)

        if not neighbors:
            return None, None  # No neighbors, skip swarm behavior

        # Compute center of neighbors
        center = [0.0] * dim
        for j in neighbors:
            for d in range(dim):
                center[d] += fish_positions[j][d]
        for d in range(dim):
            center[d] /= len(neighbors)

        center_fit = objective_fn(center)

        # Check if center is better and not too crowded
        if minimize:
            if center_fit < current_fit:
                # Check crowding
                nf = len(neighbors)
                fc = center_fit * nf
                if fc < current_fit * nf * self.crowd_factor:
                    # Move toward center
                    direction = vec_sub(center, current)
                    dir_len = vec_length(direction)
                    if dir_len > 0:
                        new_pos = vec_add(
                            current,
                            vec_scale(direction, self.step / dir_len)
                        )
                        for d in range(dim):
                            new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
                        return new_pos, objective_fn(new_pos)
        else:
            if center_fit > current_fit:
                nf = len(neighbors)
                if center_fit * nf > current_fit * nf * self.crowd_factor:
                    direction = vec_sub(center, current)
                    dir_len = vec_length(direction)
                    if dir_len > 0:
                        new_pos = vec_add(
                            current,
                            vec_scale(direction, self.step / dir_len)
                        )
                        for d in range(dim):
                            new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
                        return new_pos, objective_fn(new_pos)

        return None, None

    def _follow_behavior(self, fish_idx, fish_positions, fish_fitnesses,
                         objective_fn, bounds, minimize):
        """Follow behavior: move toward the best nearby fish."""
        dim = len(bounds)
        n = len(fish_positions)
        current = fish_positions[fish_idx]
        current_fit = fish_fitnesses[fish_idx]

        # Find the best neighbor within visual distance
        best_j = None
        best_j_fit = None
        for j in range(n):
            if j == fish_idx:
                continue
            dist = euclidean_distance(current, fish_positions[j])
            if dist < self.visual:
                if best_j is None:
                    best_j = j
                    best_j_fit = fish_fitnesses[j]
                else:
                    if minimize:
                        if fish_fitnesses[j] < best_j_fit:
                            best_j = j
                            best_j_fit = fish_fitnesses[j]
                    else:
                        if fish_fitnesses[j] > best_j_fit:
                            best_j = j
                            best_j_fit = fish_fitnesses[j]

        if best_j is None:
            return None, None

        # Check if following is beneficial and not too crowded
        if minimize:
            if best_j_fit < current_fit:
                nf = 1  # simplified: just the best neighbor
                if best_j_fit * nf < current_fit * nf * self.crowd_factor:
                    direction = vec_sub(fish_positions[best_j], current)
                    dir_len = vec_length(direction)
                    if dir_len > 0:
                        new_pos = vec_add(
                            current,
                            vec_scale(direction, self.step / dir_len)
                        )
                        for d in range(dim):
                            new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
                        return new_pos, objective_fn(new_pos)
        else:
            if best_j_fit > current_fit:
                nf = 1
                if best_j_fit * nf > current_fit * nf * self.crowd_factor:
                    direction = vec_sub(fish_positions[best_j], current)
                    dir_len = vec_length(direction)
                    if dir_len > 0:
                        new_pos = vec_add(
                            current,
                            vec_scale(direction, self.step / dir_len)
                        )
                        for d in range(dim):
                            new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
                        return new_pos, objective_fn(new_pos)

        return None, None

    def _random_behavior(self, fish_idx, fish_positions, bounds):
        """Random behavior: move to a random position within visual range."""
        dim = len(bounds)
        current = fish_positions[fish_idx]
        new_pos = []
        for d in range(dim):
            new_pos.append(
                current[d] + random.uniform(-self.step, self.step)
            )
            new_pos[d] = clamp(new_pos[d], bounds[d][0], bounds[d][1])
        return new_pos

    def optimize(self, objective_fn, bounds, minimize=True):
        """
        Run the Artificial Fish Swarm Algorithm.

        Args:
            objective_fn: A callable that takes a list of floats and returns a float.
            bounds: List of (min, max) tuples, one per dimension.
            minimize: If True, minimize the objective; else maximize.

        Returns:
            A dict with keys: 'best_position', 'best_fitness', 'history'.
        """
        n = self.num_fish
        dim = len(bounds)

        # Initialize fish positions
        fish_positions = [generate_random_vector(bounds) for _ in range(n)]
        fish_fitnesses = [objective_fn(f) for f in fish_positions]

        # Global best
        if minimize:
            best_idx = min(range(n), key=lambda i: fish_fitnesses[i])
        else:
            best_idx = max(range(n), key=lambda i: fish_fitnesses[i])
        g_best_position = list(fish_positions[best_idx])
        g_best_fitness = fish_fitnesses[best_idx]

        self.history = [g_best_fitness]

        for iteration in range(self.max_iter):
            for i in range(n):
                # Try behaviors in priority order: prey -> swarm -> follow -> random
                new_pos, new_fit = self._prey_behavior(
                    i, fish_positions, fish_fitnesses, objective_fn, bounds, minimize
                )

                if new_pos is None or new_fit == fish_fitnesses[i]:
                    sw_pos, sw_fit = self._swarm_behavior(
                        i, fish_positions, fish_fitnesses, objective_fn, bounds, minimize
                    )
                    if sw_pos is not None:
                        new_pos, new_fit = sw_pos, sw_fit

                if new_pos is None or new_fit == fish_fitnesses[i]:
                    fw_pos, fw_fit = self._follow_behavior(
                        i, fish_positions, fish_fitnesses, objective_fn, bounds, minimize
                    )
                    if fw_pos is not None:
                        new_pos, new_fit = fw_pos, fw_fit

                if new_pos is None or new_fit == fish_fitnesses[i]:
                    new_pos = self._random_behavior(i, fish_positions, bounds)
                    new_fit = objective_fn(new_pos)

                fish_positions[i] = new_pos
                fish_fitnesses[i] = new_fit

                # Update global best
                if minimize:
                    if new_fit < g_best_fitness:
                        g_best_fitness = new_fit
                        g_best_position = list(new_pos)
                else:
                    if new_fit > g_best_fitness:
                        g_best_fitness = new_fit
                        g_best_position = list(new_pos)

            self.history.append(g_best_fitness)

        return {
            "best_position": g_best_position,
            "best_fitness": g_best_fitness,
            "history": self.history,
        }


# ===========================================================================
# SwarmOracle - Main Engine
# ===========================================================================

class SwarmOracle:
    """
    Main engine that orchestrates all swarm intelligence algorithms.

    Provides a unified interface to run optimization with any or all
    algorithms and compare results.
    """

    ALGORITHM_MAP = {
        "pso": ParticleSwarmOptimizer,
        "aco": AntColonyOptimizer,
        "fa": FireflyOptimizer,
        "afsa": ArtificialFishSwarm,
    }

    def __init__(self, config=None):
        """
        Initialize SwarmOracle engine.

        Args:
            config: Optional Config instance or dict.
        """
        if config is None:
            self._config = {}
        elif hasattr(config, "to_dict"):
            self._config = config.to_dict()
        else:
            self._config = config

    def _make_optimizer(self, algorithm_name):
        """Create an optimizer instance with config parameters."""
        cls = self.ALGORITHM_MAP[algorithm_name]
        algo_config = self._config.get(algorithm_name, {})
        return cls(**algo_config)

    def run_single(self, algorithm_name, objective_fn, bounds, minimize=True):
        """
        Run a single optimization algorithm.

        Args:
            algorithm_name: One of 'pso', 'aco', 'fa', 'afsa'.
            objective_fn: Callable objective function.
            bounds: List of (min, max) tuples.
            minimize: Whether to minimize.

        Returns:
            Optimization result dict.
        """
        if algorithm_name not in self.ALGORITHM_MAP:
            raise ValueError(
                f"Unknown algorithm '{algorithm_name}'. "
                f"Available: {list(self.ALGORITHM_MAP.keys())}"
            )
        optimizer = self._make_optimizer(algorithm_name)
        return optimizer.optimize(objective_fn, bounds, minimize)

    def run_all(self, objective_fn, bounds, minimize=True):
        """
        Run all algorithms on the same objective function.

        Args:
            objective_fn: Callable objective function.
            bounds: List of (min, max) tuples.
            minimize: Whether to minimize.

        Returns:
            Dict mapping algorithm names to their result dicts.
        """
        results = {}
        for name in self.ALGORITHM_MAP:
            results[name] = self.run_single(name, objective_fn, bounds, minimize)
        return results

    def benchmark(self, objective_fn, bounds, minimize=True, num_runs=3):
        """
        Benchmark all algorithms over multiple runs.

        Args:
            objective_fn: Callable objective function.
            bounds: List of (min, max) tuples.
            minimize: Whether to minimize.
            num_runs: Number of runs per algorithm.

        Returns:
            Dict with benchmark statistics per algorithm.
        """
        stats = {}
        for name in self.ALGORITHM_MAP:
            all_fitnesses = []
            all_positions = []
            for _ in range(num_runs):
                result = self.run_single(name, objective_fn, bounds, minimize)
                all_fitnesses.append(result["best_fitness"])
                all_positions.append(result["best_position"])

            best_fit = min(all_fitnesses) if minimize else max(all_fitnesses)
            worst_fit = max(all_fitnesses) if minimize else min(all_fitnesses)
            avg_fit = sum(all_fitnesses) / len(all_fitnesses)

            stats[name] = {
                "best_fitness": best_fit,
                "worst_fitness": worst_fit,
                "avg_fitness": avg_fit,
                "best_position": all_positions[
                    all_fitnesses.index(best_fit)
                ],
                "num_runs": num_runs,
            }
        return stats
