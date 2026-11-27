"""
GA Assignment - Genetic Algorithm for Delivery Route Optimisation

A delivery van starts at depot A, visits B, C, D, E, F and G exactly once,
and returns to A. The GA searches for the visiting order with the shortest
total distance.

Run: python ga_delivery_route.py
"""

import numpy as np

# ---------------------------------------------------------------------
# Distance matrix (km). Symmetric. Index 0 = depot A.
# ---------------------------------------------------------------------
LOCATIONS = ["A", "B", "C", "D", "E", "F", "G"]
DISTANCE = np.array([
    #  A  B  C  D  E  F  G
    [0, 4, 8, 6, 7, 9, 5],  # A
    [4, 0, 5, 7, 3, 8, 6],  # B
    [8, 5, 0, 4, 6, 3, 7],  # C
    [6, 7, 4, 0, 5, 6, 8],  # D
    [7, 3, 6, 5, 0, 4, 6],  # E
    [9, 8, 3, 6, 4, 0, 5],  # F
    [5, 6, 7, 8, 6, 5, 0],  # G
])

DELIVERY_STOPS = list(range(1, len(LOCATIONS)))  # B..G as indices 1..6

# GA settings
SEED = 42
POP_SIZE = 50
GENERATIONS = 100
TOURNAMENT_SIZE = 3
MUTATION_RATE = 0.2
N_ELITE = 2


def route_distance(chromosome):
    """Total distance of A -> chromosome stops -> A."""
    full_route = [0] + list(chromosome) + [0]
    return sum(DISTANCE[full_route[i], full_route[i + 1]]
               for i in range(len(full_route) - 1))


def create_population(rng):
    """Each chromosome is a random ordering of the six delivery stops."""
    return [list(rng.permutation(DELIVERY_STOPS)) for _ in range(POP_SIZE)]


def tournament_selection(population, distances, rng):
    """Pick three routes at random and return the shortest one."""
    contestants = rng.choice(len(population), TOURNAMENT_SIZE, replace=False)
    winner = min(contestants, key=lambda i: distances[i])
    return population[winner]


def ordered_crossover(parent1, parent2, rng):
    """Order crossover (OX): keep a slice of parent 1, fill the rest in
    parent 2's order. Every stop appears exactly once in the child."""
    size = len(parent1)
    start, end = sorted(rng.choice(size, 2, replace=False))
    child = [None] * size
    child[start:end + 1] = parent1[start:end + 1]
    remaining = [stop for stop in parent2 if stop not in child]
    for i in range(size):
        if child[i] is None:
            child[i] = remaining.pop(0)
    return child


def swap_mutation(chromosome, rng):
    """With a small probability, swap two stops. The route stays valid."""
    chromosome = chromosome.copy()
    if rng.random() < MUTATION_RATE:
        i, j = rng.choice(len(chromosome), 2, replace=False)
        chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
    return chromosome


def to_names(chromosome):
    return " -> ".join(LOCATIONS[i] for i in [0] + list(chromosome) + [0])


def run_ga(seed=SEED):
    rng = np.random.default_rng(seed)
    population = create_population(rng)
    best_route, best_distance = None, float("inf")

    for generation in range(1, GENERATIONS + 1):
        # 1. Evaluate fitness (total distance, lower is better)
        distances = [route_distance(route) for route in population]

        # Track the best route found so far
        gen_best = int(np.argmin(distances))
        if distances[gen_best] < best_distance:
            best_distance = distances[gen_best]
            best_route = population[gen_best].copy()
            print(f"Generation {generation:3d}: new best {best_distance} km  "
                  f"{to_names(best_route)}")

        # 2. Elitism: copy the best routes unchanged
        ranked = np.argsort(distances)
        next_population = [population[i].copy() for i in ranked[:N_ELITE]]

        # 3. Selection, crossover and mutation to fill the rest
        while len(next_population) < POP_SIZE:
            parent1 = tournament_selection(population, distances, rng)
            parent2 = tournament_selection(population, distances, rng)
            child = ordered_crossover(parent1, parent2, rng)
            child = swap_mutation(child, rng)
            next_population.append(child)

        population = next_population

    return best_route, best_distance


if __name__ == "__main__":
    print("Genetic Algorithm - Delivery Route Optimisation")
    print(f"Seed {SEED} | population {POP_SIZE} | generations {GENERATIONS}\n")
    route, distance = run_ga()
    print("\nBest route:", to_names(route))
    print(f"Total distance: {distance} km")
