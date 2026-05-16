from __future__ import annotations

import random


Network = dict[int, set[int]]


def build_network(size: int, average_degree: int, rewiring_probability: float, rng: random.Random) -> Network:
    if size < 2:
        raise ValueError("Population size must be at least 2.")

    degree = max(1, min(average_degree, size - 1))
    if degree % 2 == 1 and degree < size - 1:
        degree += 1

    network: Network = {node: set() for node in range(size)}
    half_degree = degree // 2

    for node in range(size):
        for offset in range(1, half_degree + 1):
            _connect(network, node, (node + offset) % size)

    for node in range(size):
        for neighbor in list(network[node]):
            if node < neighbor and rng.random() < rewiring_probability:
                candidates = [
                    candidate
                    for candidate in range(size)
                    if candidate != node and candidate not in network[node]
                ]
                if candidates:
                    _disconnect(network, node, neighbor)
                    _connect(network, node, rng.choice(candidates))

    return network


def choose_partner(
    buyer_id: int,
    trust: dict[int, float],
    network: Network,
    trust_bias: float,
    exploration_rate: float,
    rng: random.Random,
) -> int:
    if rng.random() < exploration_rate:
        candidates = [agent_id for agent_id in trust if agent_id != buyer_id]
    else:
        candidates = sorted(network[buyer_id])
        if not candidates:
            candidates = [agent_id for agent_id in trust if agent_id != buyer_id]

    weights = [(max(trust[candidate], 0.001) ** trust_bias) for candidate in candidates]
    return rng.choices(candidates, weights=weights, k=1)[0]


def _connect(network: Network, a: int, b: int) -> None:
    network[a].add(b)
    network[b].add(a)


def _disconnect(network: Network, a: int, b: int) -> None:
    network[a].discard(b)
    network[b].discard(a)
