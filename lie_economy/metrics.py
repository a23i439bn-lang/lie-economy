from __future__ import annotations

from collections import Counter
from statistics import mean

from lie_economy.agents import Agent, STRATEGIES
from lie_economy.network import Network


def collect_metrics(round_index: int, agents: list[Agent], network: Network) -> dict[str, float]:
    strategies = Counter(agent.strategy for agent in agents)
    lie_count = sum(agent.lies_told for agent in agents)
    transaction_count = sum(agent.transactions for agent in agents)
    trust_values = [
        trust
        for agent in agents
        for trust in agent.trust.values()
    ]
    wealth_values = [agent.wealth for agent in agents]

    metrics = {
        "round": float(round_index),
        "lie_rate": _ratio(lie_count, transaction_count),
        "mean_trust": mean(trust_values) if trust_values else 0.0,
        "trust_inequality": gini(trust_values),
        "mean_wealth": mean(wealth_values) if wealth_values else 0.0,
        "wealth_inequality": gini(wealth_values),
        "network_fragmentation": fragmentation(network, agents),
        "collapse_index": collapse_index(agents, trust_values),
    }

    total = len(agents)
    for strategy in STRATEGIES:
        metrics[f"strategy_{strategy}"] = _ratio(strategies[strategy], total)

    return metrics


def gini(values: list[float]) -> float:
    if not values:
        return 0.0
    minimum = min(values)
    if minimum < 0:
        values = [value - minimum for value in values]
    sorted_values = sorted(values)
    total = sum(sorted_values)
    if total == 0:
        return 0.0

    weighted_sum = sum((index + 1) * value for index, value in enumerate(sorted_values))
    count = len(sorted_values)
    return (2 * weighted_sum) / (count * total) - (count + 1) / count


def fragmentation(network: Network, agents: list[Agent]) -> float:
    if not agents:
        return 0.0

    active_edges = 0
    possible_edges = 0
    for agent in agents:
        for neighbor in network[agent.agent_id]:
            if neighbor > agent.agent_id:
                possible_edges += 1
                if agent.trust.get(neighbor, 0.0) >= 0.35:
                    active_edges += 1

    if possible_edges == 0:
        return 1.0
    return 1.0 - active_edges / possible_edges


def collapse_index(agents: list[Agent], trust_values: list[float]) -> float:
    if not agents or not trust_values:
        return 0.0
    low_trust = sum(1 for trust in trust_values if trust < 0.2) / len(trust_values)
    inactive = sum(1 for agent in agents if agent.transactions == 0) / len(agents)
    return 0.7 * low_trust + 0.3 * inactive


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
