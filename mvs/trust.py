from __future__ import annotations

import random


class TrustMatrix:
    def __init__(self, agent_count: int, initial_trust: float = 0.5):
        self.agent_count = agent_count
        self.active_agents = set(range(agent_count))
        self.scores = {
            buyer_id: {
                seller_id: initial_trust
                for seller_id in range(agent_count)
                if seller_id != buyer_id
            }
            for buyer_id in range(agent_count)
        }
        self.neighbors = {
            agent_id: {
                other_id
                for other_id in range(agent_count)
                if other_id != agent_id and abs(other_id - agent_id) <= 3
            }
            for agent_id in range(agent_count)
        }

    def get(self, buyer_id: int, seller_id: int) -> float:
        return self.scores[buyer_id][seller_id]

    def update(self, buyer_id: int, seller_id: int, outcome_good: bool, lied: bool) -> float:
        old_score = self.get(buyer_id, seller_id)
        if outcome_good and not lied:
            new_score = old_score + 0.08 * (1.0 - old_score)
        elif outcome_good:
            new_score = old_score - 0.06 * old_score
        else:
            penalty = 0.18 if lied else 0.10
            new_score = old_score * (1.0 - penalty)

        self.scores[buyer_id][seller_id] = min(1.0, max(0.0, new_score))
        return self.scores[buyer_id][seller_id]

    def update_advanced(
        self,
        buyer_id: int,
        seller_id: int,
        utility_good: bool,
        lied: bool,
        detected: bool,
    ) -> float:
        old_score = self.get(buyer_id, seller_id)
        if detected:
            new_score = old_score * 0.45
        elif utility_good and not lied:
            new_score = old_score + 0.10 * (1.0 - old_score)
        elif utility_good:
            new_score = old_score - 0.04 * old_score
        else:
            new_score = old_score * (0.72 if lied else 0.86)

        self.scores[buyer_id][seller_id] = min(1.0, max(0.0, new_score))
        return self.scores[buyer_id][seller_id]

    def seller_reputation(self, seller_id: int) -> float:
        values = [
            seller_scores[seller_id]
            for buyer_id, seller_scores in self.scores.items()
            if buyer_id in self.active_agents and seller_id in seller_scores
        ]
        return sum(values) / len(values) if values else 0.5

    def network_exposure(self, agent_id: int) -> float:
        active_neighbors = self.neighbors.get(agent_id, set()) & self.active_agents
        if not self.active_agents:
            return 0.0
        return min(1.0, len(active_neighbors) / max(1, len(self.active_agents) - 1))

    def spread_reputation(
        self,
        source_id: int,
        seller_id: int,
        penalty: float,
        decay: float,
        rng: random.Random,
    ) -> None:
        # Rumors travel only through local graph neighbors and weaken at each hop.
        frontier = [(neighbor, penalty * decay) for neighbor in self.neighbors.get(source_id, set())]
        visited = {source_id}
        while frontier:
            listener_id, effect = frontier.pop(0)
            if listener_id in visited or listener_id not in self.active_agents:
                continue
            visited.add(listener_id)
            if seller_id in self.scores.get(listener_id, {}) and rng.random() < effect:
                self.scores[listener_id][seller_id] = max(
                    0.0,
                    self.scores[listener_id][seller_id] - effect,
                )
            if effect * decay >= 0.02:
                for neighbor in self.neighbors.get(listener_id, set()):
                    frontier.append((neighbor, effect * decay))

    def remove_agent(self, agent_id: int) -> None:
        self.active_agents.discard(agent_id)
        self.scores.pop(agent_id, None)
        for seller_scores in self.scores.values():
            seller_scores.pop(agent_id, None)
        self.neighbors.pop(agent_id, None)
        for neighbors in self.neighbors.values():
            neighbors.discard(agent_id)

    def mean_trust(self) -> float:
        values = [
            score
            for seller_scores in self.scores.values()
            for score in seller_scores.values()
        ]
        return sum(values) / len(values) if values else 0.0
