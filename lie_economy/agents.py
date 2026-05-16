from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any


STRATEGIES = ("honest", "opportunist", "liar")
ACTION_TRUTH = "truth"
ACTION_PARTIAL_EXAGGERATION = "partial_exaggeration"
ACTION_FULL_LIE = "full_lie"
DECEPTION_ACTIONS = (ACTION_TRUTH, ACTION_PARTIAL_EXAGGERATION, ACTION_FULL_LIE)
STRATEGY_TO_ACTION = {
    "honest": ACTION_TRUTH,
    "truth": ACTION_TRUTH,
    "opportunist": ACTION_PARTIAL_EXAGGERATION,
    "partial_exaggeration": ACTION_PARTIAL_EXAGGERATION,
    "liar": ACTION_FULL_LIE,
    "full_lie": ACTION_FULL_LIE,
}


@dataclass(frozen=True)
class DecisionRecord:
    step: int | None
    decision_type: str
    strategy: str
    action: str
    partner_id: int | None
    probability: float | None
    random_draw: float | None
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class Agent:
    agent_id: int
    strategy: str
    trust: dict[int, float]
    wealth: float = 0.0
    transactions: int = 0
    lies_told: int = 0
    good_deliveries: int = 0
    recent_payoff: float = 0.0
    metadata: dict[str, float] = field(default_factory=dict)
    decision_log: list[DecisionRecord] = field(default_factory=list)

    def decide_to_lie(self, buyer_id: int, rng: random.Random) -> bool:
        action = self.choose_deception_action(
            partner_id=buyer_id,
            rng=rng,
            step=None,
            context={"legacy_decision": "decide_to_lie"},
        )
        return action in {ACTION_PARTIAL_EXAGGERATION, ACTION_FULL_LIE}

    def choose_deception_action(
        self,
        partner_id: int,
        rng: random.Random,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> str:
        normalized = normalize_strategy(self.strategy)
        partner_trust = self.trust.get(partner_id, 0.5)
        context_payload = dict(context or {})
        context_payload["partner_trust"] = partner_trust

        if normalized == ACTION_TRUTH:
            return self._log_decision(
                step=step,
                decision_type="deception_action",
                action=ACTION_TRUTH,
                partner_id=partner_id,
                probability=0.0,
                random_draw=None,
                context=context_payload,
            )

        if normalized == ACTION_FULL_LIE:
            return self._log_decision(
                step=step,
                decision_type="deception_action",
                action=ACTION_FULL_LIE,
                partner_id=partner_id,
                probability=1.0,
                random_draw=None,
                context=context_payload,
            )

        full_lie_probability = self._partial_strategy_full_lie_probability(partner_trust)
        draw = rng.random()
        action = ACTION_FULL_LIE if draw < full_lie_probability else ACTION_PARTIAL_EXAGGERATION
        return self._log_decision(
            step=step,
            decision_type="deception_action",
            action=action,
            partner_id=partner_id,
            probability=full_lie_probability,
            random_draw=draw,
            context=context_payload,
        )

    def choose_strategy(
        self,
        candidate_strategies: list[str] | tuple[str, ...],
        candidate_scores: dict[str, float],
        rng: random.Random,
        step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> str:
        if not candidate_strategies:
            raise ValueError("candidate_strategies must not be empty.")

        ordered_candidates = list(candidate_strategies)
        weights = [
            max(candidate_scores.get(strategy, 0.0), 0.0)
            for strategy in ordered_candidates
        ]
        if sum(weights) == 0:
            weights = [1.0 for _ in ordered_candidates]

        selected = rng.choices(ordered_candidates, weights=weights, k=1)[0]
        probability = weights[ordered_candidates.index(selected)] / sum(weights)
        self.strategy = selected
        self._log_decision(
            step=step,
            decision_type="strategy_selection",
            action=normalize_strategy(selected),
            partner_id=None,
            probability=probability,
            random_draw=None,
            context={
                **dict(context or {}),
                "candidate_scores": dict(candidate_scores),
            },
        )
        return selected

    def record_payoff(self, payoff: float) -> None:
        self.wealth += payoff
        self.recent_payoff += payoff
        self.transactions += 1

    def reset_recent_payoff(self) -> None:
        self.recent_payoff = 0.0

    def record_outcome(self, event: dict[str, Any]) -> None:
        payoff = float(event.get("payoff", 0.0))
        self.record_payoff(payoff)
        if event.get("lied", False):
            self.lies_told += 1
        if event.get("good_quality", False):
            self.good_deliveries += 1

    def _partial_strategy_full_lie_probability(self, partner_trust: float) -> float:
        base_probability = self.metadata.get("base_lie_probability", 0.15)
        trust_sensitivity = self.metadata.get("trust_exploitation_sensitivity", 0.65)
        probability = base_probability + trust_sensitivity * partner_trust
        return max(0.0, min(1.0, probability))

    def _log_decision(
        self,
        step: int | None,
        decision_type: str,
        action: str,
        partner_id: int | None,
        probability: float | None,
        random_draw: float | None,
        context: dict[str, Any],
    ) -> str:
        self.decision_log.append(
            DecisionRecord(
                step=step,
                decision_type=decision_type,
                strategy=self.strategy,
                action=action,
                partner_id=partner_id,
                probability=probability,
                random_draw=random_draw,
                context=context,
            )
        )
        return action


def initialize_agents(
    size: int,
    strategies: dict[str, float],
    initial_trust: float,
    rng: random.Random,
) -> list[Agent]:
    normalized = _normalize_strategy_mix(strategies)
    labels = list(normalized)
    weights = [normalized[label] for label in labels]
    agents: list[Agent] = []

    for agent_id in range(size):
        strategy = rng.choices(labels, weights=weights, k=1)[0]
        trust = {
            other_id: initial_trust
            for other_id in range(size)
            if other_id != agent_id
        }
        agents.append(Agent(agent_id=agent_id, strategy=strategy, trust=trust))

    return agents


def _normalize_strategy_mix(strategies: dict[str, float]) -> dict[str, float]:
    unknown = sorted(strategy for strategy in strategies if strategy not in STRATEGY_TO_ACTION)
    if unknown:
        raise ValueError(f"Unknown strategies: {unknown}")

    total = sum(strategies.values())
    if total <= 0:
        raise ValueError("Strategy weights must sum to a positive value.")

    return {strategy: weight / total for strategy, weight in strategies.items()}


def normalize_strategy(strategy: str) -> str:
    try:
        return STRATEGY_TO_ACTION[strategy]
    except KeyError as exc:
        raise ValueError(f"Unknown strategy: {strategy}") from exc
