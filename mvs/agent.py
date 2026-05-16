from __future__ import annotations

from dataclasses import dataclass, field
import random


TRUTH = "Truth"
PARTIAL_LIE = "Partial Lie"
FULL_LIE = "Full Lie"
STRATEGIES = (TRUTH, PARTIAL_LIE, FULL_LIE)

OPPORTUNIST = "Opportunist"
IDEALIST = "Idealist"
MANIPULATOR = "Manipulator"
PRAGMATIST = "Pragmatist"
PERSONALITIES = (OPPORTUNIST, IDEALIST, MANIPULATOR, PRAGMATIST)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


@dataclass
class Decision:
    round_index: int
    buyer_id: int
    strategy: str
    action: str
    probability: float
    random_draw: float | None


@dataclass
class Agent:
    agent_id: int
    strategy: str
    personality: str
    greed: float
    fear: float
    frustration: float
    attachment: float
    wealth: float = 0.0
    transactions: int = 0
    lies_told: int = 0
    recent_payoff: float = 0.0
    risk_aversion: float = 0.5
    patience: float = 0.9
    moral_cost: float = 0.2
    memory_capacity: int = 12
    active: bool = True
    strategy_weights: dict[str, float] = field(default_factory=dict)
    payoff_memory: list[float] = field(default_factory=list)
    positive_interactions: dict[int, int] = field(default_factory=dict)
    decision_log: list[Decision] = field(default_factory=list)

    def choose_action(
        self,
        buyer_id: int,
        round_index: int,
        rng: random.Random,
        buyer_trust: float,
        seller_trust: float,
        advanced: bool = False,
    ) -> str:
        self.strategy = self.choose_strategy(
            buyer_trust=buyer_trust,
            seller_trust=seller_trust,
            advanced=advanced,
        )
        if self.strategy == TRUTH:
            return self._record_decision(
                round_index=round_index,
                buyer_id=buyer_id,
                action=TRUTH,
                probability=0.0,
                random_draw=None,
            )

        if self.strategy == FULL_LIE:
            return self._record_decision(
                round_index=round_index,
                buyer_id=buyer_id,
                action=FULL_LIE,
                probability=1.0,
                random_draw=None,
            )

        probability = 0.5
        draw = rng.random()
        action = PARTIAL_LIE if draw < probability else TRUTH
        return self._record_decision(
            round_index=round_index,
            buyer_id=buyer_id,
            action=action,
            probability=probability,
            random_draw=draw,
        )

    def choose_strategy(self, buyer_trust: float, seller_trust: float, advanced: bool = False) -> str:
        payoff_pressure = _clamp((self.recent_payoff + 1.0) / 2.0)
        scores = {
            TRUTH: 0.25 + (1.0 - self.greed) * 0.35 + self.attachment * 0.25 + seller_trust * 0.20,
            PARTIAL_LIE: 0.25 + self.greed * 0.30 + buyer_trust * 0.25 + self.frustration * 0.20,
            FULL_LIE: 0.15 + self.greed * 0.45 + buyer_trust * 0.35 + self.frustration * 0.25,
        }

        if self.personality == OPPORTUNIST:
            scores[PARTIAL_LIE] += 0.25
            scores[FULL_LIE] += 0.10
            scores[TRUTH] += payoff_pressure * 0.10
        elif self.personality == IDEALIST:
            scores[TRUTH] += 0.55
            scores[FULL_LIE] -= 0.25
        elif self.personality == MANIPULATOR:
            scores[FULL_LIE] += 0.35
            scores[PARTIAL_LIE] += 0.20
        elif self.personality == PRAGMATIST:
            scores[TRUTH] += seller_trust * 0.25
            scores[PARTIAL_LIE] += (1.0 - self.fear) * 0.20

        scores[TRUTH] += self.fear * 0.25
        scores[FULL_LIE] -= self.fear * 0.20
        scores[PARTIAL_LIE] += (1.0 - payoff_pressure) * 0.15
        scores[FULL_LIE] += (1.0 - payoff_pressure) * 0.20

        if advanced:
            # Psychology modifies incentives: risk and morality suppress lying,
            # while low patience makes short-term deception more attractive.
            scores[TRUTH] += self.risk_aversion * 0.20 + self.moral_cost * 0.35
            scores[PARTIAL_LIE] += (1.0 - self.patience) * 0.15 - self.moral_cost * 0.15
            scores[FULL_LIE] += (1.0 - self.patience) * 0.25 - self.risk_aversion * 0.25
            for strategy in STRATEGIES:
                scores[strategy] += self.strategy_weights.get(strategy, 1.0) * 0.20

        return max(STRATEGIES, key=lambda strategy: (scores[strategy], -STRATEGIES.index(strategy)))

    def apply_payoff(self, payoff: float) -> None:
        self.wealth += payoff
        self.transactions += 1
        self.recent_payoff = payoff
        self.payoff_memory.append(payoff)
        if len(self.payoff_memory) > self.memory_capacity:
            self.payoff_memory.pop(0)

    def reinforce_strategy(self, strategy: str, payoff: float, learning_rate: float = 0.08) -> None:
        baseline = sum(self.payoff_memory) / len(self.payoff_memory) if self.payoff_memory else 0.0
        reward = payoff - baseline
        for candidate in STRATEGIES:
            current = self.strategy_weights.get(candidate, 1.0)
            if candidate == strategy:
                self.strategy_weights[candidate] = _clamp(current + learning_rate * reward) + 0.05
            else:
                self.strategy_weights[candidate] = max(0.05, current - learning_rate * reward / 2)

    def update_emotions(
        self,
        *,
        counterparty_id: int,
        transaction_failed: bool,
        successful_lie: bool,
        trust_loss: bool,
        positive_interaction: bool,
    ) -> None:
        if transaction_failed:
            self.frustration = _clamp(self.frustration + 0.08)
        else:
            self.frustration = _clamp(self.frustration - 0.03)

        if successful_lie:
            self.greed = _clamp(self.greed + 0.07)
        else:
            self.greed = _clamp(self.greed - 0.01)

        if trust_loss:
            self.fear = _clamp(self.fear + 0.06)
        else:
            self.fear = _clamp(self.fear - 0.02)

        if positive_interaction:
            streak = self.positive_interactions.get(counterparty_id, 0) + 1
            self.positive_interactions[counterparty_id] = streak
            if streak >= 2:
                self.attachment = _clamp(self.attachment + 0.05)
        else:
            self.positive_interactions[counterparty_id] = 0
            self.attachment = _clamp(self.attachment - 0.01)

    def _record_decision(
        self,
        round_index: int,
        buyer_id: int,
        action: str,
        probability: float,
        random_draw: float | None,
    ) -> str:
        self.decision_log.append(
            Decision(
                round_index=round_index,
                buyer_id=buyer_id,
                strategy=self.strategy,
                action=action,
                probability=probability,
                random_draw=random_draw,
            )
        )
        if action in {PARTIAL_LIE, FULL_LIE}:
            self.lies_told += 1
        return action


def create_agents(count: int, rng: random.Random) -> list[Agent]:
    agents: list[Agent] = []
    for agent_id in range(count):
        personality = rng.choice(PERSONALITIES)
        agents.append(
            Agent(
                agent_id=agent_id,
                strategy=rng.choice(STRATEGIES),
                personality=personality,
                greed=_initial_emotion(personality, "greed", rng),
                fear=_initial_emotion(personality, "fear", rng),
                frustration=_initial_emotion(personality, "frustration", rng),
                attachment=_initial_emotion(personality, "attachment", rng),
                risk_aversion=_initial_psychology(personality, "risk_aversion", rng),
                patience=_initial_psychology(personality, "patience", rng),
                moral_cost=_initial_psychology(personality, "moral_cost", rng),
                memory_capacity=rng.randint(8, 20),
                strategy_weights={strategy: 1.0 for strategy in STRATEGIES},
            )
        )
    return agents


def _initial_emotion(personality: str, emotion: str, rng: random.Random) -> float:
    baselines = {
        OPPORTUNIST: {"greed": 0.60, "fear": 0.25, "frustration": 0.30, "attachment": 0.20},
        IDEALIST: {"greed": 0.20, "fear": 0.30, "frustration": 0.20, "attachment": 0.55},
        MANIPULATOR: {"greed": 0.70, "fear": 0.20, "frustration": 0.35, "attachment": 0.15},
        PRAGMATIST: {"greed": 0.40, "fear": 0.35, "frustration": 0.25, "attachment": 0.35},
    }
    return _clamp(baselines[personality][emotion] + rng.uniform(-0.08, 0.08))


def _initial_psychology(personality: str, variable: str, rng: random.Random) -> float:
    baselines = {
        OPPORTUNIST: {"risk_aversion": 0.35, "patience": 0.45, "moral_cost": 0.20},
        IDEALIST: {"risk_aversion": 0.60, "patience": 0.75, "moral_cost": 0.75},
        MANIPULATOR: {"risk_aversion": 0.25, "patience": 0.60, "moral_cost": 0.10},
        PRAGMATIST: {"risk_aversion": 0.50, "patience": 0.65, "moral_cost": 0.40},
    }
    return _clamp(baselines[personality][variable] + rng.uniform(-0.10, 0.10))
