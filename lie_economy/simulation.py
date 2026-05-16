from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path
from typing import Any

from lie_economy.agents import Agent, STRATEGIES, initialize_agents
from lie_economy.config import ExperimentConfig
from lie_economy.logging_utils import append_jsonl, close_logger, configure_logger, create_run_dir, write_json, write_metrics_csv
from lie_economy.metrics import collect_metrics
from lie_economy.network import Network, build_network, choose_partner


@dataclass
class SimulationResult:
    run_dir: Path
    summary: dict[str, Any]
    metrics: list[dict[str, float]]


class Simulation:
    def __init__(self, config: ExperimentConfig, run_dir: Path | None = None):
        self.config = config
        self.rng = random.Random(config.seed)
        self.run_dir = run_dir
        self.agents: list[Agent] = []
        self.network: Network = {}
        self.metrics: list[dict[str, float]] = []

    def run(self) -> SimulationResult:
        if self.run_dir is None:
            self.run_dir = create_run_dir(self.config.logging.run_dir, self.config.name, self.config.seed)
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        logger = configure_logger(self.run_dir)
        try:
            write_json(self.run_dir / "config.json", self.config.to_dict())

            logger.info("Starting experiment=%s seed=%s", self.config.name, self.config.seed)
            self._initialize()

            for round_index in range(self.config.market.rounds + 1):
                if self._should_collect_metrics(round_index):
                    self.metrics.append(collect_metrics(round_index, self.agents, self.network))
                if round_index == self.config.market.rounds:
                    break

                self._run_round(round_index)
                if self.config.evolution.enabled and self._should_evolve(round_index + 1):
                    self._evolve_strategies()

            summary = self._summary()
            write_metrics_csv(self.run_dir / "metrics.csv", self.metrics)
            write_json(self.run_dir / "summary.json", summary)
            logger.info("Finished experiment=%s collapse_index=%.4f", self.config.name, summary["final_collapse_index"])

            return SimulationResult(run_dir=self.run_dir, summary=summary, metrics=self.metrics)
        finally:
            close_logger(logger)

    def _initialize(self) -> None:
        population = self.config.population
        network = self.config.network
        self.agents = initialize_agents(
            size=population.size,
            strategies=population.strategies,
            initial_trust=population.initial_trust,
            rng=self.rng,
        )
        self.network = build_network(
            size=population.size,
            average_degree=network.average_degree,
            rewiring_probability=network.rewiring_probability,
            rng=self.rng,
        )

    def _run_round(self, round_index: int) -> None:
        for _ in range(self.config.market.transactions_per_round):
            buyer = self.rng.choice(self.agents)
            seller_id = choose_partner(
                buyer_id=buyer.agent_id,
                trust=buyer.trust,
                network=self.network,
                trust_bias=self.config.network.trust_bias,
                exploration_rate=self.config.network.exploration_rate,
                rng=self.rng,
            )
            seller = self.agents[seller_id]
            event = self._transact(round_index, buyer, seller)
            if self.rng.random() < self.config.logging.event_sample_rate:
                append_jsonl(self.run_dir / "events.jsonl", event)

        self._decay_trust()

    def _transact(self, round_index: int, buyer: Agent, seller: Agent) -> dict[str, Any]:
        market = self.config.market
        lied = seller.decide_to_lie(buyer.agent_id, self.rng)
        quality_probability = market.lie_quality_probability if lied else market.honest_quality_probability
        good_quality = self.rng.random() < quality_probability

        buyer_payoff = (market.buyer_value_good if good_quality else market.buyer_value_bad) - market.price
        seller_cost = market.lie_cost if lied else market.honest_cost
        seller_payoff = market.price - seller_cost

        buyer.record_payoff(buyer_payoff)
        seller.record_payoff(seller_payoff)
        if lied:
            seller.lies_told += 1
        if good_quality:
            seller.good_deliveries += 1

        old_trust = buyer.trust[seller.agent_id]
        if good_quality:
            new_trust = old_trust + market.trust_reward * (1.0 - old_trust)
        else:
            penalty = market.trust_penalty * (1.4 if lied else 1.0)
            new_trust = old_trust * (1.0 - penalty)
        buyer.trust[seller.agent_id] = max(0.0, min(1.0, new_trust))

        return {
            "round": round_index,
            "buyer": buyer.agent_id,
            "seller": seller.agent_id,
            "seller_strategy": seller.strategy,
            "lied": lied,
            "good_quality": good_quality,
            "buyer_payoff": buyer_payoff,
            "seller_payoff": seller_payoff,
            "trust_before": old_trust,
            "trust_after": buyer.trust[seller.agent_id],
        }

    def _decay_trust(self) -> None:
        decay = self.config.market.trust_decay
        baseline = self.config.population.initial_trust
        for agent in self.agents:
            for other_id, trust in agent.trust.items():
                agent.trust[other_id] = trust + decay * (baseline - trust)

    def _evolve_strategies(self) -> None:
        evolution = self.config.evolution
        for agent in self.agents:
            if self.rng.random() < evolution.mutation_rate:
                agent.strategy = self.rng.choice(STRATEGIES)
                continue

            if self.rng.random() >= evolution.imitation_rate or not self.network[agent.agent_id]:
                continue

            neighbor_id = self.rng.choice(sorted(self.network[agent.agent_id]))
            neighbor = self.agents[neighbor_id]
            if neighbor.recent_payoff > agent.recent_payoff:
                agent.strategy = neighbor.strategy

        for agent in self.agents:
            agent.reset_recent_payoff()

    def _should_collect_metrics(self, round_index: int) -> bool:
        interval = self.config.logging.metrics_interval_rounds
        return interval > 0 and round_index % interval == 0

    def _should_evolve(self, round_index: int) -> bool:
        interval = self.config.evolution.interval_rounds
        return interval > 0 and round_index % interval == 0

    def _summary(self) -> dict[str, Any]:
        final_metrics = self.metrics[-1] if self.metrics else collect_metrics(-1, self.agents, self.network)
        return {
            "experiment": self.config.name,
            "seed": self.config.seed,
            "rounds": self.config.market.rounds,
            "population_size": self.config.population.size,
            "total_transactions": sum(agent.transactions for agent in self.agents),
            "total_lies": sum(agent.lies_told for agent in self.agents),
            "final_lie_rate": final_metrics["lie_rate"],
            "final_mean_trust": final_metrics["mean_trust"],
            "final_collapse_index": final_metrics["collapse_index"],
            "final_strategy_mix": {
                strategy: final_metrics[f"strategy_{strategy}"]
                for strategy in STRATEGIES
            },
        }
