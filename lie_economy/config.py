from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PopulationConfig:
    size: int = 100
    initial_trust: float = 0.5
    strategies: dict[str, float] = field(
        default_factory=lambda: {"honest": 0.4, "opportunist": 0.4, "liar": 0.2}
    )


@dataclass(frozen=True)
class NetworkConfig:
    topology: str = "small_world"
    average_degree: int = 6
    rewiring_probability: float = 0.08
    trust_bias: float = 2.0
    exploration_rate: float = 0.08


@dataclass(frozen=True)
class MarketConfig:
    rounds: int = 500
    transactions_per_round: int = 100
    honest_quality_probability: float = 0.82
    lie_quality_probability: float = 0.25
    price: float = 1.0
    honest_cost: float = 0.45
    lie_cost: float = 0.12
    buyer_value_good: float = 1.6
    buyer_value_bad: float = 0.0
    trust_reward: float = 0.04
    trust_penalty: float = 0.12
    trust_decay: float = 0.002


@dataclass(frozen=True)
class EvolutionConfig:
    enabled: bool = True
    interval_rounds: int = 20
    imitation_rate: float = 0.12
    mutation_rate: float = 0.01


@dataclass(frozen=True)
class LoggingConfig:
    run_dir: str = "runs"
    event_sample_rate: float = 0.05
    metrics_interval_rounds: int = 1


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "baseline"
    seed: int = 7
    population: PopulationConfig = field(default_factory=PopulationConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        defaults = cls()
        return cls(
            name=data.get("name", defaults.name),
            seed=int(data.get("seed", defaults.seed)),
            population=PopulationConfig(**data.get("population", {})),
            network=NetworkConfig(**data.get("network", {})),
            market=MarketConfig(**data.get("market", {})),
            evolution=EvolutionConfig(**data.get("evolution", {})),
            logging=LoggingConfig(**data.get("logging", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "population": self.population.__dict__,
            "network": self.network.__dict__,
            "market": self.market.__dict__,
            "evolution": self.evolution.__dict__,
            "logging": self.logging.__dict__,
        }
