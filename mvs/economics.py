from __future__ import annotations

from dataclasses import dataclass
import random


BASIC = "basic"
ADVANCED = "advanced"
CONTRACT = "contract"
NETWORKED = "networked"
MODES = (BASIC, ADVANCED, CONTRACT, NETWORKED)


@dataclass(frozen=True)
class EconomyConfig:
    mode: str = BASIC
    base_price: float = 1.0
    quality_value_multiplier: float = 2.0
    rumor_decay: float = 0.55
    detection_sensitivity: float = 0.70
    bankruptcy_threshold: float = 0.0
    contract_probability: float = 0.25
    contract_duration: int = 3
    deferred_payment_share: float = 0.45
    subscription_discount: float = 0.15
    learning_rate: float = 0.08

    @property
    def advanced_enabled(self) -> bool:
        return self.mode in {ADVANCED, CONTRACT, NETWORKED}

    @property
    def contract_enabled(self) -> bool:
        return self.mode == CONTRACT

    @property
    def networked_enabled(self) -> bool:
        return self.mode == NETWORKED


@dataclass(frozen=True)
class Product:
    quality: float
    production_cost: float
    price: float
    information_gap: float
    reported_quality: float

    @property
    def lie_magnitude(self) -> float:
        return max(0.0, self.reported_quality - self.quality)


@dataclass
class Contract:
    contract_id: int
    buyer_id: int
    seller_id: int
    rounds_remaining: int
    deferred_payment: bool
    subscription: bool
    seller_defected: bool = False


def make_product(action: str, rng: random.Random, config: EconomyConfig) -> Product:
    quality = rng.uniform(0.25, 0.95)
    information_gap = rng.uniform(0.10, 0.90)
    production_cost = 0.20 + quality * 0.55
    price = config.base_price + quality * 0.70

    if action == "Truth":
        reported_quality = quality
    elif action == "Partial Lie":
        reported_quality = min(1.0, quality + 0.20 + information_gap * 0.15)
    else:
        reported_quality = min(1.0, quality + 0.45 + information_gap * 0.25)

    return Product(
        quality=quality,
        production_cost=production_cost,
        price=price,
        information_gap=information_gap,
        reported_quality=reported_quality,
    )


def detection_probability(
    *,
    lie_magnitude: float,
    buyer_trust: float,
    seller_reputation: float,
    network_exposure: float,
    information_gap: float,
    sensitivity: float,
) -> float:
    # Bigger lies and denser networks expose deception; high trust, reputation,
    # and hard-to-verify products make buyers less likely to detect it.
    probability = (
        sensitivity * lie_magnitude
        + 0.25 * network_exposure
        + 0.20 * (1.0 - buyer_trust)
        - 0.20 * seller_reputation
        - 0.25 * information_gap
    )
    return min(0.95, max(0.02, probability))
