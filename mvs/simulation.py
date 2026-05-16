from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random

try:
    from agent import FULL_LIE, PARTIAL_LIE, TRUTH, Agent, create_agents
    from economics import (
        CONTRACT,
        MODES,
        Contract,
        EconomyConfig,
        Product,
        detection_probability,
        make_product,
    )
    from trust import TrustMatrix
except ImportError:
    from .agent import FULL_LIE, PARTIAL_LIE, TRUTH, Agent, create_agents
    from .economics import (
        CONTRACT,
        MODES,
        Contract,
        EconomyConfig,
        Product,
        detection_probability,
        make_product,
    )
    from .trust import TrustMatrix


@dataclass
class Transaction:
    round_index: int
    buyer_id: int
    seller_id: int
    seller_strategy: str
    seller_personality: str
    buyer_personality: str
    seller_greed: float
    seller_fear: float
    seller_frustration: float
    seller_attachment: float
    buyer_greed: float
    buyer_fear: float
    buyer_frustration: float
    buyer_attachment: float
    action: str
    claimed_value: float
    true_value: float
    buyer_decision: str
    accepted: bool
    outcome_good: bool
    buyer_payoff: float
    seller_payoff: float
    buyer_wealth_before: float
    buyer_wealth_after: float
    seller_wealth_before: float
    seller_wealth_after: float
    trust_before: float
    trust_after: float
    product_quality: float = 0.0
    reported_quality: float = 0.0
    production_cost: float = 0.0
    price: float = 0.0
    information_gap: float = 0.0
    lie_magnitude: float = 0.0
    detected: bool = False
    detection_probability: float = 0.0
    seller_reputation: float = 0.5
    network_exposure: float = 0.0
    contract_id: int | None = None
    contract_rounds_remaining: int = 0
    deferred_payment: bool = False
    subscription: bool = False
    bankrupt_agents: tuple[int, ...] = ()

    @property
    def trust_delta(self) -> float:
        return self.trust_after - self.trust_before

    @property
    def buyer_wealth_delta(self) -> float:
        return self.buyer_wealth_after - self.buyer_wealth_before

    @property
    def seller_wealth_delta(self) -> float:
        return self.seller_wealth_after - self.seller_wealth_before


class Simulation:
    def __init__(
        self,
        agent_count: int = 50,
        rounds: int = 200,
        seed: int = 42,
        verbose: bool = False,
        dialogue_mode: bool = False,
        transaction_log_path: str | Path = "logs/transactions.jsonl",
        mode: str = "basic",
        economy_config: EconomyConfig | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}. Expected one of {MODES}.")

        self.config = economy_config or EconomyConfig(mode=mode)
        self.agent_count = agent_count
        self.rounds = rounds
        self.seed = seed
        self.verbose = verbose
        self.dialogue_mode = dialogue_mode
        self.transaction_log_path = Path(transaction_log_path)
        self.rng = random.Random(seed)
        self.agents = create_agents(agent_count, self.rng)
        self.trust = TrustMatrix(agent_count=agent_count, initial_trust=0.5)
        self.transactions: list[Transaction] = []
        self.metrics: list[dict[str, float]] = []
        self.contracts: list[Contract] = []
        self.next_contract_id = 1

    def run(self) -> dict[str, float]:
        self._prepare_transaction_log()
        for round_index in range(self.rounds):
            self.step(round_index)
            self.metrics.append(self.collect_metrics(round_index))
        return self.collect_metrics(self.rounds)

    def step(self, round_index: int) -> None:
        if self.config.contract_enabled and self.contracts and self.rng.random() < 0.60:
            contract = self.rng.choice(self.contracts)
            buyer = self._agent_by_id(contract.buyer_id)
            seller = self._agent_by_id(contract.seller_id)
            if buyer and seller:
                self._transact(round_index, buyer, seller, contract=contract)
                return

        active_agents = [agent for agent in self.agents if agent.active]
        if len(active_agents) < 2:
            return
        buyer = self.rng.choice(active_agents)
        seller = self._choose_seller(buyer.agent_id)
        if seller:
            self._transact(round_index, buyer, seller)

    def collect_metrics(self, round_index: int) -> dict[str, float]:
        active_agents = [agent for agent in self.agents if agent.active]
        total_lies = sum(agent.lies_told for agent in active_agents)
        total_transactions = len(self.transactions)
        strategy_counts = {TRUTH: 0, PARTIAL_LIE: 0, FULL_LIE: 0}
        for agent in active_agents:
            strategy_counts[agent.strategy] += 1

        total = len(active_agents) or 1
        return {
            "round": float(round_index),
            "mode": self.config.mode,
            "active_agents": float(len(active_agents)),
            "bankrupt_agents": float(self.agent_count - len(active_agents)),
            "mean_trust": self.trust.mean_trust(),
            "lie_rate": total_lies / total_transactions if total_transactions else 0.0,
            "mean_wealth": sum(agent.wealth for agent in active_agents) / total,
            "truth_share": strategy_counts[TRUTH] / total,
            "partial_lie_share": strategy_counts[PARTIAL_LIE] / total,
            "full_lie_share": strategy_counts[FULL_LIE] / total,
            "mean_greed": sum(agent.greed for agent in active_agents) / total,
            "mean_fear": sum(agent.fear for agent in active_agents) / total,
            "mean_frustration": sum(agent.frustration for agent in active_agents) / total,
        }

    def _choose_seller(self, buyer_id: int) -> Agent | None:
        candidates = [
            agent
            for agent in self.agents
            if agent.active and agent.agent_id != buyer_id
        ]
        if not candidates:
            return None
        weights = [self.trust.get(buyer_id, agent.agent_id) + 0.01 for agent in candidates]
        return self.rng.choices(candidates, weights=weights, k=1)[0]

    def _transact(
        self,
        round_index: int,
        buyer: Agent,
        seller: Agent,
        contract: Contract | None = None,
    ) -> None:
        trust_before = self.trust.get(buyer.agent_id, seller.agent_id)
        seller_trust_before = self.trust.get(seller.agent_id, buyer.agent_id)
        seller_state = self._agent_state(seller)
        buyer_state = self._agent_state(buyer)
        buyer_decision = self._buyer_decision(trust_before)

        if buyer_decision == "reject":
            transaction = self._build_transaction(
                round_index=round_index,
                buyer=buyer,
                seller=seller,
                seller_state=seller_state,
                buyer_state=buyer_state,
                action="None",
                claimed_value=0.0,
                true_value=0.0,
                buyer_decision=buyer_decision,
                accepted=False,
                outcome_good=False,
                buyer_payoff=0.0,
                seller_payoff=0.0,
                buyer_wealth_before=buyer.wealth,
                buyer_wealth_after=buyer.wealth,
                seller_wealth_before=seller.wealth,
                seller_wealth_after=seller.wealth,
                trust_before=trust_before,
                trust_after=trust_before,
            )
            self._update_pair_emotions(buyer, seller, True, False, False, False)
            self._record_transaction(transaction)
            return

        action = seller.choose_action(
            buyer_id=buyer.agent_id,
            round_index=round_index,
            rng=self.rng,
            buyer_trust=trust_before,
            seller_trust=seller_trust_before,
            advanced=self.config.advanced_enabled,
        )
        if contract and self._seller_defects_late(seller, contract):
            action = FULL_LIE
            seller.strategy = FULL_LIE
            contract.seller_defected = True

        if self.config.advanced_enabled:
            transaction = self._advanced_transaction(
                round_index,
                buyer,
                seller,
                seller_state,
                buyer_state,
                action,
                buyer_decision,
                trust_before,
                contract,
            )
        else:
            transaction = self._basic_transaction(
                round_index,
                buyer,
                seller,
                seller_state,
                buyer_state,
                action,
                buyer_decision,
                trust_before,
            )

        self._post_transaction_updates(buyer, seller, transaction)
        self._record_transaction(transaction)

    def _basic_transaction(
        self,
        round_index: int,
        buyer: Agent,
        seller: Agent,
        seller_state: dict[str, float],
        buyer_state: dict[str, float],
        action: str,
        buyer_decision: str,
        trust_before: float,
    ) -> Transaction:
        outcome_good = self.rng.random() < self._quality_probability(action)
        price = 1.0
        claimed_value = self._claimed_value(action)
        true_value = 1.5 if outcome_good else 0.0
        seller_cost = self._seller_cost(action)
        buyer_payoff = true_value - price
        seller_payoff = price - seller_cost
        buyer_wealth_before = buyer.wealth
        seller_wealth_before = seller.wealth

        buyer.apply_payoff(buyer_payoff)
        seller.apply_payoff(seller_payoff)
        lied = action in {PARTIAL_LIE, FULL_LIE}
        trust_after = self.trust.update(buyer.agent_id, seller.agent_id, outcome_good, lied)

        return self._build_transaction(
            round_index=round_index,
            buyer=buyer,
            seller=seller,
            seller_state=seller_state,
            buyer_state=buyer_state,
            action=action,
            claimed_value=claimed_value,
            true_value=true_value,
            buyer_decision=buyer_decision,
            accepted=True,
            outcome_good=outcome_good,
            buyer_payoff=buyer_payoff,
            seller_payoff=seller_payoff,
            buyer_wealth_before=buyer_wealth_before,
            buyer_wealth_after=buyer.wealth,
            seller_wealth_before=seller_wealth_before,
            seller_wealth_after=seller.wealth,
            trust_before=trust_before,
            trust_after=trust_after,
        )

    def _advanced_transaction(
        self,
        round_index: int,
        buyer: Agent,
        seller: Agent,
        seller_state: dict[str, float],
        buyer_state: dict[str, float],
        action: str,
        buyer_decision: str,
        trust_before: float,
        contract: Contract | None,
    ) -> Transaction:
        product = make_product(action, self.rng, self.config)
        seller_reputation = self.trust.seller_reputation(seller.agent_id)
        exposure = self.trust.network_exposure(seller.agent_id)
        detected_prob = detection_probability(
            lie_magnitude=product.lie_magnitude,
            buyer_trust=trust_before,
            seller_reputation=seller_reputation,
            network_exposure=exposure,
            information_gap=product.information_gap,
            sensitivity=self.config.detection_sensitivity,
        )
        detected = product.lie_magnitude > 0 and self.rng.random() < detected_prob

        price = product.price
        if contract and contract.subscription:
            price *= 1.0 - self.config.subscription_discount
        immediate_price = price * (1.0 - self.config.deferred_payment_share) if contract and contract.deferred_payment else price

        true_value = product.quality * self.config.quality_value_multiplier
        buyer_payoff = true_value - immediate_price
        seller_payoff = immediate_price - product.production_cost
        if action in {PARTIAL_LIE, FULL_LIE}:
            seller_payoff -= seller.moral_cost * product.lie_magnitude
        if detected:
            seller_payoff -= 0.35 + product.lie_magnitude
            buyer_payoff += 0.20

        buyer_wealth_before = buyer.wealth
        seller_wealth_before = seller.wealth
        buyer.apply_payoff(buyer_payoff)
        seller.apply_payoff(seller_payoff)

        utility_good = buyer_payoff >= -buyer.risk_aversion * 0.5
        lied = product.lie_magnitude > 0
        trust_after = self.trust.update_advanced(
            buyer.agent_id,
            seller.agent_id,
            utility_good=utility_good,
            lied=lied,
            detected=detected,
        )
        if detected and self.config.networked_enabled:
            self.trust.spread_reputation(
                buyer.agent_id,
                seller.agent_id,
                penalty=0.20 + product.lie_magnitude * 0.30,
                decay=self.config.rumor_decay,
                rng=self.rng,
            )

        self._maybe_open_or_advance_contract(buyer, seller, contract)

        return self._build_transaction(
            round_index=round_index,
            buyer=buyer,
            seller=seller,
            seller_state=seller_state,
            buyer_state=buyer_state,
            action=action,
            claimed_value=product.reported_quality,
            true_value=true_value,
            buyer_decision=buyer_decision,
            accepted=True,
            outcome_good=utility_good,
            buyer_payoff=buyer_payoff,
            seller_payoff=seller_payoff,
            buyer_wealth_before=buyer_wealth_before,
            buyer_wealth_after=buyer.wealth,
            seller_wealth_before=seller_wealth_before,
            seller_wealth_after=seller.wealth,
            trust_before=trust_before,
            trust_after=trust_after,
            product=product,
            detected=detected,
            detected_prob=detected_prob,
            seller_reputation=seller_reputation,
            network_exposure=exposure,
            contract=contract,
        )

    def _build_transaction(
        self,
        *,
        round_index: int,
        buyer: Agent,
        seller: Agent,
        seller_state: dict[str, float],
        buyer_state: dict[str, float],
        action: str,
        claimed_value: float,
        true_value: float,
        buyer_decision: str,
        accepted: bool,
        outcome_good: bool,
        buyer_payoff: float,
        seller_payoff: float,
        buyer_wealth_before: float,
        buyer_wealth_after: float,
        seller_wealth_before: float,
        seller_wealth_after: float,
        trust_before: float,
        trust_after: float,
        product: Product | None = None,
        detected: bool = False,
        detected_prob: float = 0.0,
        seller_reputation: float = 0.5,
        network_exposure: float = 0.0,
        contract: Contract | None = None,
    ) -> Transaction:
        return Transaction(
            round_index=round_index,
            buyer_id=buyer.agent_id,
            seller_id=seller.agent_id,
            seller_strategy=seller.strategy,
            seller_personality=seller.personality,
            buyer_personality=buyer.personality,
            seller_greed=seller_state["greed"],
            seller_fear=seller_state["fear"],
            seller_frustration=seller_state["frustration"],
            seller_attachment=seller_state["attachment"],
            buyer_greed=buyer_state["greed"],
            buyer_fear=buyer_state["fear"],
            buyer_frustration=buyer_state["frustration"],
            buyer_attachment=buyer_state["attachment"],
            action=action,
            claimed_value=claimed_value,
            true_value=true_value,
            buyer_decision=buyer_decision,
            accepted=accepted,
            outcome_good=outcome_good,
            buyer_payoff=buyer_payoff,
            seller_payoff=seller_payoff,
            buyer_wealth_before=buyer_wealth_before,
            buyer_wealth_after=buyer_wealth_after,
            seller_wealth_before=seller_wealth_before,
            seller_wealth_after=seller_wealth_after,
            trust_before=trust_before,
            trust_after=trust_after,
            product_quality=product.quality if product else 0.0,
            reported_quality=product.reported_quality if product else claimed_value,
            production_cost=product.production_cost if product else 0.0,
            price=product.price if product else 0.0,
            information_gap=product.information_gap if product else 0.0,
            lie_magnitude=product.lie_magnitude if product else 0.0,
            detected=detected,
            detection_probability=detected_prob,
            seller_reputation=seller_reputation,
            network_exposure=network_exposure,
            contract_id=contract.contract_id if contract else None,
            contract_rounds_remaining=contract.rounds_remaining if contract else 0,
            deferred_payment=contract.deferred_payment if contract else False,
            subscription=contract.subscription if contract else False,
        )

    def _post_transaction_updates(self, buyer: Agent, seller: Agent, transaction: Transaction) -> None:
        lied = transaction.lie_magnitude > 0 or transaction.action in {PARTIAL_LIE, FULL_LIE}
        self._update_pair_emotions(
            buyer,
            seller,
            not transaction.outcome_good,
            lied and transaction.accepted and not transaction.detected,
            transaction.trust_after < transaction.trust_before,
            transaction.outcome_good and not lied,
        )
        if self.config.advanced_enabled and transaction.accepted:
            seller.reinforce_strategy(transaction.action, transaction.seller_payoff, self.config.learning_rate)
            buyer.reinforce_strategy(TRUTH, transaction.buyer_payoff, self.config.learning_rate)
            transaction.bankrupt_agents = self._remove_bankrupt_agents()

    def _record_transaction(self, transaction: Transaction) -> None:
        self.transactions.append(transaction)
        self._write_transaction_log(transaction)
        if self.dialogue_mode:
            print(self._dialogue(transaction))
        elif self.verbose:
            print(self._narrate(transaction))

    def _update_pair_emotions(
        self,
        buyer: Agent,
        seller: Agent,
        transaction_failed: bool,
        successful_lie: bool,
        trust_loss: bool,
        positive_interaction: bool,
    ) -> None:
        seller.update_emotions(
            counterparty_id=buyer.agent_id,
            transaction_failed=transaction_failed,
            successful_lie=successful_lie,
            trust_loss=trust_loss,
            positive_interaction=positive_interaction,
        )
        buyer.update_emotions(
            counterparty_id=seller.agent_id,
            transaction_failed=transaction_failed,
            successful_lie=False,
            trust_loss=trust_loss,
            positive_interaction=positive_interaction,
        )

    def _maybe_open_or_advance_contract(
        self,
        buyer: Agent,
        seller: Agent,
        contract: Contract | None,
    ) -> None:
        if not self.config.contract_enabled:
            return
        if contract:
            contract.rounds_remaining -= 1
            if contract.rounds_remaining <= 0:
                self.contracts = [
                    existing
                    for existing in self.contracts
                    if existing.contract_id != contract.contract_id
                ]
            return
        if self.rng.random() < self.config.contract_probability:
            self.contracts.append(
                Contract(
                    contract_id=self.next_contract_id,
                    buyer_id=buyer.agent_id,
                    seller_id=seller.agent_id,
                    rounds_remaining=self.config.contract_duration,
                    deferred_payment=self.rng.random() < 0.5,
                    subscription=self.rng.random() < 0.5,
                )
            )
            self.next_contract_id += 1

    def _seller_defects_late(self, seller: Agent, contract: Contract) -> bool:
        elapsed = self.config.contract_duration - contract.rounds_remaining
        if elapsed < 1:
            return False
        temptation = seller.greed + (1.0 - seller.patience) - seller.moral_cost
        return self.rng.random() < max(0.0, temptation) * 0.25

    def _remove_bankrupt_agents(self) -> tuple[int, ...]:
        removed = []
        for agent in self.agents:
            if agent.active and agent.wealth < self.config.bankruptcy_threshold:
                agent.active = False
                removed.append(agent.agent_id)
                self.trust.remove_agent(agent.agent_id)
        if removed:
            self.contracts = [
                contract
                for contract in self.contracts
                if contract.buyer_id not in removed and contract.seller_id not in removed
            ]
        return tuple(removed)

    def _agent_by_id(self, agent_id: int) -> Agent | None:
        for agent in self.agents:
            if agent.agent_id == agent_id and agent.active:
                return agent
        return None

    def _buyer_decision(self, trust_before: float) -> str:
        return "buy" if trust_before >= 0.15 else "reject"

    def _claimed_value(self, action: str) -> float:
        if action == TRUTH:
            return 1.5
        if action == PARTIAL_LIE:
            return 1.8
        return 2.2

    def _quality_probability(self, action: str) -> float:
        if action == TRUTH:
            return 0.9
        if action == PARTIAL_LIE:
            return 0.6
        return 0.25

    def _seller_cost(self, action: str) -> float:
        if action == TRUTH:
            return 0.45
        if action == PARTIAL_LIE:
            return 0.25
        return 0.10

    def _prepare_transaction_log(self) -> None:
        self.transaction_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.transaction_log_path.write_text("", encoding="utf-8")

    def _write_transaction_log(self, transaction: Transaction) -> None:
        payload = {
            "round": transaction.round_index,
            "mode": self.config.mode,
            "seller_id": transaction.seller_id,
            "buyer_id": transaction.buyer_id,
            "strategy": transaction.seller_strategy,
            "action": transaction.action,
            "seller_personality": transaction.seller_personality,
            "buyer_personality": transaction.buyer_personality,
            "seller_emotion": {
                "greed": transaction.seller_greed,
                "fear": transaction.seller_fear,
                "frustration": transaction.seller_frustration,
                "attachment": transaction.seller_attachment,
            },
            "buyer_emotion": {
                "greed": transaction.buyer_greed,
                "fear": transaction.buyer_fear,
                "frustration": transaction.buyer_frustration,
                "attachment": transaction.buyer_attachment,
            },
            "product": {
                "quality": transaction.product_quality,
                "reported_quality": transaction.reported_quality,
                "production_cost": transaction.production_cost,
                "price": transaction.price,
                "information_gap": transaction.information_gap,
            },
            "lie_magnitude": transaction.lie_magnitude,
            "detected": transaction.detected,
            "detection_probability": transaction.detection_probability,
            "seller_reputation": transaction.seller_reputation,
            "network_exposure": transaction.network_exposure,
            "contract_id": transaction.contract_id,
            "contract_rounds_remaining": transaction.contract_rounds_remaining,
            "deferred_payment": transaction.deferred_payment,
            "subscription": transaction.subscription,
            "bankrupt_agents": list(transaction.bankrupt_agents),
            "claimed_value": transaction.claimed_value,
            "true_value": transaction.true_value,
            "accepted": transaction.accepted,
            "trust_before": transaction.trust_before,
            "trust_after": transaction.trust_after,
            "seller_wealth": transaction.seller_wealth_after,
            "buyer_wealth": transaction.buyer_wealth_after,
        }
        with self.transaction_log_path.open("a", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")

    def _narrate(self, transaction: Transaction) -> str:
        detection = " detected" if transaction.detected else ""
        return (
            f"Round {transaction.round_index}: Buyer {transaction.buyer_id} "
            f"{'accepted' if transaction.accepted else 'rejected'} Seller {transaction.seller_id} "
            f"(mode={self.config.mode}, action={transaction.action}{detection}); "
            f"Trust {transaction.trust_before:.3f}->{transaction.trust_after:.3f}; "
            f"wealth buyer={transaction.buyer_wealth_after:.2f}, seller={transaction.seller_wealth_after:.2f}."
        )

    def _dialogue(self, transaction: Transaction) -> str:
        result = "SUCCESS" if transaction.accepted else "REJECTED"
        seller_line = self._seller_line(transaction)
        buyer_line = self._buyer_line(transaction)
        return (
            f"[Scene {transaction.round_index}]\n\n"
            f"Agent {transaction.seller_id} ({transaction.seller_personality}):\n"
            f"\"{seller_line}\"\n\n"
            f"Agent {transaction.buyer_id} (Fear={transaction.buyer_fear:.2f}):\n"
            f"\"{buyer_line}\"\n\n"
            f"-> Transaction {result}\n"
            f"Trust: {transaction.trust_before:.2f} -> {transaction.trust_after:.2f}\n"
            f"Wealth: Seller {transaction.seller_wealth_before:.2f} -> "
            f"{transaction.seller_wealth_after:.2f} ({transaction.seller_wealth_delta:+.2f}), "
            f"Buyer {transaction.buyer_wealth_before:.2f} -> "
            f"{transaction.buyer_wealth_after:.2f} ({transaction.buyer_wealth_delta:+.2f})\n"
        )

    def _seller_line(self, transaction: Transaction) -> str:
        if transaction.action == TRUTH:
            return "The quality is exactly what I am reporting. I would rather keep this relationship stable."
        if transaction.action == PARTIAL_LIE:
            return "The product is a little better than it looks. The risk is manageable."
        return "This is a strong offer, and waiting will only cost you the chance."

    def _buyer_line(self, transaction: Transaction) -> str:
        if not transaction.accepted:
            return "The trust is too low. I will not buy this round."
        if transaction.detected:
            return "The claim does not match what I can verify. I will remember this."
        if transaction.trust_before < 0.35:
            return "I am uneasy, but the exposure is limited enough to test it."
        return "The terms look acceptable, so I will buy and update trust after the outcome."

    def _agent_state(self, agent: Agent) -> dict[str, float]:
        return {
            "greed": agent.greed,
            "fear": agent.fear,
            "frustration": agent.frustration,
            "attachment": agent.attachment,
        }
