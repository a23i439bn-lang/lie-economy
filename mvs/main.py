from __future__ import annotations

import argparse

try:
    from economics import MODES, EconomyConfig
    from simulation import Simulation
except ImportError:
    from .economics import MODES, EconomyConfig
    from .simulation import Simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Lie Economy MVS.")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agents", type=int, default=50)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dialogue-mode", action="store_true")
    parser.add_argument("--live-mode", action="store_true")
    parser.add_argument("--mode", choices=MODES, default="basic")
    parser.add_argument("--rumor-decay", type=float, default=0.55)
    parser.add_argument("--detection-sensitivity", type=float, default=0.70)
    parser.add_argument("--contract-probability", type=float, default=0.25)
    parser.add_argument("--contract-duration", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--transaction-log", default="logs/transactions.jsonl")
    args = parser.parse_args()

    economy_config = EconomyConfig(
        mode=args.mode,
        rumor_decay=args.rumor_decay,
        detection_sensitivity=args.detection_sensitivity,
        contract_probability=args.contract_probability,
        contract_duration=args.contract_duration,
        learning_rate=args.learning_rate,
    )
    simulation = Simulation(
        agent_count=args.agents,
        rounds=args.rounds,
        seed=args.seed,
        verbose=args.verbose,
        dialogue_mode=args.dialogue_mode or args.live_mode,
        transaction_log_path=args.transaction_log,
        mode=args.mode,
        economy_config=economy_config,
    )
    summary = simulation.run()
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
