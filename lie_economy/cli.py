from __future__ import annotations

import argparse

from lie_economy.config import ExperimentConfig
from lie_economy.simulation import Simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Lie Economy simulation runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run an experiment config")
    run_parser.add_argument("--config", required=True, help="Path to an experiment JSON file")

    args = parser.parse_args()
    if args.command == "run":
        config = ExperimentConfig.load(args.config)
        result = Simulation(config).run()
        print(f"Run directory: {result.run_dir}")
        print(f"Final lie rate: {result.summary['final_lie_rate']:.4f}")
        print(f"Final mean trust: {result.summary['final_mean_trust']:.4f}")
        print(f"Final collapse index: {result.summary['final_collapse_index']:.4f}")


if __name__ == "__main__":
    main()
