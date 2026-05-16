from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lie_economy.config import ExperimentConfig, LoggingConfig, MarketConfig, PopulationConfig
from lie_economy.simulation import Simulation


class SimulationTests(unittest.TestCase):
    def test_runs_are_deterministic_for_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = _small_config(temp_dir)
            first = Simulation(config, run_dir=Path(temp_dir) / "first").run()
            second = Simulation(config, run_dir=Path(temp_dir) / "second").run()

        self.assertEqual(first.summary, second.summary)
        self.assertEqual(first.metrics, second.metrics)

    def test_metrics_include_emergent_dynamics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = Simulation(_small_config(temp_dir), run_dir=Path(temp_dir) / "run").run()

        final = result.metrics[-1]
        for key in [
            "lie_rate",
            "mean_trust",
            "trust_inequality",
            "wealth_inequality",
            "network_fragmentation",
            "collapse_index",
            "strategy_honest",
            "strategy_opportunist",
            "strategy_liar",
        ]:
            self.assertIn(key, final)

    def test_run_outputs_reproducibility_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "artifacts"
            Simulation(_small_config(temp_dir), run_dir=run_dir).run()

            self.assertTrue((run_dir / "config.json").exists())
            self.assertTrue((run_dir / "metrics.csv").exists())
            self.assertTrue((run_dir / "summary.json").exists())
            self.assertTrue((run_dir / "run.log").exists())


def _small_config(run_dir: str) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        seed=123,
        population=PopulationConfig(size=16),
        market=MarketConfig(rounds=25, transactions_per_round=12),
        logging=LoggingConfig(run_dir=run_dir, event_sample_rate=0.2, metrics_interval_rounds=1),
    )


if __name__ == "__main__":
    unittest.main()
