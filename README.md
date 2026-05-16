# Lie Economy

Research-grade simulation framework for decentralized markets where agents can lie without legal punishment, while trust scores evolve endogenously.

This repository is intentionally small and transparent. The model favors clarity, deterministic experiments, and auditable metrics over premature performance work.

## Quick Start

Run the baseline experiment:

```powershell
python -m lie_economy.cli run --config experiments/baseline.json
```

Run tests:

```powershell
python -m unittest discover -s tests
```

Each experiment creates a timestamped directory under `runs/` containing:

- `config.json`: the exact experiment configuration used
- `events.jsonl`: sampled transaction events
- `metrics.csv`: time-series metrics for emergent dynamics
- `summary.json`: final aggregate state
- `run.log`: reproducibility and progress log

## Research Focus

The framework is designed to inspect:

- emergence of lying and honest subcultures
- strategy evolution under trust-mediated incentives
- network effects from repeated partner choice
- stability, fragmentation, and collapse regimes

## Core Concepts

- Agents hold trust scores for every other agent.
- Agents choose partners through a network-weighted trust process.
- Sellers may lie about quality depending on strategy and incentives.
- Buyers update trust after observing outcomes.
- Strategies evolve by imitating higher-performing neighbors.

## Configuration

Experiments are plain JSON files. Important sections:

- `seed`: deterministic random seed for the whole run
- `population`: number of agents and initial strategy mix
- `network`: topology and partner sampling bias
- `market`: payoffs, costs, and trust update rules
- `evolution`: mutation/imitation cadence
- `logging`: event sampling and output settings

See `experiments/baseline.json` for a complete example.

## Design Principles

- Modular architecture
- Clear experiment configuration
- Deterministic random seed support
- Logging for reproducibility
- Metrics tracking for emergent dynamics
- Research transparency over elegance
