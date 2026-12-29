# reasoning-lab

`reasoning-lab` tests whether a small looped-depth latent-space transformer learns multi-hop deduction with fewer training examples and fewer FLOPs than a parameter-matched explicit chain-of-thought (CoT) autoregressive transformer trained from scratch.

## Motivation

Standard autoregressive transformers spend sequence tokens on intermediate reasoning steps, which increases training and inference compute as proof depth grows. Weight-tied looped-depth transformers trade explicit reasoning tokens for recurrent latent iterations inside a fixed parameter budget. Most comparisons either mix pretrained checkpoints with different training budgets or evaluate on synthetic datasets where length, degree, or out-of-vocabulary leaks allow shallow shortcuts.

This repository isolates the comparison on a controlled synthetic benchmark with matched parameter counts, matched final-answer supervision first, explicit shortcut controls, and reproducible GPU timing.

## Current Status

The repository is in its initial benchmark and scaffolding phase. No models have been trained yet, and no empirical advantage is claimed.

Completed components:

- Active thesis, pass/kill bars, and scope exclusions in [docs/THESIS.md](docs/THESIS.md) and [docs/DECISIONS.md](docs/DECISIONS.md).
- Foundation utilities for zero-parameter rotary position embeddings (`src/reasoning_lab/models/rope.py`), AdamW decay exclusions (`src/reasoning_lab/train/optim.py`), atomic checkpointing and git/hardware metadata (`src/reasoning_lab/utils/repro.py`), and fast split sanity checks (`src/reasoning_lab/utils/sanity.py`).
- Deterministic propositional Horn-clause / directed-graph reachability generator (`src/reasoning_lab/data/horn_graph.py`) with fixed entity vocabulary, fixed edge count across depths and classes, shuffled edge order, exact 50/50 class balance per depth, degree-preserving broken-chain hard negatives, and verified single-edge-deletion counterfactual pairs.
- Unit and split-invariant test suites (`tests/test_foundation.py`, `tests/test_horn_graph.py`).

## Research Question and Scope

The Week 1 falsification experiment compares three from-scratch transformers at matched parameter count:

1. A looped-depth latent transformer performing recurrent continuous steps.
2. An explicit-CoT autoregressive transformer generating intermediate assertion tokens before the final answer.
3. A direct-answer baseline without intermediate reasoning to catch shortcut memorization.

Primary metrics are examples-to-threshold and total training FLOPs to reach target accuracy on held-out multi-hop depths, logged alongside wall-clock time on the same GPU. Pretrained LLM fine-tuning, explainability claims, and cluster-scale runs are explicitly out of scope until a small-scale local baseline trains reliably. See [docs/THESIS.md](docs/THESIS.md) for the full pass and kill bars.

## Quick Start

Requires Python 3.10+ (tested on Python 3.13 on Windows with an NVIDIA GPU). On Windows PowerShell:

```powershell
py -3.13 scripts/setup_venv.py        # creates .venv with CUDA PyTorch, editable install, runs pytest
py -3.13 scripts/setup_venv.py --cpu  # CPU-only alternative
.venv\Scripts\python -m pytest
```

If Windows blocks temp-directory symlink cleanup at pytest teardown, pass `--basetemp=.pytest_tmp` and remove `.pytest_tmp` afterwards.

Generate and inspect the default synthetic dataset (2,000 train, 400 in-distribution validation, 400 held-out depth test, and 400 counterfactual pairs):

```powershell
.venv\Scripts\python -c "from reasoning_lab.data import generate_dataset, degree_summary; ds = generate_dataset(); print(len(ds.train), len(ds.val_id), len(ds.test_ood_depth), len(ds.counterfactual), degree_summary(ds.test_ood_depth))"
```

Everything required to reproduce the benchmark and tests is included in this repository; no external datasets, API keys, or local-only files are needed.

## Repository Layout

- `src/reasoning_lab/data/`: Horn-graph benchmark generator and proof/counterfactual verifiers.
- `src/reasoning_lab/models/`: Shared model primitives (currently RoPE).
- `src/reasoning_lab/train/`: Optimizer setup helpers.
- `src/reasoning_lab/utils/`: Reproducibility metadata, atomic checkpoints, and split sanity checks.
- `src/reasoning_lab/eval/`: Placeholder for model evaluation metrics.
- `experiments/run.py`: Unified CLI entrypoint stub for Explore and Confirm runs.
- `scripts/`: Environment setup (`setup_venv.py`) and exploratory simulation scripts.
- `tests/`: Unit and split-invariant tests.
- `docs/THESIS.md`: Core hypothesis, pass/kill bars, and non-goals.
- `docs/DECISIONS.md`: Short architecture and research decision records.
- `docs/LAB_NOTEBOOK.md`: Append-only experimental log.
- `AGENTS.md`: Operating rules for research collaborators and automated assistants.

## Contributing

Issues and pull requests that tighten benchmark controls, fix bugs, or add reproducible baseline tests are welcome. Keep changes scoped to the active thesis in [docs/THESIS.md](docs/THESIS.md).

## License

Code and documentation in this repository are released under the [MIT License](LICENSE).
