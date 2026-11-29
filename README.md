# reasoning-lab

Clean-slate small-model research lab. One thesis, fast iteration, GPU-first engineering.

## Setup

```powershell
py -3.13 scripts/setup_venv.py   # creates .venv with CUDA PyTorch, editable install, runs pytest
.venv\Scripts\python -m pytest
```

## Docs

- `AGENTS.md` — research-partner operating rules
- `docs/THESIS.md` — core hypothesis, falsification bar, and non-goals
- `docs/DECISIONS.md` — concise decision log (ADRs)
- `docs/LAB_NOTEBOOK.md` — append-only experiment log (Explore vs. Confirm)
