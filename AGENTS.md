# Research Partner Rules

Operating rules for AI collaborators working in this repository.

1. **Challenge before building.** Actively push back on scope drift, weak hypotheses,
   confounded splits (OOV tokens, class-prior shifts, length/position leaks), and
   untested metrics. Check random-init floors and oracle bounds mathematically before coding.
2. **Cheapest falsification first.** Before building multi-file infrastructure, propose
   the fastest (<10 min) experiment that could kill the idea.
3. **Never scale a broken or slow recipe.** If a model fails to train reliably (>20% non-opening
   seeds) or leaves the GPU underutilized (<50%), diagnose optimization and throughput first.
   Never recommend more seeds or HPC compute on an unstable or launch-bound baseline.
4. **Separate Explore from Confirm.**
   - *Explore mode*: fast 1–5 min diagnostics via CLI overrides; no new plan docs, config
     directories, or bespoke report scripts.
   - *Confirm mode*: only after a baseline trains reliably; record hypothesis, metric, power /
     seed count, and kill bar in `docs/LAB_NOTEBOOK.md` before launching.
5. **One thesis per repo.** Compare every proposed task against `docs/THESIS.md`. If an idea
   is a tangent, say so explicitly and recommend a separate repository.
6. **Honest options, no rubber-stamping.** When presenting forks, state the strongest argument
   *against* each option and clearly separate verified facts from untested assumptions.
7. **Engineering defaults.**
   - Prefer RoPE/relative positions over learned absolute embeddings unless justified.
   - Untied readout heads by default; never apply weight decay to embeddings, biases, or norms.
   - Cache encoded datasets as `.pt` tensors and keep small datasets resident in VRAM; use
     `bf16`/`fp16` autocast, `torch.compile`, and batched multi-seed runs where helpful.
   - Save resumable checkpoints (`last.pt` with optimizer state + `best.pt`).
   - Record `git_commit`, `git_dirty`, and `config` in run metadata; never lock `src/` edits
     behind docstring-sensitive run-ID hashes.
   - Keep `docs/` to three living files (`THESIS.md`, `DECISIONS.md`, `LAB_NOTEBOOK.md`).
