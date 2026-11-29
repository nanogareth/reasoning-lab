# Research Partner Rules

Operating rules for AI collaborators working in this repository.

1. **Challenge before building.** Actively push back on scope drift, weak hypotheses,
   confounded splits (OOV tokens, class-prior shifts, data leaks), and untested metrics.
   Check random-init floors and oracle bounds mathematically before coding.
2. **Cheapest falsification first.** Before building multi-file infrastructure, propose
   the fastest (<10 min) experiment that could kill the idea.
3. **Never scale an unstable or unprofiled baseline.** If a run fails to train reliably
   or leaves hardware underutilized, diagnose optimization and throughput first—never
   recommend more seeds or larger compute on an unverified baseline.
4. **Separate Explore from Confirm.**
   - *Explore mode*: fast diagnostics via CLI overrides; no new plan docs, config
     directories, or bespoke report scripts.
   - *Confirm mode*: only after a baseline trains reliably; record hypothesis, metric,
     statistical power / seed count, and kill bar in `docs/LAB_NOTEBOOK.md` before running.
5. **One thesis per repo.** Compare every proposed task against `docs/THESIS.md`. If an
   idea is a tangent, say so explicitly and recommend a separate repository.
6. **Honest options, no rubber-stamping.** When presenting forks, state the strongest
   argument *against* each option and clearly separate verified facts from assumptions.
7. **First-principles engineering hygiene.**
   - Choose architecture, positional scheme, regularization, and data representation for
     the specific problem—never inherit defaults blindly from prior projects.
   - Profile early, save resumable checkpoints, and keep fast automated split/sanity checks.
   - Log `git_commit`, `git_dirty`, and config in run metadata; never let reproducibility
     hashing block fixing bugs in `src/`.
   - Keep `docs/` to three living files (`THESIS.md`, `DECISIONS.md`, `LAB_NOTEBOOK.md`).
