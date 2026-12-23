# Decision Log

Concise Architecture & Research Decision Records (ADRs).

| ID | Date | Decision | Rationale | What Would Reverse It |
| --- | --- | --- | --- | --- |
| D1 | 2026-11-29 | One thesis per repo; three living docs (`THESIS`, `DECISIONS`, `LAB_NOTEBOOK`) | Prevent context leakage, config/script sprawl, and documentation bloat | Never |
| D2 | 2026-12-23 | Week 1 thesis tests looped-depth latent transformer vs. parameter-matched explicit-CoT autoregressive transformer (plus direct-answer baseline) on synthetic Horn-clause / directed-graph deduction; exclude explainability metrics, pretrained LLM fine-tuning, and premature HPC runs | Keeps one falsifiable efficiency claim per repo, removes wall-clock/OOV/supervision confounds, and honours the local-first rule before TCD HPC | A completed local baseline saturating the GPU (for HPC) or a separate repo decision (for explainability) |
