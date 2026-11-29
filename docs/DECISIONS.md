# Decision Log

Concise Architecture & Research Decision Records (ADRs).

| ID | Date | Decision | Rationale | What Would Reverse It |
| --- | --- | --- | --- | --- |
| D1 | 2026-11-29 | One thesis per repo; three living docs (`THESIS`, `DECISIONS`, `LAB_NOTEBOOK`) | Prevent context leakage, config/script sprawl, and documentation bloat | Never |
| D2 | 2026-11-29 | GPU-first small-model defaults (RoPE, untied readout, zero WD on embeddings/norms, resumable checkpoints, commit-based metadata) | Avoid absolute-position shortcuts, tied-readout plateau collapse, and launch-bound training | Task explicitly requiring absolute slots or tied LM head |
