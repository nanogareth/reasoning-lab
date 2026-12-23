# Thesis

*Status: Active — drafted in Session 1 (2026-12-23).*

## 1. End Goal
Determine empirically whether a small recurrent/looped-depth latent-space transformer reaches a fixed multi-hop deduction accuracy bar with fewer training examples and lower compute (FLOPs, verified alongside wall-clock time on the same GPU) than a parameter-matched explicit chain-of-thought (CoT) autoregressive transformer trained from scratch on the same assertions.

## 2. Core Bet
On structured multi-hop deduction from assertions, a parameter-matched looped-depth latent transformer requires fewer training examples and fewer training FLOPs than an explicit-CoT autoregressive transformer to hit the same accuracy on held-out multi-hop inferences. If the advantage only appears on shallow (1-hop) queries or relies on mismatched supervision, the bet does not hold.

## 3. Sharpest Falsification Test (Week 1)
Cheapest (<10 min local GPU) experiment that can kill or validate the core bet:
- **Models (matched parameter count `X`):**
  1. Looped-depth latent transformer (recurrent continuous reasoning steps in latent space).
  2. Explicit-CoT autoregressive transformer generating intermediate assertion tokens before the final answer.
  3. Direct-answer (no-reasoning) transformer baseline to catch shortcut memorization.
- **Supervision control:** Compare both models under matched final-answer supervision first; if intermediate proof-step supervision is given to CoT, report it explicitly as a separate condition rather than mixing it into the efficiency comparison.
- **Benchmark:** Synthetic Horn-clause / directed-graph deduction (`assertions -> Z multi-hop inferences`).
- **Metric & floors:** Primary metrics are examples-to-threshold and total training FLOPs to reach target accuracy, logged alongside wall-clock time on the same local GPU. Record the random-init floor (uniform/chance over answer space) and the direct-answer baseline before comparing latent vs. CoT.
- **Pass bar:** Across multiple seeds, the looped-depth latent transformer beats both the direct-answer baseline and the random-init floor, reaches ≥ 90% accuracy on held-out multi-hop inferences (including held-out depth), and does so using fewer examples and FLOPs (tentatively ≤ 0.7×; refine once baseline curves are measured) than the parameter-matched CoT baseline.
- **Kill bar:** On held-out multi-hop depth, the latent model fails to beat the direct-answer baseline, fails to reach 90% accuracy within the budget where CoT succeeds, or requires ≥ 1.0× the examples and FLOPs of CoT across seeds.

## 4. Minimal Toy Benchmark
- **Task:** Synthetic Horn-clause / directed-graph deduction over a fixed entity and relation vocabulary. Given a set of assertions, predict `Z` target inferences (boolean or entity/relation answers).
- **Target training time on local GPU:** < 60 seconds per run (or multi-seed batch) for initial Explore runs.
- **Ground-truth labels / split invariants:**
  - Zero out-of-vocabulary (OOV) tokens across train, validation, and test splits.
  - Verified hop-depth coverage (train on shallower depths, hold out deeper hops and unseen assertion graphs).
  - Balanced class priors or explicit majority-class baseline check.
  - Counterfactual check: flipping or deleting a supporting assertion must flip the ground-truth inference.

## 5. Explicit Non-Goals (Out of Scope for This Repo)
- **Interrogability and explainability claims/metrics:** Excluded from this repo's thesis; if pursued later, create a separate repo.
- **Fine-tuning or weight-tuning sweeps over pretrained LLMs:** Models in this repo are trained from scratch at small scale.
- **Unrelated research tracks:** Ethics/alignment, unrelated LLM probes, and broad literature deep dives belong in separate repos.
- **Premature HPC scaling:** No Trinity College Dublin (TCD) supercomputer runs until a small-scale recipe trains reliably (>90% opening rate on local runs) and saturates the local GPU.
