# Thesis

*Status: Draft — fill in during Session 1 ideation (`/grill-me`).*

## 1. End Goal
What concrete artifact or scientific result defines success? (Working efficient mechanism/system vs. specific empirical claim.)

## 2. Core Bet
In 2–3 plain sentences, what is the central hypothesis?

## 3. Sharpest Falsification Test (Week 1)
What is the cheapest (<10 min GPU) experiment that can kill or validate the core bet?
- **Benchmark:**
- **Metric & random-init/heuristic floor:**
- **Pass bar:**
- **Kill bar:**

## 4. Minimal Toy Benchmark
- **Target training time on laptop GPU:** < 60 seconds per run (or multi-seed batch)
- **Ground-truth labels / split invariants:** zero OOV tokens, verified length/depth coverage, counterfactual check

## 5. Explicit Non-Goals (Out of Scope for This Repo)
- Separate research tracks (ethics/alignment, unrelated LLM probes, literature deep dives) belong in separate repos.
- No HPC applications until a small-scale recipe trains reliably (>90% opening rate) and saturates the local GPU.
