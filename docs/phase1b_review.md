# Phase 1B Review: Diagnosis, Missing Analysis, and Path Forward

## 1. Assessment of the capacity fragmentation diagnosis

The report's core diagnosis — that d_slot=32 creates a representational bottleneck — is well-supported by three converging lines of evidence.

**The DiffTransformer control is the strongest piece.** It uses custom attention (differential subtraction) on the full d=128 space and achieves 100%. This isolates the variable cleanly: novel attention mechanisms work fine at this scale; slot partitioning is what breaks things. If the SMRS failure were caused by the tanh gates, the adapter parameterisation, or the training dynamics of a non-standard architecture, you'd expect DiffTransformer to succeed for a different reason. Instead, the comparison separates "novel attention" from "partitioned representation" with minimal confounds.

**The mode collapse pattern is consistent.** The model learns the correct output category (entity tokens should follow SEP) but defaults to a single entity regardless of the query. This is exactly what you'd predict from a capacity bottleneck: the model has enough capacity to learn the output *type* but can't route binding-specific information through 32-dimensional channels. It collapses to the maximum-likelihood entity because the routing signal is lost.

**The diagonal variant result confirms the direction.** Moving from k²=16 slot pairs to k=4 (diagonal only) improved accuracy from 33% to 39% with fewer parameters. The report correctly interprets this: reducing adapter overhead freed capacity for representation. The slot-pair machinery is eating parameters without contributing to the task.

### Where the diagnosis could be sharper

The report says "the slot partitioning is what makes SMRS fail." This is true as far as it goes, but it conflates two distinct mechanisms that Option A imposes simultaneously:

1. **Representational partitioning** — each slot can only use d_slot dimensions to encode its content
2. **Computational partitioning** — attention operates within d_slot-dimensional subspaces, with cross-slot interaction mediated by adapters and gates

These could fail independently. The representation could be partitioned while attention operates on the full space (compute over d_total, then project into slots for the gated update). Or attention could be partitioned while the representation mixes freely between layers. The Phase 1B results can't distinguish which partitioning is the problem because Option A imposes both simultaneously.

This distinction matters for the path forward — it's the difference between "slots are too small" (fixable by scaling) and "partitioned attention is too constrained" (requires architectural revision regardless of scale).

## 2. What the report gets right

**The bug documentation is exemplary.** The next-token shift bug, the concrete example showing the difference, the commit reference, and the generalised lesson are all exactly what you'd want for a cross-session record. The fact that fixing the bug brought DiffTransformer from 0% to 100% while SMRS went from 0% to 33% is itself informative — it confirms the bug was real and its fix was necessary, while also showing the underlying architectural issue was always present.

**The parameter accounting table is the right analysis.** Seeing that SMRS spends significant capacity on adapter matrices and gate projections that don't contribute to representational depth — while GPT-2 puts everything into attention and FFN — makes the problem concrete. At 1M parameters, every parameter counts, and the SMRS architecture spends its budget on routing infrastructure rather than representational capacity.

**The weight-tying result deserves more attention than the report gives it.** The drop from 39% to 17% when tying weights is a red flag beyond the "incompatible basis" explanation. In a well-functioning slotted architecture, slot processing should *structure* the representation without destroying its relationship to the embedding space. The fact that tying is actively harmful suggests the slot machinery is distorting the representation in ways that go beyond useful structuring. At larger scales, this might manifest as training instability or difficulty integrating with standard components (embeddings, output heads, pre-trained modules).

## 3. What the report is missing

### 3a. Gate analysis is absent

The report doesn't examine what the tanh gates actually learned. This is a critical omission. The implementation plan specifically calls out gate analysis as a key diagnostic:

> Do the tanh gates converge to values near {-1, 0, +1}? This would indicate the network is using the full repertoire of operations.

If the gates collapsed to near-zero (protection mode), the slot-aware attention is effectively disabled — the model learned to bypass its own novel mechanism. If they collapsed to near +1, the model is using slots as standard additive channels without exploiting negation or protection. If they're uniformly distributed in (-1, 1), the model hasn't found the discrete operational modes the architecture was designed to support.

The geometric research findings are specific here: biological circuits show a 4:1 excitatory-to-inhibitory ratio, predicting that trained gates should converge to roughly 30-50% at +1, 10-20% at -1, and 30-60% at 0. If the Phase 1B gates show a completely different distribution, it means either the architecture can't find these modes at this scale or the training signal isn't driving toward them.

**Action:** Before deciding on the path forward, extract and histogram the gate values from the trained SMRS models. This costs nothing and is highly informative.

### 3b. No slot utilisation analysis

The report identifies mode collapse on entities but doesn't examine *what each slot is doing*. Are all 4 slots encoding the same information (redundancy)? Are some slots dead (zero activation)? Do different slots activate for different parts of the input?

At d_slot=32, you might find that only 1-2 slots are actually used, with the others effectively zeroed out by the gates. This would confirm the capacity diagnosis (the model can't afford to use all slots) and suggest that fewer, larger slots might be a better starting configuration.

### 3c. No comparison of training dynamics

The report gives final metrics but not the training trajectories. The loss curves for SMRS vs baselines could reveal whether SMRS is:

- **Stuck from the start** (never finds a useful gradient direction — suggests the architecture is too constrained for the optimiser to navigate)
- **Learning then plateauing** (found some structure but hit a ceiling — suggests capacity is the bottleneck, supporting the scale-up path)
- **Oscillating** (gradient instability from the slot/gate interaction — suggests the architecture needs damping or warmup modifications)

Each of these implies a different intervention.

### 3d. The Tier 1 task difficulty question

Both baselines hit 100% with near-zero loss after 5000 steps. The report correctly notes this means Tier 1 is "easily learnable" at this scale, but doesn't address an implication: Tier 1 may be too easy to discriminate between architectures even if you fix SMRS. If a standard transformer can perfectly solve binding/interference/composition at 813K parameters, then PRISM's advantage — native slot structure for binding — has no room to manifest. The task isn't hard enough to require the architectural innovation.

This doesn't explain why SMRS *fails* (that's the capacity issue), but it means that even if you fix the capacity problem, SMRS matching baselines on Tier 1 wouldn't validate the thesis. You need Tier 2-3 tasks, or Tier 1 at larger domain sizes where baselines start to struggle.

### 3e. No MDL vs cross-entropy comparison

The implementation plan emphasises MDL as the primary training objective for Tiers 1-4, citing the Lan et al. results. The Phase 1B experiments all appear to use cross-entropy. This is fine for a first pass, but it means the results don't test one of the plan's key hypotheses: that MDL is necessary for the model to find the correct structural solution rather than a statistical shortcut.

## 4. Evaluating the six proposed directions

### Direction 1: Scale to 5M (d_slot=64)

The right first experiment, but not sufficient alone. It directly tests whether the bottleneck is slot dimension. At d_slot=64, each slot has 4× the capacity. If SMRS achieves 100% on Tier 1 at 5M, the architecture isn't fundamentally broken — it's undersized. If it still fails, the problem is deeper.

The catch: the whole thesis is that PRISM should be *more* parameter-efficient than standard transformers. If SMRS needs 5M parameters to solve tasks that GPT-2 solves at 813K, the efficiency argument is inverted. You'd need to show that SMRS catches up and overtakes on harder tasks (Tier 2+) to salvage the thesis.

### Direction 2: Reduce to 2 slots (d_slot=64 at d_total=128)

Tests the wrong thing. Two slots can't exercise the three primitives (binding, negation, forking) that motivate the architecture. You'd be testing whether a standard transformer with lightweight gating can solve Tier 1 — a less interesting question. The architecture's value proposition requires enough slots to demonstrate structured multi-slot operations.

The one thing this *would* establish: if k=2 at d_slot=64 achieves 100%, it confirms d_slot≥64 is sufficient, isolating the bottleneck to slot dimension.

### Direction 3: Remove adapters, simplify attention

Worth combining with Direction 1. Stripping per-pair adapters and using shared Q/K/V across all slot pairs would convert the architecture into "standard attention with a slot-structured residual stream and gating." At 1M parameters, the overhead savings would be significant, and it cleanly tests whether the slot structure itself adds value without the routing machinery.

### Direction 4: Hybrid (standard attention within slots + cross-slot gating)

Doesn't solve the core problem. Standard attention *within each slot* still operates on d_slot=32 dimensions. The cross-slot gating adds lightweight mixing, but the fundamental representational bottleneck remains.

### Direction 5: Jump to Option C (full matrix stream)

Premature. Option C redesigns every transformer component. Before investing that effort, you should understand whether the slot concept adds value at all. The implementation plan's original sequencing was correct: Option A first to validate, Option C only if A shows benefits. Phase 1B is at the "diagnose" branch, not the "proceed to C" branch.

### Direction 6: Pre-training on simpler sub-tasks

Won't address the architectural bottleneck. If d_slot=32 can't represent entity-role bindings, simpler pre-training won't change that. The mode collapse pattern suggests the model *finds* the right region (entity tokens after SEP) and can't navigate the routing problem within it.

## 5. Recommended path

The six directions aren't mutually exclusive. Here's the sequence I'd propose, ordered by information value per compute cost:

### Step 1: Diagnostic extraction (hours, no new training)

Before any new experiments, extract from the existing trained models:

- Gate value histograms across all layers and slot pairs
- Per-slot activation norms (are any slots dead?)
- Per-slot cosine similarity across examples (are slots encoding the same thing?)
- Training loss curves (not just final values) for all models

This is free in compute terms and directly addresses every gap identified in §3a-c.

### Step 2: Minimal viable slot test (days)

Run a single experiment that isolates the two partitioning mechanisms identified in §1:

**Architecture variant: "Soft slots."** Attention operates on the full d_total=128 space (standard multi-head attention with standard Q/K/V projections over all 128 dimensions). After attention computes the update, *then* reshape into k slots and apply the tanh gates before adding to the residual stream.

```python
# Standard attention (full d_total)
attn_output = standard_multihead_attention(H_flat)  # H_flat in R^d_total

# Slot-structured gating (applied to the update, not the attention)
attn_output_slotted = reshape(attn_output, [k, d_s])
for i in range(k):
    g_i = tanh(gate_projection_i(H_slotted[i]))
    H_slotted[i] += g_i * attn_output_slotted[i]
```

This keeps the slot structure for updates (testing whether signed gating is useful) while removing the attention bottleneck (d_slot to d_total). The parameter count should be comparable to GPT-2 because you've replaced the adapter machinery with simple gate projections.

**If soft slots achieve 100% on Tier 1:** the gating mechanism works; the problem was partitioned attention. Proceed with soft slots to Tier 2-3.

**If soft slots still fail:** the slot partitioning itself (even just for updates) is the problem at this scale. Scale up.

### Step 3: Scale test (days)

Regardless of Step 2's outcome, run SMRS (original Option A) at 5M scale (d_slot=64). This gives a 2×2 matrix:

|  | Soft slots work at 1M | Soft slots fail at 1M |
|--|--|--|
| **Option A works at 5M** | Attention partitioning is unnecessary; gate-only structure suffices. Use soft slots. | Both approaches need scale; Option A is viable, just undersized. Continue with Option A at larger scales. |
| **Option A fails at 5M** | Hard partitioning is fundamentally limited; soft slots are the way forward. | Deeper architectural problem. Revisit thesis. |

### Step 4: Move to Tier 2 (the real test)

Whichever architecture survives Steps 2-3, the critical validation is Tier 2 — specifically invalid inference detection. Tier 1 is too easy for standard transformers to provide discriminative signal. The PRISM thesis predicts advantages on tasks requiring negation and structured comparison, where valid and invalid inferences have near-identical surface form.

If PRISM (in whatever variant) outperforms baselines on invalid inference detection at matched parameter counts, the thesis is alive. If it matches or underperforms, the architectural innovation isn't providing the predicted benefit.

### Step 5: Gate dynamics inform further architecture decisions

By this point you'll have gate statistics from multiple architectures and scales. The geometric research predicts specific patterns (4:1 E/I ratio, attractor-like convergence to discrete modes). If the gates show these patterns, the architecture is learning the predicted operations. If they show uniform distributions or collapse to a single mode, the gate parameterisation needs revision — hard tanh, temperature annealing, or the "structured prediction error" approach from the neuroscience findings (gates that subtract in specific subspace directions rather than blanket sign-flipping).

## 6. What this means for the implementation plan

The Phase 1B results hit the "diagnose" branch of the Phase 1 decision gate. The plan anticipated this and listed three outcomes: (a) Option A too rigid → Option C, (b) curriculum needs revision, (c) hypothesis wrong.

The findings point to a fourth outcome the plan didn't list: **Option A's implementation imposes unnecessary constraints that can be relaxed without abandoning the slot concept.** The "soft slots" variant sits between Option A (rigid partitioning) and the standard transformer (no slots). It preserves the thesis — structured, signed gating of the residual stream — while removing the constraint that caused the failure.

The plan should be updated to:

1. Insert a "Phase 1B-bis" between the current 1B and 1C, running the diagnostic extraction and soft-slot experiment
2. Add the soft-slot variant as a model type in ModelFactory
3. Add gate analysis scripts to the review gates (planned but apparently never implemented)
4. Keep the ≥20% advantage target on Tier 2-3, but evaluate it for whichever variant survives 1B-bis

The curriculum design (MDL, step-by-step, tiered data) hasn't been tested yet and remains plausible. Don't change it based on Phase 1B — the architectural bottleneck made it impossible to evaluate whether the training design is working.

## 7. Summary

The Phase 1B results are a clear negative on Option A at 1M scale, but they don't invalidate the PRISM thesis. The capacity fragmentation diagnosis is sound. The key missing piece is distinguishing whether the failure comes from partitioned attention (fixable by soft slots) or from insufficient slot dimension (fixable by scaling). Two cheap experiments — soft slots at 1M and Option A at 5M — resolve this ambiguity.

The most important near-term action is the cheapest: extract gate and slot diagnostics from the existing trained models before running anything new.
