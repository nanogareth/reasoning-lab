# Geometric foundations for PRISM: representation structure across artificial and biological neural networks

**The geometry of neural representations reveals specific, actionable constraints for slotted transformer design.** Across both artificial and biological neural networks, representations converge on low-dimensional manifolds whose topology matches encoded variables, items are separated via quasi-orthogonal subspaces, and negation operates as structured suppression rather than blanket inversion. These findings map directly onto PRISM's signed-gate architecture: the **+1/−1/0 gating scheme mirrors biological excitation/inhibition/silence** in both its expected statistics (~4:1 excitatory-to-inhibitory ratio with substantial sparsity) and its computational role. This report synthesizes evidence from superposition theory, topological data analysis, neuroscience population geometry, predictive coding, and compositional reasoning research to provide experimentally actionable design guidance for PRISM.

---

## Domain 1: Representation geometry in neural networks

### 1.1 Superposition creates polytope geometry with block-diagonal interference

Anthropic's foundational work on superposition (Elhage et al., 2022) established that neural networks represent more features than they have dimensions by encoding features as nearly-orthogonal directions in activation space.\[1\]\[2\] In toy models, superposition organizes features into **uniform polytope structures** — digons, triangles, pentagons, tetrahedrons — arising from repulsive forces between feature directions that minimize interference.\[3\] The interference cost scales with co-activation probability: sparser features tolerate more interference because they rarely co-occur.\[4\]

Scherlis et al. (2022) formalized efficient embedding matrices as having **block-semi-orthogonal structure** — features partition into blocks orthogonal across blocks but interfering within blocks.\[5\]\[6\] This directly characterizes the off-diagonal structure of feature correlation matrices under superposition: the Gram matrix W^TW decomposes into blocks, with interference confined within blocks. Capacity per feature ranges from 0 to 1, with total capacity equaling available dimensions.\[5\]

At production scale, Templeton et al. (2024) extracted monosemantic features from Claude 3 Sonnet via sparse autoencoders, finding features that are multilingual, multimodal, and abstract.\[7\] Bricken et al. (2023) estimated that a 512-dimensional MLP layer may encode **over 100,000 features in superposition** — a ratio exceeding 400 features per dimension.\[8\] Loss follows power laws with respect to dictionary size and training compute, and rarer concepts require larger dictionaries to resolve.

**Implications for PRISM.** Slot-based architectures architecturally prevent cross-slot superposition by design, as each slot exclusively represents one entity with minimal bleeding\[9\] (Locatello et al., 2020).\[10\] Within each slot, local superposition remains possible but the global superposition catastrophe is prevented. However, no published study has directly measured superposition levels in slot-based versus monolithic architectures using the same quantitative metrics. Anthropic's January 2024 work noted that forcing architectural sparsity can cause networks to adopt non-linear encoding strategies rather than simply reducing superposition\[4\] — a critical caveat for PRISM design. The block-semi-orthogonal structure of efficient superposition is architecturally natural in a slotted system, where each slot constitutes a block.\[6\]

### 1.2 Topology simplifies monotonically across layers, with phase transitions at generalisation

Naitzat, Zhitnikov, and Lim (2020) conducted over 10,000 experiments using persistent homology, establishing three results. First, neural networks transform topologically complicated data into topologically simple data layer by layer — Betti numbers reduce monotonically to their minimal values (each class becomes a single connected component with no holes). Second, **ReLU reduces Betti numbers faster than smooth activations** because ReLU maps are non-homeomorphic and can collapse topology via many-to-one mappings.\[11\] Third, deep networks distribute topological changes evenly across layers while shallow networks concentrate changes in final layers.\[12\]\[13\]

The Carlsson group found that convolutional filters in early CNN layers organize in a **circular topology** matching the known topology of natural image statistics — the CNN independently discovers the same circular structure of oriented edge detectors found in statistical studies and in primary visual cortex.\[14\] This convergence between learned and biological topology is striking.

The memorisation-to-generalisation transition shows clear geometric signatures. DeMoss et al. (2024) demonstrated sharp complexity phase transitions during grokking: complexity rises during memorisation, then falls as the network discovers simpler generalising patterns, with unregularised networks remaining trapped in high-complexity states.\[15\]\[16\] Nanda et al. (2023) revealed three mechanistic phases:\[17\] memorisation, circuit formation (Fourier multiplication circuits develop), and cleanup (weight decay removes memorisation remnants).\[18\] The generalising circuit forms before the sudden test accuracy improvement.\[19\]\[20\] Rubin et al. (2024) mapped grokking to a first-order phase transition between Gaussian Feature Learning and Gaussian Mixture Feature Learning states.

Key quantitative measures that capture this transition include object manifold radius and dimension (Chung et al., 2018), feature rank (Fan et al., 2024), the Linear Mapping Number (Liu et al., 2023),\[18\] and spectral entropy from rate-distortion theory. Direct topological measures (Betti numbers tracked during training) remain sparse; most studies use complexity proxies.

### 1.3 The linear representation hypothesis holds for common concepts but breaks for multi-dimensional features

Park et al. (2023/2024) provided the definitive formalisation of the Linear Representation Hypothesis (LRH), proving that concept representations have a natural **non-Euclidean "causal inner product"** determined by unembedding vector covariance.\[21\] This inner product unifies probing (measurement) and steering (intervention) perspectives.\[21\]\[22\]\[23\] Empirical validation on LLaMA-2 7B confirmed linear representations for 22 concepts, and the causal inner product captured semantic structure where standard Euclidean metrics failed.\[22\]

However, the strong form of the LRH — that all features are one-dimensional directions — has been refuted. Engels et al. (2025, ICLR) discovered **irreducible multi-dimensional features** in GPT-2 and Mistral 7B, including circular representations for days of the week and months of the year. These 2D circular features are causally relevant for modular arithmetic.\[24\] Csordás et al. (2024) showed that low-capacity RNNs use magnitude-based "onion" representations — fundamentally non-linear — while larger networks develop linear representations.\[25\]\[26\] Jiang et al. (2024) proved that linearity arises from the next-token prediction objective and gradient descent's implicit bias, not from architecture, and that independent concepts should have orthogonal linear representations.\[27\]

The relationship between effective dimensionality and concept linearity is well-supported indirectly. Ansuini et al. (2019) showed intrinsic dimensionality follows a "hunchback" profile across layers — first increasing, then decreasing — and that **final-layer intrinsic dimensionality predicts test accuracy**\[28\] (lower ID correlates with better generalisation). This was not found with linear estimates (PCA) or in untrained networks.\[29\]

**SPECULATIVE — for later investigation.** No study directly measures concept linearity within individual slots of a slot-attention model using Park et al.'s formalisation. The architectural separation in slotted networks plausibly promotes linearity by reducing the number of features competing for representation within each subspace, but this remains untested. The finding that linearity depends on training data frequency (ICLR 2025) suggests that slots encoding frequently co-occurring entity types would exhibit stronger linearity than slots encoding rare configurations.

### 1.4 Different architectures converge toward shared representations, but the path matters

Huh et al. (2024, ICML Oral) proposed the Platonic Representation Hypothesis: representations across AI models are converging toward a shared statistical model of reality,\[30\]\[31\] driven by multitask scaling, capacity expansion, and simplicity bias.\[32\]\[33\] Their evidence includes increasing alignment between vision models over time and scale\[31\]\[34\] (measured by CKA and mutual nearest-neighbour), cross-modal convergence where larger LLMs show better alignment with ViT models,\[30\]\[35\] and the finding that better-performing models align more closely with biological neural representations.

Supporting evidence comes from multiple directions. Maniparambil et al. (2024) showed well-trained vision encoders exhibit high semantic similarity with language encoders regardless of training paradigm.\[36\] Ziyin et al. (2025) proved that in deep linear models, SGD with entropic regularisation enforces global alignment to a "perfect Platonic" solution.\[37\] However, critical tests reveal important caveats. Ciernik et al. (2024, accepted ICML 2025) found that the **training objective is the most crucial factor** determining representational similarity consistency across datasets,\[38\] partially undermining claims of objective-independent convergence.\[39\] Lampinen et al. (2024) warned that feature representation biases can lead to strongly biased inferences from common analysis methods.\[40\]

For structured architectures specifically, Nikooroo and Engel (2025) demonstrated that structural regularities improve both within-model generalisation and cross-model interoperability of learned features,\[40\] suggesting structured architectures may reach the common representation faster and more reliably. Slot Attention produces qualitatively different (factored, compositional) representations, but whether this structural difference persists at very large scale remains an open question.

### 1.5 Geometric diagnostics can distinguish reasoning from pattern matching

Dziri et al. (2023, NeurIPS Spotlight) established that transformer LLMs solve compositional tasks by **linearised subgraph matching** — recognising and retrieving memorised fragments of computation graphs rather than executing underlying algorithms. GPT-4 achieves only 59% accuracy on 3×3 digit multiplication and 4% on 4×4.\[41\] Performance decays monotonically with computation graph complexity, and correct predictions on unseen data can be explained by exposure to similar training subgraphs.

Lee et al. (2024, NeurIPS) provided the most direct geometric characterisation: the degree of compositionality in data is reflected in the **intrinsic dimensionality** of its representations. More compositional data maps to higher-dimensional manifolds. A striking dichotomy emerged: linear dimensionality encodes formal/syntactic aspects while nonlinear dimensionality encodes semantic aspects.\[42\] During training, a phase transition occurs from form-based to meaning-based dimensionality encoding.\[42\]

Several diagnostic measures now exist for distinguishing reasoning from pattern matching:

- **Intrinsic dimensionality**: higher for compositional data, lower for memorised templates (Lee et al., 2024)
- **Parallelism score**: measures whether variable changes produce consistent vector displacements regardless of context; high parallelism indicates abstract compositional representations\[43\] (Bernardi et al., 2020; Flesch et al., 2022)\[44\]
- **Reasoning manifold deviation**: geometric distance from the manifold of correct reasoning generations predicts failures (Li et al., 2025)
- **Trajectory coherence**: step-to-step cosine similarity between successive velocity vectors is approximately **−0.4** regardless of domain or scale — a universal "zig-zag" architectural invariant

A critical finding for PRISM: Mondorf et al. (2025) showed that a 5.7M-parameter model trained via meta-learning for compositionality outperforms GPT-4o on systematic generalisation of geometric transformations, demonstrating that **architectural and training inductive biases matter more than scale** for compositional reasoning.

---

## Domain 3: Neural geometry in neuroscience

### 3.1 Working memory items occupy orthogonal subspaces, with capacity set by available dimensionality

Murray et al. (2017) established that prefrontal cortex population activity during working memory contains a **low-dimensional mnemonic subspace** (2 PCs capturing 68% of stimulus variance for spatial locations) with temporal dynamics orthogonal to the mnemonic encoding. This orthogonality ensures dynamic single-neuron activity does not interfere with stable memory representations. Chaudhuri et al. (2019) demonstrated directly that the head-direction circuit constructs a topologically nontrivial 1D ring — isometric and invariant across waking and REM sleep — confirming continuous attractor dynamics.\[45\]\[46\]\[47\] Rajan et al. (2016) showed that working memory sequences emerge from largely disordered recurrent networks\[48\]\[49\] with effective dimensionality dropping from 38 (random) to 14 (trained).\[50\]

The most critical result for PRISM comes from Panichello and Buschman (2021): when monkeys held two coloured items in working memory, each item was encoded as a **ring in its own independent subspace** in lateral PFC, with median angle between item-specific planes of **79.1°** (IQR: 71.4°–85.1°). This near-orthogonality was not because different neurons encoded different items — **31–35% of neurons encoded both items** through mixed selectivity. Upon cue to report one item, the selected representation transforms from its independent subspace into a shared "template" subspace for behavioural readout. Libby and Buschman (2021) showed rotational dynamics reduce interference by rotating sensory activity into orthogonal memory subspaces.

The connection to the **4±1 working memory capacity** (Cowan, 2001) follows geometrically: if each item requires ~2 dimensions and items must be approximately orthogonal, a neural population of effective dimensionality ~8–10 can maintain ~4 items. Chunking reduces dimensionality per item, increasing capacity — consistent with Miller's higher 7±2 estimate when chunking is allowed. Fan et al. (2024) confirmed that hierarchically chunked sequences are represented in 2D neural geometry.\[51\]

**Actionable for PRISM.** This biological evidence strongly validates PRISM's slot architecture. Each slot corresponds to one quasi-orthogonal subspace. The biological slot count (~4) emerges from dimensionality constraints, suggesting PRISM's slot dimensionality and count should satisfy: **slot_dim × num_slots ≤ total_embedding_dim**, with ~2× overhead for orthogonality margins. The transformation from independent subspaces to a shared template subspace during readout parallels a cross-slot attention mechanism for output generation.\[52\]

### 3.2 Discrete attractor dynamics support signed gating with predictable statistics

Wong and Wang (2006) established the canonical attractor model for decision-making: two competing excitatory pools with mutual inhibition produce bistable dynamics\[53\] with a saddle-point boundary between attractor basins. Mante et al. (2013) showed that context-dependent computation in PFC emerges from a line attractor where irrelevant information produces transient perturbations that decay, while relevant information drives sustained movement. Wang et al. (2023) directly measured attractor dynamics reflecting confidence: **deep attractor basins corresponded to consistent decisions, shallow basins to inconsistent ones**, with basin depth peaking at 300–600 ms after cue onset.\[54\]

Inagaki et al. (2019) provided direct evidence for discrete attractor dynamics in mouse frontal cortex: neural activity **funnelled toward discrete endpoints** that were robust to transient optogenetic perturbations and occasionally switched to the alternative attractor, causing incorrect actions.\[55\] Discrete attractors offer several computational advantages over continuous ones: noise robustness through error correction,\[56\] immunity to diffusive drift (Burak & Fiete, 2012), pattern completion from partial inputs,\[57\] and\[56\] efficient downstream readout.

**Actionable for PRISM.** PRISM's signed gates should stabilise at discrete values (+1, −1, 0) through attractor-like dynamics rather than allowing continuous gate values. This would prevent drift during maintenance, enable clean composition of gated representations, and mirror the biological use of discrete attractors for categorical decisions. The depth of the attractor basin could be a learnable parameter controlling "conviction" — deeper basins resist revision, shallower ones permit flexible updating. This maps naturally to a temperature parameter in the gate activation function.

### 3.3 Grid cells reveal that periodic structure is optimal for relational coding

The Tolman-Eichenbaum Machine (Whittington et al., 2020) established that medial entorhinal cortex cells form a basis describing structural knowledge while hippocampal cells conjunctively bind this structure with sensory representations.\[58\]\[59\] The key principle is **factorisation of structural and sensory codes**, enabling generalisation across environments sharing relational structure. After learning, TEM cells spontaneously develop grid-cell, band-cell, border-cell, and object-vector-cell properties.

Critically, Whittington et al. (2022, ICLR) established a **formal mathematical equivalence between transformers and hippocampal models**: transformer queries and keys correspond to grid-like position encodings (MEC), values correspond to sensory content (LEC), and self-attention is equivalent to Hopfield-network memory retrieval.\[60\]\[61\] Constantinescu et al. (2016) demonstrated via fMRI that humans navigating abstract conceptual spaces exhibit hexagonal signal modulation identical to grid-cell signatures, in entorhinal cortex, vmPFC, and retrosplenial cortex.\[62\]\[63\]\[64\] Participants with stronger hexagonal modulation performed better (r = 0.432).\[62\]

Dorrell et al. (2023, ICLR Outstanding Paper Honourable Mention) derived necessary and sufficient conditions for when biologically-constrained representations modularise: **modularisation occurs when source variables have "sufficiently spread" support**, extending far beyond statistical independence.\[65\] For 2D continuous spaces, the mathematically optimal representation under biological constraints is **multiple modules of hexagonal grid cells** — the most parsimonious solution.\[66\]\[67\] Periodicity provides exponentially efficient coding (N modules with M phases encode M^N positions), translation invariance, and compositional structure.

**SPECULATIVE — for later investigation.** No published artificial architecture uses periodic slot representations. However, the convergence of evidence — grid cells as general relational codes, mathematical equivalence with transformers, optimality of periodic structure — strongly motivates investigating periodic basis functions within PRISM slots. Specifically, encoding slot positions or relational indices using multi-frequency periodic representations (analogous to multi-scale grid modules) could enable translation-equivariant relational operations where the same binding operation applies uniformly across the slot space.

### 3.4 Shattering dimensionality and participation ratio provide tools for measuring slot geometry

Bernardi et al. (2020) introduced two complementary geometric measures for prefrontal representations. **Shattering dimensionality** measures the fraction of binary dichotomies that can be linearly separated — high values indicate flexible, high-dimensional representations. **Cross-condition generalisation performance (CCGP)** measures whether decoders trained on a subset of conditions generalise to unseen conditions — high values indicate abstract structure. The remarkable finding: PFC representations simultaneously maintain high shattering dimensionality and high CCGP, requiring a specific **factored geometry** where task-relevant variables are encoded along parallel coding directions.\[68\]\[69\]

Jazayeri and Ostojic (2021) distinguished intrinsic dimensionality (number of independent latent variables — "what is encoded") from embedding dimensionality (number of state-space dimensions occupied — "how it's encoded").\[70\]\[71\] Embedding dimensionality can exceed intrinsic dimensionality, with excess dimensions serving computational functions like linear separability and robustness.\[72\] Chung and Abbott (2021) developed manifold capacity theory: the number of linearly separable object manifolds depends on manifold dimension, radius, and inter-manifold correlations — essentially a sphere-packing problem in neural state space.\[70\]\[73\]\[74\]

**Actionable for PRISM.** Three measures should be applied to PRISM's slot representations during training diagnostics:

- **Participation ratio** within each slot (measuring per-slot effective dimensionality) and across slots (measuring inter-slot independence); block-diagonal covariance structure would confirm proper slot separation
- **Parallelism score** across conditions to verify that the same variable (e.g., colour) creates parallel shifts in representation space regardless of slot assignment
- **CCGP** to verify that decoders trained on one subset of slot configurations generalise to unseen configurations

The Bernardi et al. finding that the brain achieves simultaneous abstraction and flexibility suggests PRISM should not aim for maximally disentangled slot representations but for an intermediate geometry that preserves both shattering dimensionality and generalisation.\[75\]

### 3.5 The 80:20 excitatory-inhibitory ratio constrains expected gate statistics

GABAergic inhibitory neurons comprise approximately **20% of neocortical neurons**,\[76\] a ratio conserved across species and from early development through adulthood (Sahara et al., 2012). Three major subtypes account for 80–90% of inhibitory neurons: **PV (parvalbumin, ~40%)** providing fast perisomatic blanket inhibition;\[76\] **SST (somatostatin, ~30%)** providing selective dendritic inhibition;\[77\] and **VIP (~15–20%)** preferentially inhibiting SST neurons, creating disinhibitory circuits (VIP→SST⊣Pyramidal = net excitation).\[78\]

Denève and Machens (2016) showed that tight E/I balance is not a nuisance but a **signature of efficient coding**: inhibitory currents track excitatory currents on millisecond timescales, enabling a cooperative population code that is orders of magnitude more precise than Poisson rate coding. Despite being only 20% of neurons, inhibitory neurons produce roughly **4× the synaptic current** of each excitatory neuron through higher firing rates and stronger synapses. Sparse coding emerges naturally from E/I balance.

For PRISM's signed gating, this biology predicts approximate gate statistics of **+1: 30–50%, −1: 10–20%, 0: 30–60%**, with the +1 to −1 ratio approximating the biological 4:1 E:I ratio and the substantial zero fraction reflecting the sparsity that E/I balance promotes. The ratio should be context-dependent: binding operations would activate more +1 gates, negation/suppression would activate more −1 gates, and the VIP-mediated disinhibitory pathway suggests PRISM should support gating of gates — a meta-gating mechanism where certain gates control whether other gates are active.

**SPECULATIVE — for later investigation.** The specific 80:20 ratio reflects evolutionary constraints on cell types and metabolic costs that may not apply to artificial networks. However, the functional logic — that efficient coding requires sparse, balanced representations with a minority of sign-flipping elements — is a robust computational principle. Monitoring PRISM's learned gate statistics during training and comparing them to these predictions would provide a direct test of whether artificial systems converge on similar ratios.

### 3.6 Prediction error is structured subtraction, not blanket negation

Rao and Ballard (1999) established hierarchical predictive coding: feedback connections carry predictions, feedforward connections carry residual errors (ε = input − prediction).\[79\]\[80\] Error signals are **orthogonal to the predicted component** by construction — the residual is the projection onto the null space of the prediction. Keller and Mrsic-Flogel (2018) proposed that this is a canonical cortical computation with two functional neuron classes: internal representation neurons (deep layers) encoding predictions, and comparator/error neurons (superficial layers) computing prediction errors via inhibitory subtraction.\[81\]\[82\]

Because biological neurons have non-negative firing rates, signed prediction errors are split into two populations: **positive prediction-error (pPE) neurons** activated when input exceeds prediction, and **negative prediction-error (nPE) neurons** activated when prediction exceeds input.\[83\]\[84\]\[85\] This two-channel scheme is supported by mouse V1 data. Millidge et al. (2021) proved that at convergence, prediction errors converge to backpropagation gradients\[86\] (ε_ℓ = ∂L/∂h_ℓ),\[87\] making prediction error a **directed, structured signal** indicating both magnitude and direction of error in high-dimensional space.

**Actionable for PRISM.** The −1 gate should encode structured prediction error rather than blanket negation. This means the −1 gate should invert specifically those dimensions where the current slot content deviates from expectation, preserving dimensions where content matches predictions. Geometrically, this is a projection operation followed by selective sign-flipping, not a uniform −1 multiplication. The biological pPE/nPE split suggests PRISM may benefit from two distinct −1 gate types: one for "more than expected" deviations and one for "less than expected" deviations, paralleling the biological two-channel error coding scheme.

---

## Cross-cutting synthesis

### The memorisation-to-generalisation transition is a geometric phase transition in both domains

In artificial networks, the transition manifests as cluster-to-manifold reorganisation: memorised examples form isolated clusters (small radius, low dimension) while generalised representations form smooth connected manifolds\[88\] (Stephenson et al., 2021). During grokking, this transition is first-order (Rubin et al., 2024) with analytically derivable critical exponents\[89\] (Žunkovič & Ilievski, 2024). Complexity rises during memorisation and falls during generalisation, with unregularised networks trapped in high-complexity states\[15\] (DeMoss et al., 2024).\[16\]

In biological networks, the analogue is the emergence of continuous attractor manifolds. Chaudhuri et al. (2019) showed population activity constructing ring manifolds whose topology matches encoded variables.\[46\]\[47\]\[90\] Gardner et al. (2022) extended this to toroidal topology for grid cells.\[91\]\[92\] Brownell (2026) demonstrated that topology strictly constrains learned transitions — ring topologies support robust successor transitions while folded manifolds exhibit systematic failures at discontinuities.\[93\]

**Actionable for PRISM.** PRISM's signed gates and forking mechanisms could implement explicit phase-cycling between expansion (memorisation) and compression (structure formation), analogous to the Gated Phase Transition algorithm (GAPT) that alternates these phases during pretraining.\[94\] Monitoring the participation ratio and manifold radius within slots during training would provide real-time diagnostic of whether PRISM is in a memorising or generalising regime. A sharp drop in within-slot intrinsic dimensionality accompanied by increased parallelism score across slots would signal the generalisation transition.

### Neural networks learn structured suppression, not logical negation

Across both domains, evidence converges on negation as **selective suppression** rather than inversion. In neuroscience, Papeo et al. (2021) showed via MEG that "not good" weakens the decodability of "good" without creating "bad" — negation mitigates rather than inverts. Beltrán et al. (2021) demonstrated that negation recruits domain-general inhibitory control mechanisms evolved for response prevention.\[95\] In artificial networks, the "ironic rebound" phenomenon shows transformers must internally activate X to suppress "not X," paralleling the biological two-step process.\[96\] Modern VLMs perform at **chance level on negation tasks** (Alhamoud et al., 2025), and joint embedding spaces cannot geometrically represent negation with a single vector — SpaceVLM proposes negation as subspace intersection rather than vector operation.\[97\]

The logical distinctions map to geometric operations: classical negation (complement of a region — intractable as a vector), constructive negation (mapping to a contradiction state), and paraconsistent negation (partial operation in a different subspace). Neural networks appear to learn something closest to **paraconsistent negation** — partial, structured suppression that allows coexistence of affirmed and negated content.

### Compression limits for structured representations follow from embedding theorems

The Johnson-Lindenstrauss lemma guarantees that n points can be embedded in O(log n / ε²) dimensions while preserving pairwise distances\[98\] — the target dimension depends only on log(n), explaining why neural hidden layers can be dramatically lower-dimensional than inputs.\[99\] The Whitney embedding theorem provides a tighter bound for manifold-structured data: a d-dimensional manifold can be embedded in 2d dimensions without topological distortion.\[2\] Elhage et al. (2022) showed that superposition enables further compression beyond these bounds for sparse features, encoding features as nearly-orthogonal directions with interference scaling inversely with co-activation probability.\[2\]\[100\]

For PRISM, these bounds suggest: each slot needs approximately **2× the intrinsic dimension of its content** (Whitney bound), inter-slot relational capacity requires **O(log K) effective dimensions** for K slots (JL bound), and within-slot superposition can further compress by a factor depending on feature sparsity. The binding and relational structure between slots imposes tighter constraints than the JL bound alone because compositional structure requires structured dimension allocation rather than random projection.

### Structure helps most at small scale, in compositional tasks, and for interpretability

The evidence consistently shows that **structured architectures provide maximal benefit in data-limited regimes** and for tasks requiring explicit compositional generalisation. Equivariant architectures for molecular modelling show dramatically better scaling than generic transformers — smaller equivariant models match much larger unstructured ones. Mondorf et al. (2025) demonstrated a 5.7M-parameter structured model outperforming GPT-4o on compositional geometric reasoning despite being ~1000× smaller. However, at very large scale, meta-learning can substantially reduce performance differences across architectures (Bencomo et al., 2025), and architectural impact on loss becomes less pronounced than scale effects\[101\] (Tay et al., 2023).

Slot Attention's known limitations include fixed slot count\[10\]\[102\] (addressed by AdaSlot), failure on complex real-world scenes,\[103\] training instability, and failure at novel property combinations even when individual properties are correctly identified (Montero et al., NeurIPS 2024). These constraints suggest PRISM needs adaptive slot allocation and should not assume that slot structure alone solves compositional generalisation.

---

## Implications for PRISM design

**Gate activation function.** Implement gates with attractor-like dynamics that stabilise at +1, −1, and 0 through a learnable energy landscape. Use a temperature parameter controlling attractor basin depth to modulate conviction/revisability. The biological evidence from Inagaki et al. (2019) and Wang et al. (2023) strongly supports discrete over continuous gate values for noise robustness and compositionality.\[54\]\[55\]

**Expected gate statistics.** Monitor learned gate distributions during training. Biological analogy predicts convergence toward approximately 30–50% active-positive (+1), 10–20% active-negative (−1), and 30–60% inactive (0) gates. The +1:−1 ratio should approximate 4:1, matching cortical E/I balance. Significant deviation from these ratios could indicate training pathology or task-specific adaptation worth investigating.

**Negation semantics.** The −1 gate should implement structured prediction error (projective subtraction in task-relevant subspaces) rather than blanket sign-flip. Consider implementing two −1 subtypes paralleling biological pPE/nPE populations, or using a learned mask that selects which dimensions within a slot are negated. The finding that VLMs cannot represent negation with single vectors confirms that PRISM's slot-level negation is a more appropriate granularity.\[97\]\[104\]\[105\]

**Slot dimensionality and count.** Set slot_dim ≥ 2 × expected intrinsic dimensionality of individual entities, with total slot count constrained by total_embedding_dim / (slot_dim × orthogonality_overhead). The biological capacity of ~4 items in quasi-orthogonal 2D subspaces within ~10 effective dimensions suggests a rough guideline. Include adaptive slot allocation to avoid fixed-count limitations.\[106\]

**Training diagnostics.** Implement the following geometric measures as training diagnostics: participation ratio within and across slots, parallelism score across conditions, CCGP for slot configurations, and within-slot intrinsic dimensionality trajectory. A generalisation transition should manifest as decreased within-slot ID, increased cross-slot parallelism, and stable or increasing shattering dimensionality.

**Periodic slot structure.** The mathematical optimality of hexagonal grid codes for relational encoding\[66\] (Dorrell et al., 2023) and the formal equivalence between transformers and hippocampal grid-cell models (Whittington et al., 2022)\[61\] motivate investigating multi-frequency periodic basis functions within slot position encodings. This is speculative but theoretically well-grounded.

**Meta-gating.** The VIP→SST⊣Pyramidal disinhibitory pathway in cortex — where one class of inhibitory neurons gates another\[78\] — suggests PRISM should support **gating of gates**: a meta-level mechanism where certain gates control whether other gates are active, enabling context-dependent switching between binding, negation, and forking modes.

## Conclusion

The geometric analysis literature reveals that PRISM's signed-gate architecture has deep biological precedent and mathematical justification, but the details of implementation matter enormously. Three findings stand out as most consequential. First, **negation in both biological and artificial networks is structured suppression, not inversion** — PRISM's −1 gate should implement selective, dimension-specific sign-flipping guided by prediction error structure, not uniform negation. Second, the **4:1 excitatory-to-inhibitory ratio with substantial sparsity** is a conserved principle of efficient coding that provides a concrete, testable prediction for PRISM's learned gate statistics. Third, the equivalence between transformer self-attention and hippocampal memory retrieval via grid-cell-like position encodings suggests that PRISM's slot structure is not merely an engineering convenience but captures a computational principle that evolution converged upon independently. The most immediate experimental priority is implementing geometric diagnostics (participation ratio, parallelism score, CCGP) to monitor whether PRISM's slot representations achieve the simultaneous high shattering dimensionality and high cross-condition generalisation that characterises biological prefrontal representations — the geometric signature that distinguishes genuine compositional computation from linearised pattern matching.

## Sources

1. [\[2209.10652\] Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
2. [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
3. [ToyModelsof Superposition](https://transformer-circuits.pub/2022/toy_model/toy_model.pdf)
4. [Superposition is not "just" neuron polysemanticity](https://www.alignmentforum.org/posts/8EyCQKuWo6swZpagS/superposition-is-not-just-neuron-polysemanticity)
5. [Polysemanticity and Capacity in Neural Networks](https://arxiv.org/pdf/2210.01892)
6. [\[2210.01892\] Polysemanticity and Capacity in Neural Networks](https://ar5iv.labs.arxiv.org/html/2210.01892)
7. [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
8. [Alignmentforum](https://www.alignmentforum.org/posts/z6QQJbtpkEAX3Aojj/interim-research-report-taking-features-out-of-superposition)
9. [Object-Centric Learning](https://www.emergentmind.com/topics/object-centric-learning-ocl)
10. [\[2006.15055\] Object-Centric Learning with Slot Attention](https://arxiv.org/abs/2006.15055)
11. [Topology of Deep Neural Networks](https://jmlr.org/papers/v21/20-345.html)
12. [\[2004.06093\] Topology of deep neural networks](https://arxiv.org/abs/2004.06093)
13. [Topology of deep neural networks | OpenReview](https://openreview.net/forum?id=SkgBfaNKPr)
14. [Using Topological Data Analysis to Understand the Behavior of Convolutional Neural Networks - KDnuggets](https://www.kdnuggets.com/2018/06/topological-data-analysis-convolutional-neural-networks.html)
15. [The complexity dynamics of grokking - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0167278925003367)
16. [\[2412.09810\] The Complexity Dynamics of Grokking](https://arxiv.org/abs/2412.09810)
17. [\[2301.05217\] Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
18. [Grokking Phase Transition in Neural Nets](https://www.emergentmind.com/topics/grokking-phase-transition)
19. [Published as a conference paper at ICLR 2023 PROGRESS MEASURES FOR GROKKING VIA](https://arxiv.org/pdf/2301.05217)
20. [Grokking](https://sidn.baulab.info/grokking/)
21. [\[2311.03658\] The Linear Representation Hypothesis and the Geometry of Large Language Models](https://arxiv.org/abs/2311.03658)
22. [The Linear Representation Hypothesis and the Geometry of Large Language Models](https://arxiv.org/html/2311.03658v2)
23. [The Linear Representation Hypothesis and the Geometry of Large Language Models | OpenReview](https://openreview.net/forum?id=T0PoOJg8cK&noteId=hIzVPo3wws)
24. [Not All Language Model Features Are Linear](https://arxiv.org/html/2405.14860v1)
25. [Linear Representation Hypothesis](https://www.emergentmind.com/topics/linear-representation-hypothesis-lrh)
26. [Recurrent Neural Networks Learn to Store and Generate Sequences using Non-Linear Representations - ACL Anthology](https://aclanthology.org/2024.blackboxnlp-1.17/)
27. [On the Origins of Linear Representations in Large Language Models](https://arxiv.org/html/2403.03867v1)
28. [\[1905.12784\] Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784)
29. [GitHub - ansuini/IntrinsicDimDeep: Code for the intrinsic dimensionality estimate of data representations](https://github.com/ansuini/IntrinsicDimDeep)
30. [\[2405.07987\] The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987)
31. [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html)
32. [The Platonic Representation Hypothesis](https://arxiv.org/html/2405.07987v1/)
33. [The Platonic Representation Hypothesis](https://phillipi.github.io/prh/)
34. ["Platonic Representation Hypothesis": Is AI converging on a common model of reality?](https://the-decoder.com/platonic-representation-hypothesis-is-ai-converging-on-a-common-model-of-reality/)
35. [The Platonic Representation Hypothesis: Toward a Grand Unified Statistical Model | Mindplex](https://magazine.mindplex.ai/post/the-platonic-representation-hypothesis-toward-a-grand-unified-statistical-model)
36. [The Platonic Representation Hypothesis](https://arxiv.org/pdf/2405.07987)
37. [Platonic Representation Hypothesis](https://www.emergentmind.com/topics/platonic-representation-hypothesis)
38. [Objective drives the consistency of representational similarity across datasets](https://arxiv.org/html/2411.05561v2)
39. [\[2411.05561\] Objective drives the consistency of representational similarity across datasets](https://arxiv.org/abs/2411.05561)
40. [\[PDF\] The Platonic Representation Hypothesis | Semantic Scholar](https://www.semanticscholar.org/paper/The-Platonic-Representation-Hypothesis-Huh-Cheung/66de49b3dcbbf0cca535335d597f94b702e2b95a)
41. [Faith and Fate: Limits of Transformers on Compositionality](https://proceedings.neurips.cc/paper_files/paper/2023/hash/deb3c28192f979302c157cb653c15e90-Abstract-Conference.html)
42. [Interpreting neural computations by examining intrinsic and embedding dimensionality of neural activity | Request PDF](https://www.researchgate.net/publication/354735308_Interpreting_neural_computations_by_examining_intrinsic_and_embedding_dimensionality_of_neural_activity)
43. [Neural population geometry: An approach for understanding biological and artificial neural networks - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10695674/)
44. [Compositional generalization through abstract](https://papers.neurips.cc/paper_files/paper/2022/file/d0241a0fb1fc9be477bdfde5e0da276a-Paper-Conference.pdf)
45. [Low- and high-dimensional computations in neural circuits - Rishidev Chaudhuri | Wu Tsai Neurosciences Institute](https://neuroscience.stanford.edu/events/low-and-high-dimensional-computations-neural-circuits-rishidev-chaudhuri)
46. [The intrinsic attractor manifold and population dynamics of a canonical cognitive circuit across waking and sleep | Nature Neuroscience](https://www.nature.com/articles/s41593-019-0460-x)
47. [The Intrinsic Attractor Manifold and Population Dynamics of a Canonical Cognitive Circuit Across Waking and Sleep (2019) | Rishidev Chaudhuri | 107 Citations](https://typeset.io/papers/the-intrinsic-attractor-manifold-and-population-dynamics-of-t8bfe4c601)
48. [Recurrent Network Models of Sequence Generation and Memory - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0896627316001021)
49. [Google Scholar](https://scholar.google.com/scholar_lookup?title=Recurrent+network+models+of+sequence+generation+and+memory&amp=&author=K+Rajan&amp=&author=CD+Harvey&amp=&author=DW+Tank&amp=&publication_year=2016&amp=&journal=Neuron&amp=&pages=128-142&amp=&doi=10.1016/j.neuron.2016.02.009&amp=&pmid=26971945)
50. [Recurrent Network models of sequence generation and memory - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4824643/)
51. [Two-dimensional neural geometry underpins hierarchical organization of sequence in human working memory - PubMed](https://pubmed.ncbi.nlm.nih.gov/39511344/)
52. [Working Memory Is Complex and Dynamic, Like Your Thoughts - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9832367/)
53. [A recurrent network mechanism of time integration in perceptual decisions - PubMed](https://pubmed.ncbi.nlm.nih.gov/16436619/)
54. [Attractor dynamics reflect decision confidence in macaque prefrontal cortex](https://www.biorxiv.org/content/10.1101/2023.09.17.558139v1.full.pdf)
55. [Discrete attractor dynamics underlies persistent activity in the frontal cortex. (2019) | Hidehiko K. Inagaki | 133 Citations](https://typeset.io/papers/discrete-attractor-dynamics-underlies-persistent-activity-in-43pq8fznf0)
56. [Models of attractor dynamics in the brain](https://arxiv.org/html/2505.01098v1)
57. [Attractor Dynamics of Spatially Correlated Neural Activity in the Limbic System - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5613981/)
58. [The Tolman-Eichenbaum Machine: Unifying Space and Relational Memory through Generalization in the Hippocampal Formation - PubMed](https://pubmed.ncbi.nlm.nih.gov/33181068/)
59. [The Tolman-Eichenbaum Machine: Unifying Space and Relational Memory through Generalization in the Hippocampal Formation - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S009286742031388X)
60. [\[2112.04035\] Relating transformers to models and neural representations of the hippocampal formation](https://arxiv.org/abs/2112.04035)
61. [\[2112.04035\] Relating transformers to models and neural representations of the hippocampal formation](https://ar5iv.labs.arxiv.org/html/2112.04035)
62. [Organizing conceptual knowledge in humans with a gridlike code - PubMed](https://pubmed.ncbi.nlm.nih.gov/27313047/)
63. [Organizing conceptual knowledge in humans with a gridlike code | Science](https://www.science.org/doi/10.1126/science.aaf0941)
64. [Organizing Conceptual Knowledge in Humans with a Grid-like Code - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5248972/)
65. [Remembered reward locations restructure entorhinal spatial maps | Request PDF](https://www.researchgate.net/publication/332062904_Remembered_reward_locations_restructure_entorhinal_spatial_maps)
66. [Organizing Conceptual Knowledge in Humans with a Grid-like Code](https://www.researchgate.net/publication/304031376_Organizing_Conceptual_Knowledge_in_Humans_with_a_Grid-like_Code)
67. [\[PDF\] Actionable Neural Representations: Grid Cells from Minimal Constraints | Semantic Scholar](https://www.semanticscholar.org/paper/Actionable-Neural-Representations:-Grid-Cells-from-Dorrell-Latham/85cf245799721ff7278c93e1dfb5560db261638a)
68. [The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex - PubMed](https://pubmed.ncbi.nlm.nih.gov/33058757/)
69. [The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex for Cell - IBM Research](https://research.ibm.com/publications/the-geometry-of-abstraction-in-the-hippocampus-and-prefrontal-cortex)
70. [Neural population geometry: An approach for understanding biological and artificial neural networks - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0959438821001227)
71. [\[2107.04084\] Interpreting neural computations by examining intrinsic and embedding dimensionality of neural activity](https://arxiv.org/abs/2107.04084)
72. [(PDF) Neural population geometry: An approach for understanding biological and artificial neural networks](https://www.researchgate.net/publication/356382025_Neural_population_geometry_An_approach_for_understanding_biological_and_artificial_neural_networks)
73. [The manifold framework of neural circuits - Geometry Matters](https://geometrymatters.com/the-manifold-framework-of-neural-circuits/)
74. [Neural Population Geometry](https://www.emergentmind.com/topics/neural-population-geometry)
75. [The geometry of abstraction in the hippocampus and prefrontal cortex.](https://archive.connect.h1.co/article/738833069/)
76. [Inhibitory stabilization and visual coding in cortical circuits with multiple interneuron subtypes | Journal of Neurophysiology | American Physiological Society](https://journals.physiology.org/doi/full/10.1152/jn.00732.2015)
77. [Inhibitory Cell Types, Circuits and Receptive Fields in Mouse Visual Cortex - Micro-, Meso- and Macro-Connectomics of the Brain - NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK435769/)
78. [VIP interneurons regulate cortical size tuning and visual perception - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10168200/)
79. [Predictive coding - Wikipedia](https://en.wikipedia.org/wiki/Predictive_coding)
80. [Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects | Nature Neuroscience](https://www.nature.com/articles/nn0199_79)
81. [Predictive Processing: A Canonical Cortical Computation: Neuron](<https://www.cell.com/neuron/fulltext/S0896-6273(18)30857-2>)
82. [Predictive Processing: A Canonical Cortical Computation - PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6400266/)
83. [Prediction-error neurons in circuits with multiple neuron types: Formation, refinement, and functional implications | PNAS](https://www.pnas.org/doi/10.1073/pnas.2115699119)
84. [Prediction-error neurons in circuits with multiple neuron types: Formation, refinement, and functional implications - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9060484/)
85. [Cortical networks with multiple interneuron types generate ...](https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1013469&type=printable)
86. [On the relationship between predictive coding and backpropagation | PLOS One](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0266102)
87. [Under review as a conference paper at ICLR 2021 PREDICTIVE CODING APPROXIMATES](https://openreview.net/pdf/cf265d888b10e6a8f351a7945c93545f5dfa3048.pdf)
88. [\[2105.14602\] On the geometry of generalization and memorization in deep neural networks](https://arxiv.org/abs/2105.14602)
89. [Grokking phase transitions in learning local rules with gradient descent | The Journal of Machine Learning Research](https://dl.acm.org/doi/10.5555/3722577.3722776)
90. [The intrinsic attractor manifold and population dynamics of a canonical cognitive circuit across waking and sleep - PubMed](https://pubmed.ncbi.nlm.nih.gov/31406365/)
91. [Attractor and integrator networks in the brain | Nature Reviews Neuroscience](https://www.nature.com/articles/s41583-022-00642-0)
92. [Learning accurate path integration in ring attractor models of the head direction system | eLife](https://elifesciences.org/articles/69841)
93. [Learning Discrete Successor Transitions in Continuous Attractor Networks: Emergence, Limits, and Topological Constraints](https://arxiv.org/html/2601.15336)
94. [Memorization-Compression Cycles Improve Generalization](https://arxiv.org/html/2505.08727)
95. [Inhibitory Mechanisms in the Processing of Negations: A Neural Reuse Hypothesis - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8660707/)
96. [Don’t Think of the White Bear: Ironic Negation in Transformer Models Under Cognitive Load](https://arxiv.org/html/2511.12381)
97. [SpaceVLM: Sub-Space Modeling of Negation in Vision-Language Models](https://arxiv.org/html/2511.12331)
98. [Johnson–Lindenstrauss lemma - Wikipedia](https://en.wikipedia.org/wiki/Johnson%E2%80%93Lindenstrauss_lemma)
99. [Lecture 11: Dimensionality Reduction and Sparsity.](https://www.cs.cornell.edu/courses/cs4787/2021sp/lectures/Lecture11.pdf)
100. [Training Superior Sparse Autoencoders for Instruct Models](https://arxiv.org/html/2506.07691v1)
101. [Demystify Transformers: A Guide to Scaling Laws | by Yu-Cheng Tsai | Sage Ai | Medium](https://medium.com/sage-ai/demystify-transformers-a-comprehensive-guide-to-scaling-laws-attention-mechanism-fine-tuning-fffb62fc2552)
102. [Under review as a conference paper at ICLR 2024 ADAPTIVE SLOT ATTENTION:](https://openreview.net/pdf/90cfadd12fc08b22c0702a02bf6f5b1fa2e4a6fb.pdf)
103. [OBJECT-CENTRIC LEARNING WITH SLOT MIXTURE ...](https://proceedings.iclr.cc/paper_files/paper/2024/file/e2e98d179f2f9645a20b11ae5e64bc78-Paper-Conference.pdf)
104. [Study shows vision-language models can’t handle queries with negation words | MIT News | Massachusetts Institute of Technology](https://news.mit.edu/2025/study-shows-vision-language-models-cant-handle-negation-words-queries-0514)
105. [\[2501.09425\] Vision-Language Models Do Not Understand Negation](https://arxiv.org/abs/2501.09425)
106. [\[2406.09196\] Adaptive Slot Attention: Object Discovery with Dynamic Slot Number](https://arxiv.org/abs/2406.09196)
