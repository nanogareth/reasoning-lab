"""Synthetic propositional Horn-clause / directed-graph deduction benchmark.

Each example encodes a shuffled set of directed edges (definite Horn clauses
``u -> v``) over a fixed entity vocabulary ``E0..E{n_entities-1}`` and asks
whether a target entity ``v`` is reachable from ``u`` (``TRUE`` / ``FALSE``).

Shortcut controls baked into generation:
- Fixed entity vocabulary across all splits (zero OOV).
- Fixed ``n_edges`` across all depths and both classes (no length leak).
- Shuffled edge order per example (no position-order leak).
- Balanced 50/50 ``TRUE``/``FALSE`` priors at every depth and split.
- Hard negatives built by breaking one spine edge and adding a degree-preserving
  decoy edge so ``out_degree(u) >= 1`` and ``in_degree(v) >= 1`` hold for both
  classes.
- Positive examples default to ``unique_path=True`` so removing any edge on the
  shortest proof trace flips ``TRUE`` to ``FALSE`` (counterfactual guarantee).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence

Edge = tuple[int, int]

# Special vocabulary tokens kept separate from entity tokens E0..E{N-1}.
TOK_EDGE = "EDGE"
TOK_SEP = "SEP"
TOK_QUERY = "QUERY"
TOK_TRUE = "TRUE"
TOK_FALSE = "FALSE"
TOK_NONE = "NONE"


@dataclass(frozen=True)
class HornGraphConfig:
    """Configuration for generating leakage-checked Horn-graph splits."""

    n_entities: int = 14
    n_edges: int = 10
    train_depths: tuple[int, ...] = (1, 2, 3)
    ood_depths: tuple[int, ...] = (4, 5)
    n_train: int = 2000
    n_val_id: int = 400
    n_test_ood: int = 400
    seed: int = 42
    max_attempts_per_example: int = 200

    def __post_init__(self) -> None:
        if self.n_entities < 4:
            raise ValueError("n_entities must be >= 4")
        all_depths = self.train_depths + self.ood_depths
        if not self.train_depths or not self.ood_depths:
            raise ValueError("train_depths and ood_depths must be non-empty")
        if min(all_depths) < 1:
            raise ValueError("all depths must be >= 1")
        max_depth = max(all_depths)
        if max_depth + 1 > self.n_entities:
            raise ValueError(f"max depth {max_depth} requires at least {max_depth + 1} entities")
        if self.n_edges < max_depth + 1:
            # Need room for the longest spine plus at least one extra edge for
            # clean degree-preserving hard negatives.
            raise ValueError(f"n_edges ({self.n_edges}) must be >= max_depth + 1 ({max_depth + 1})")
        for name in ("n_train", "n_val_id", "n_test_ood"):
            val = getattr(self, name)
            if val <= 0 or val % 2 != 0:
                raise ValueError(f"{name} ({val}) must be a positive even integer")


@dataclass(frozen=True)
class HornGraphExample:
    """Single directed-graph reachability example with proof/counterfactual metadata."""

    edges: tuple[Edge, ...]
    query: Edge
    label: str  # TOK_TRUE or TOK_FALSE
    hop_depth: int  # exact shortest-path length for TRUE; target broken-spine length for FALSE
    proof_path: tuple[int, ...]  # canonical shortest path for TRUE; empty tuple for FALSE
    critical_edge: Edge | None  # deleting this edge flips TRUE -> FALSE; None for FALSE
    split: str

    @property
    def prompt(self) -> str:
        return format_prompt(self.edges, self.query)

    @property
    def proof_text(self) -> str:
        if not self.proof_path:
            return TOK_NONE
        return " ".join(f"E{node}" for node in self.proof_path)

    @property
    def graph_key(self) -> tuple[Edge, ...]:
        """Order-invariant canonical edge-set key for split-disjointness checks."""
        return tuple(sorted(self.edges))


@dataclass(frozen=True)
class HornGraphDataset:
    """Complete dataset bundle with train, ID validation, OOD-depth test, and counterfactuals."""

    config: HornGraphConfig
    train: list[HornGraphExample]
    val_id: list[HornGraphExample]
    test_ood_depth: list[HornGraphExample]
    counterfactual: list[tuple[HornGraphExample, HornGraphExample]]


def format_prompt(edges: Sequence[Edge], query: Edge) -> str:
    """Serialize edges and query into whitespace-separated tokens."""
    edge_parts = [f"{TOK_EDGE} E{u} E{v}" for u, v in edges]
    return f" {TOK_SEP} ".join(edge_parts) + f" {TOK_QUERY} E{query[0]} E{query[1]}"


def shortest_path(edges: Iterable[Edge], src: int, dst: int) -> list[int] | None:
    """Return shortest directed path from ``src`` to ``dst`` via BFS, or ``None``."""
    if src == dst:
        return [src]
    adj: dict[int, list[int]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    queue: deque[tuple[int, list[int]]] = deque([(src, [src])])
    seen = {src}
    while queue:
        node, path = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt == dst:
                return path + [nxt]
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None


def is_reachable(edges: Iterable[Edge], src: int, dst: int) -> bool:
    """Return True iff there is a directed path from ``src`` to ``dst``."""
    return shortest_path(edges, src, dst) is not None


def _all_reachable_from(edges: Iterable[Edge], src: int) -> set[int]:
    adj: dict[int, list[int]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    seen = {src}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _all_reaching(edges: Iterable[Edge], dst: int) -> set[int]:
    rev: dict[int, list[int]] = {}
    for u, v in edges:
        rev.setdefault(v, []).append(u)
    seen = {dst}
    queue = deque([dst])
    while queue:
        node = queue.popleft()
        for prev in rev.get(node, ()):
            if prev not in seen:
                seen.add(prev)
                queue.append(prev)
    return seen


def _sample_positive_graph(
    rng: random.Random,
    n_entities: int,
    n_edges: int,
    depth: int,
) -> tuple[list[Edge], Edge, list[int]]:
    """Build a directed graph with a unique shortest path of exact length ``depth``.

    Every distractor edge is checked so that:
    1. It does not shorten the distance from ``u`` to ``v``.
    2. It does not introduce a second path between ``u`` and ``v`` (keeping every
       spine edge counterfactual-critical).
    """
    spine = rng.sample(range(n_entities), depth + 1)
    src, dst = spine[0], spine[-1]
    spine_edges: list[Edge] = [(spine[i], spine[i + 1]) for i in range(depth)]
    edge_set: set[Edge] = set(spine_edges)
    spine_set = set(spine)
    non_spine = [n for n in range(n_entities) if n not in spine_set]

    # Candidate distractor edges are drawn from all non-self pairs.
    # To guarantee removing ANY spine edge breaks src -> dst, we forbid edges
    # whose source is reachable from src AND whose target can reach dst.
    all_pairs = [(u, v) for u in range(n_entities) for v in range(n_entities) if u != v]
    rng.shuffle(all_pairs)

    for u, v in all_pairs:
        if len(edge_set) >= n_edges:
            break
        if (u, v) in edge_set:
            continue
        # Reject any edge that connects an ancestor-of-something-from-src to a
        # node that can reach dst, preserving single-path counterfactual criticality.
        fwd = _all_reachable_from(edge_set, src)
        bwd = _all_reaching(edge_set, dst)
        if u in fwd and v in bwd:
            continue
        # Also avoid adding a shortcut into a spine node from an earlier reachable
        # node, or out of a spine node into a later node that can reach dst.
        # The check (u in fwd and v in bwd) already prevents all src -> dst bypasses
        # AND shortcuts, so the remaining check is just avoiding duplicate edges.
        if (u in spine_set and v in spine_set) and non_spine:
            # Prefer distractors touching non-spine nodes to keep graphs natural.
            continue
        edge_set.add((u, v))

    # Fallback pass allowing spine-to-spine distractors if strictly safe.
    if len(edge_set) < n_edges:
        for u, v in all_pairs:
            if len(edge_set) >= n_edges:
                break
            if (u, v) in edge_set:
                continue
            fwd = _all_reachable_from(edge_set, src)
            bwd = _all_reaching(edge_set, dst)
            if u in fwd and v in bwd:
                continue
            edge_set.add((u, v))

    if len(edge_set) != n_edges:
        raise RuntimeError(f"Could not place {n_edges} safe distractor edges for depth {depth}")

    edges = list(edge_set)
    rng.shuffle(edges)
    return edges, (src, dst), spine


def _sample_hard_negative_graph(
    rng: random.Random,
    n_entities: int,
    n_edges: int,
    depth: int,
) -> tuple[list[Edge], Edge]:
    """Build a broken-chain negative graph matching depth, length, and endpoint degrees.

    Starts from a spine of length ``depth``, drops one spine edge ``(s_k, s_{k+1})``,
    and fills the remaining budget so that ``src`` has ``out_degree >= 1``,
    ``dst`` has ``in_degree >= 1``, total edge count equals ``n_edges``, and
    ``dst`` is strictly unreachable from ``src``.
    """
    spine = rng.sample(range(n_entities), depth + 1)
    src, dst = spine[0], spine[-1]
    spine_edges: list[Edge] = [(spine[i], spine[i + 1]) for i in range(depth)]
    cut_idx = rng.randrange(depth)
    kept_spine = [e for i, e in enumerate(spine_edges) if i != cut_idx]
    edge_set: set[Edge] = set(kept_spine)

    non_spine = [n for n in range(n_entities) if n not in set(spine)]
    # Guarantee out_degree(src) >= 1 even when cut_idx == 0.
    if not any(u == src for u, _ in edge_set):
        # Connect src to a non-spine node (or early dead-end) that cannot reach dst.
        bwd = _all_reaching(edge_set, dst)
        candidates = [n for n in non_spine if n != src and n not in bwd]
        if not candidates:
            candidates = [n for n in range(n_entities) if n != src and n != dst and n not in bwd]
        edge_set.add((src, rng.choice(candidates)))

    # Guarantee in_degree(dst) >= 1 even when cut_idx == depth - 1.
    if not any(v == dst for _, v in edge_set):
        fwd = _all_reachable_from(edge_set, src)
        candidates = [n for n in non_spine if n != dst and n not in fwd]
        if not candidates:
            candidates = [n for n in range(n_entities) if n != dst and n != src and n not in fwd]
        edge_set.add((rng.choice(candidates), dst))

    # Fill remaining edges to exact n_edges while preserving unreachability.
    all_pairs = [(u, v) for u in range(n_entities) for v in range(n_entities) if u != v]
    rng.shuffle(all_pairs)
    for u, v in all_pairs:
        if len(edge_set) >= n_edges:
            break
        if (u, v) in edge_set:
            continue
        fwd = _all_reachable_from(edge_set, src)
        bwd = _all_reaching(edge_set, dst)
        if u in fwd and v in bwd:
            continue
        edge_set.add((u, v))

    if len(edge_set) != n_edges:
        raise RuntimeError(f"Could not build hard negative of size {n_edges} for depth {depth}")

    edges = list(edge_set)
    rng.shuffle(edges)
    return edges, (src, dst)


def verify_counterfactual(example: HornGraphExample) -> bool:
    """Return True iff deleting ``example.critical_edge`` flips ``TRUE`` to ``FALSE``."""
    if example.label != TOK_TRUE or example.critical_edge is None:
        return False
    if example.critical_edge not in example.edges:
        return False
    if not is_reachable(example.edges, example.query[0], example.query[1]):
        return False
    perturbed = [e for e in example.edges if e != example.critical_edge]
    return not is_reachable(perturbed, example.query[0], example.query[1])


def make_counterfactual(example: HornGraphExample, rng: random.Random) -> HornGraphExample:
    """Construct the counterfactual ``FALSE`` example by removing ``critical_edge``."""
    if example.label != TOK_TRUE or example.critical_edge is None:
        raise ValueError("Counterfactual requires a TRUE example with a critical_edge")
    perturbed = [e for e in example.edges if e != example.critical_edge]
    rng.shuffle(perturbed)
    if is_reachable(perturbed, example.query[0], example.query[1]):
        raise RuntimeError("Removing critical_edge did not break reachability")
    return HornGraphExample(
        edges=tuple(perturbed),
        query=example.query,
        label=TOK_FALSE,
        hop_depth=example.hop_depth,
        proof_path=(),
        critical_edge=None,
        split=f"{example.split}_cf",
    )


def _generate_split(
    rng: random.Random,
    cfg: HornGraphConfig,
    depths: Sequence[int],
    n_examples: int,
    split_name: str,
    used_graphs: set[tuple[Edge, ...]],
) -> list[HornGraphExample]:
    examples: list[HornGraphExample] = []
    n_per_class = n_examples // 2
    n_depths = len(depths)

    # Exact balanced quota across classes and depths.
    for label in (TOK_TRUE, TOK_FALSE):
        for i in range(n_per_class):
            depth = depths[i % n_depths]
            for _ in range(cfg.max_attempts_per_example):
                if label == TOK_TRUE:
                    edges, query, spine = _sample_positive_graph(rng, cfg.n_entities, cfg.n_edges, depth)
                    key = tuple(sorted(edges))
                    if key in used_graphs:
                        continue
                    path = shortest_path(edges, query[0], query[1])
                    if path is None or len(path) - 1 != depth:
                        continue
                    # Pick a random edge on the proof trace and verify it is critical.
                    path_edges = [(path[j], path[j + 1]) for j in range(len(path) - 1)]
                    crit = rng.choice(path_edges)
                    ex = HornGraphExample(
                        edges=tuple(edges),
                        query=query,
                        label=TOK_TRUE,
                        hop_depth=depth,
                        proof_path=tuple(path),
                        critical_edge=crit,
                        split=split_name,
                    )
                    if not verify_counterfactual(ex):
                        continue
                else:
                    edges, query = _sample_hard_negative_graph(rng, cfg.n_entities, cfg.n_edges, depth)
                    key = tuple(sorted(edges))
                    if key in used_graphs:
                        continue
                    if is_reachable(edges, query[0], query[1]):
                        continue
                    ex = HornGraphExample(
                        edges=tuple(edges),
                        query=query,
                        label=TOK_FALSE,
                        hop_depth=depth,
                        proof_path=(),
                        critical_edge=None,
                        split=split_name,
                    )
                used_graphs.add(key)
                examples.append(ex)
                break
            else:
                raise RuntimeError(
                    f"Exhausted {cfg.max_attempts_per_example} attempts generating "
                    f"{split_name} {label} example at depth {depth}"
                )

    rng.shuffle(examples)
    return examples


def generate_dataset(config: HornGraphConfig | None = None) -> HornGraphDataset:
    """Generate deterministic train, ID val, OOD-depth test, and counterfactual pairs."""
    cfg = config or HornGraphConfig()
    rng = random.Random(cfg.seed)
    used_graphs: set[tuple[Edge, ...]] = set()

    train = _generate_split(rng, cfg, cfg.train_depths, cfg.n_train, "train", used_graphs)
    val_id = _generate_split(rng, cfg, cfg.train_depths, cfg.n_val_id, "val_id", used_graphs)
    test_ood = _generate_split(rng, cfg, cfg.ood_depths, cfg.n_test_ood, "test_ood_depth", used_graphs)

    # Pair every positive example in val_id and test_ood_depth with its edge-deletion counterfactual.
    cf_pairs: list[tuple[HornGraphExample, HornGraphExample]] = []
    for ex in val_id + test_ood:
        if ex.label == TOK_TRUE:
            cf_pairs.append((ex, make_counterfactual(ex, rng)))

    return HornGraphDataset(
        config=cfg,
        train=train,
        val_id=val_id,
        test_ood_depth=test_ood,
        counterfactual=cf_pairs,
    )


def vocab_tokens(n_entities: int) -> list[str]:
    """Return the fixed vocabulary list for ``n_entities``."""
    return [TOK_EDGE, TOK_SEP, TOK_QUERY, TOK_TRUE, TOK_FALSE, TOK_NONE] + [f"E{i}" for i in range(n_entities)]


def degree_summary(examples: Sequence[HornGraphExample]) -> dict[str, float]:
    """Compute mean endpoint degrees by class to verify no trivial degree shortcut."""
    pos_out, neg_out, pos_in, neg_in = [], [], [], []
    for ex in examples:
        u, v = ex.query
        out_deg = sum(1 for a, _ in ex.edges if a == u)
        in_deg = sum(1 for _, b in ex.edges if b == v)
        if ex.label == TOK_TRUE:
            pos_out.append(out_deg)
            pos_in.append(in_deg)
        else:
            neg_out.append(out_deg)
            neg_in.append(in_deg)
    def _mean(xs: list[int]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "pos_mean_out_deg_u": _mean(pos_out),
        "neg_mean_out_deg_u": _mean(neg_out),
        "pos_mean_in_deg_v": _mean(pos_in),
        "neg_mean_in_deg_v": _mean(neg_in),
    }
