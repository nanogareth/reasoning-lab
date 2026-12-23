"""Split-invariant and counterfactual tests for the Horn-graph benchmark generator."""

from __future__ import annotations

from collections import Counter

from reasoning_lab.data import (
    HornGraphConfig,
    TOK_FALSE,
    TOK_NONE,
    TOK_TRUE,
    degree_summary,
    generate_dataset,
    is_reachable,
    shortest_path,
    verify_counterfactual,
    vocab_tokens,
)
from reasoning_lab.utils import (
    check_class_balance,
    check_length_coverage,
    check_no_input_overlap,
    check_no_oov_tokens,
)


def _small_config(seed: int = 42) -> HornGraphConfig:
    return HornGraphConfig(
        n_entities=14,
        n_edges=10,
        train_depths=(1, 2, 3),
        ood_depths=(4, 5),
        n_train=240,
        n_val_id=60,
        n_test_ood=60,
        seed=seed,
    )


def test_dataset_is_deterministic_for_same_seed():
    cfg = _small_config(seed=123)
    ds1 = generate_dataset(cfg)
    ds2 = generate_dataset(cfg)
    assert [e.prompt for e in ds1.train] == [e.prompt for e in ds2.train]
    assert [e.label for e in ds1.test_ood_depth] == [e.label for e in ds2.test_ood_depth]
    assert [e.proof_path for e in ds1.test_ood_depth] == [e.proof_path for e in ds2.test_ood_depth]


def test_zero_oov_and_zero_graph_overlap_across_splits():
    ds = generate_dataset(_small_config())
    train_prompts = [e.prompt for e in ds.train]
    for name, split in (("val_id", ds.val_id), ("test_ood_depth", ds.test_ood_depth)):
        split_prompts = [e.prompt for e in split]
        assert check_no_oov_tokens(train_prompts, split_prompts) == [], f"OOV in {name}"
        assert check_no_input_overlap(train_prompts, split_prompts) == 0, f"Prompt overlap in {name}"

    train_keys = {e.graph_key for e in ds.train}
    val_keys = {e.graph_key for e in ds.val_id}
    ood_keys = {e.graph_key for e in ds.test_ood_depth}
    assert not (train_keys & val_keys)
    assert not (train_keys & ood_keys)
    assert not (val_keys & ood_keys)

    # All emitted tokens must belong to the fixed declared vocabulary.
    allowed = set(vocab_tokens(ds.config.n_entities))
    for ex in ds.train + ds.val_id + ds.test_ood_depth:
        assert set(ex.prompt.split()) <= allowed
        assert ex.label in {TOK_TRUE, TOK_FALSE}


def test_exact_depth_separation_and_fixed_sequence_length():
    cfg = _small_config()
    ds = generate_dataset(cfg)
    assert {e.hop_depth for e in ds.train} == set(cfg.train_depths)
    assert {e.hop_depth for e in ds.val_id} == set(cfg.train_depths)
    assert {e.hop_depth for e in ds.test_ood_depth} == set(cfg.ood_depths)
    assert max(e.hop_depth for e in ds.train) < min(e.hop_depth for e in ds.test_ood_depth)

    # Fixed n_edges keeps prompt token length identical across all splits and classes.
    train_prompts = [e.prompt for e in ds.train]
    ood_prompts = [e.prompt for e in ds.test_ood_depth]
    cov = check_length_coverage(train_prompts, ood_prompts)
    assert cov["test_exceeding_train_frac"] == 0.0
    assert cov["max_train_len"] == cov["max_test_len"]


def test_balanced_class_priors_overall_and_per_depth():
    ds = generate_dataset(_small_config())
    for name, split in (("train", ds.train), ("val_id", ds.val_id), ("test_ood_depth", ds.test_ood_depth)):
        bal = check_class_balance([e.label for e in split], max_imbalance=0.0)
        assert bal["balanced"] is True, f"Imbalanced split {name}: {bal}"
        by_depth: dict[int, Counter[str]] = {}
        for ex in split:
            by_depth.setdefault(ex.hop_depth, Counter())[ex.label] += 1
        for depth, counts in by_depth.items():
            assert counts[TOK_TRUE] == counts[TOK_FALSE], f"Imbalanced {name} depth {depth}: {counts}"


def test_labels_proofs_and_counterfactuals_are_exact():
    ds = generate_dataset(_small_config())
    for ex in ds.train + ds.val_id + ds.test_ood_depth:
        path = shortest_path(ex.edges, ex.query[0], ex.query[1])
        if ex.label == TOK_TRUE:
            assert path is not None
            assert len(path) - 1 == ex.hop_depth
            assert tuple(path) == ex.proof_path
            assert verify_counterfactual(ex) is True
        else:
            assert path is None
            assert ex.proof_path == ()
            assert ex.proof_text == TOK_NONE
            assert ex.critical_edge is None
            # Hard-negative endpoint-degree floor: no trivial 0-degree shortcut.
            assert any(u == ex.query[0] for u, _ in ex.edges)
            assert any(v == ex.query[1] for _, v in ex.edges)

    assert len(ds.counterfactual) == sum(e.label == TOK_TRUE for e in ds.val_id + ds.test_ood_depth)
    for pos, neg in ds.counterfactual:
        assert pos.label == TOK_TRUE and neg.label == TOK_FALSE
        assert pos.query == neg.query
        assert len(neg.edges) == len(pos.edges) - 1
        assert is_reachable(pos.edges, *pos.query) is True
        assert is_reachable(neg.edges, *neg.query) is False


def test_degree_summary_has_no_zero_degree_shortcut():
    ds = generate_dataset(_small_config())
    summary = degree_summary(ds.test_ood_depth)
    assert summary["pos_mean_out_deg_u"] >= 1.0
    assert summary["neg_mean_out_deg_u"] >= 1.0
    assert summary["pos_mean_in_deg_v"] >= 1.0
    assert summary["neg_mean_in_deg_v"] >= 1.0
