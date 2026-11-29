"""Fast (<1s) split sanity checks to catch OOV, leakage, and distribution bugs before training."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence


def check_no_oov_tokens(train_inputs: Iterable[str], test_inputs: Iterable[str]) -> list[str]:
    """Return sorted tokens present in ``test_inputs`` that never appear in ``train_inputs``."""
    train_vocab = {tok for text in train_inputs for tok in text.split()}
    test_vocab = {tok for text in test_inputs for tok in text.split()}
    return sorted(test_vocab - train_vocab)


def check_no_input_overlap(train_inputs: Iterable[str], test_inputs: Iterable[str]) -> int:
    """Return count of exact string overlaps between train and test inputs."""
    return len(set(train_inputs) & set(test_inputs))


def check_length_coverage(train_inputs: Sequence[str], test_inputs: Sequence[str]) -> dict[str, float | int]:
    """Measure max train length and fraction of test items exceeding it."""
    max_train = max((len(t.split()) for t in train_inputs), default=0)
    n_test = len(test_inputs)
    n_longer = sum(len(t.split()) > max_train for t in test_inputs)
    return {
        "max_train_len": max_train,
        "max_test_len": max((len(t.split()) for t in test_inputs), default=0),
        "test_exceeding_train_frac": (n_longer / n_test) if n_test else 0.0,
    }


def check_class_balance(labels: Sequence[str], max_imbalance: float = 0.05) -> dict[str, object]:
    """Return per-class fractions and whether every class sits within ``max_imbalance`` of uniform."""
    counts = Counter(labels)
    total = sum(counts.values())
    if not total:
        return {"n": 0, "shares": {}, "balanced": False}
    shares = {k: v / total for k, v in sorted(counts.items())}
    target = 1.0 / len(shares)
    balanced = all(abs(s - target) <= max_imbalance for s in shares.values())
    return {"n": total, "shares": shares, "balanced": balanced}
