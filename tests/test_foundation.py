"""Unit tests for v0 foundation utilities (RoPE, AdamW decay exclusions, sanity checks, checkpoints)."""

from __future__ import annotations

import torch
from torch import nn

from reasoning_lab.models.rope import RoPE
from reasoning_lab.train.optim import make_adamw
from reasoning_lab.utils import (
    check_class_balance,
    check_length_coverage,
    check_no_input_overlap,
    check_no_oov_tokens,
    load_checkpoint,
    save_checkpoint,
    write_metadata,
)


def test_rope_preserves_norms_and_relative_dot_products():
    rope = RoPE(d_head=16, max_len=32)
    q = torch.randn(2, 4, 12, 16)
    k = torch.randn(2, 4, 12, 16)

    rq = rope(q, offset=0)
    rk = rope(k, offset=0)
    assert rq.shape == q.shape
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    # Shifting both q and k by the same offset must preserve all inner products (shift invariance)
    rq_s = rope(q, offset=19)
    rk_s = rope(k, offset=19)
    dots = torch.einsum("bhid,bhjd->bhij", rq, rk)
    dots_s = torch.einsum("bhid,bhjd->bhij", rq_s, rk_s)
    assert torch.allclose(dots, dots_s, atol=1e-4)


def test_rope_dtype_switch_does_not_grow_cache():
    rope = RoPE(d_head=16, max_len=64)
    x_fp32 = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    x_bf16 = x_fp32.to(torch.bfloat16)

    for _ in range(6):
        rope(x_bf16)
        rope(x_fp32)

    assert rope.cos.shape[0] == 64
    assert rope.sin.shape[0] == 64


def test_make_adamw_excludes_embeddings_norms_and_biases():
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(16, 8)
            self.ln = nn.LayerNorm(8)
            self.fc = nn.Linear(8, 4, bias=True)

    m = Tiny()
    opt = make_adamw(m, lr=1e-3, weight_decay=0.1, fused=False)
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    plain_ids = {id(p) for p in opt.param_groups[1]["params"]}

    assert id(m.fc.weight) in decay_ids
    assert id(m.tok.weight) in plain_ids
    assert id(m.ln.weight) in plain_ids
    assert id(m.ln.bias) in plain_ids
    assert id(m.fc.bias) in plain_ids


def test_split_sanity_checks_catch_oov_overlap_and_length():
    train = ["x 0 -> x 1", "x 1 -> x 2"]
    test_bad = ["x 0 -> x 1", "x 4 -> x 5 -> x 6"]
    assert check_no_oov_tokens(train, test_bad) == ["4", "5", "6"]
    assert check_no_input_overlap(train, test_bad) == 1
    cov = check_length_coverage(train, test_bad)
    assert cov["max_train_len"] == 5
    assert cov["test_exceeding_train_frac"] == 0.5
    bal = check_class_balance(["a", "a", "b", "b"])
    assert bal["balanced"] is True


def test_atomic_checkpoint_and_metadata_round_trip(tmp_path):
    m = nn.Linear(4, 2)
    opt = make_adamw(m, lr=1e-2, fused=False)
    x = torch.randn(3, 4)
    m(x).sum().backward()
    opt.step()

    ckpt_path = save_checkpoint(tmp_path / "last.pt", m, opt, step=42, metrics={"val_acc": 0.99})
    meta_path = write_metadata(tmp_path, config={"lr": 1e-2})
    assert ckpt_path.exists() and meta_path.exists()

    m2 = nn.Linear(4, 2)
    opt2 = make_adamw(m2, lr=1e-2, fused=False)
    state = load_checkpoint(ckpt_path, m2, opt2)
    assert state["step"] == 42
    assert torch.equal(m.weight, m2.weight)
    assert len(opt2.state) == len(opt.state)
