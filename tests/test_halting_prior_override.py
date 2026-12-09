"""The halting prior follows the effective loop count when num_loops overrides a reasoning mode.

Run with: python -m pytest tests/test_halting_prior_override.py -q
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inky import InkyConfig, InkyModel  # noqa: E402

OPEN, SEP, CLOSE = 508, 509, 510


def tiny_config(**overrides) -> InkyConfig:
    kwargs = dict(
        vocab_size=512, scratch_open_id=OPEN, scratch_sep_id=SEP, scratch_close_id=CLOSE,
        hidden_size=64, num_attention_heads=4, qk_nope_head_dim=12, qk_rope_head_dim=4, v_head_dim=16,
        q_lora_rank=32, kv_lora_rank=24, intermediate_size=96, num_routed_experts=4, num_active_routed=2,
        ssm_state_dim=16, max_recurrent_loops=4, min_recurrent_loops=2, loop_dropout_prob=0.0,
        max_position_embeddings=256, arlo_dim=16, arlo_pointer_rank=8, arlo_slots=4,
        eos_token_id=1, pad_token_id=1,
    )
    kwargs.update(overrides)
    return InkyConfig(**kwargs)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = InkyModel(tiny_config())
    m.eval()
    return m


def record_prior_steps(model, monkeypatch):
    """Capture the prior_steps every halting call receives."""
    seen = []
    original = model.halting.forward

    def spy(*args, **kwargs):
        seen.append(kwargs.get("prior_steps"))
        return original(*args, **kwargs)

    monkeypatch.setattr(model.halting, "forward", spy)
    return seen


def test_num_loops_overrides_mode_prior(model, monkeypatch):
    seen = record_prior_steps(model, monkeypatch)
    ids = torch.randint(0, 500, (1, 6))
    out = model(ids, num_loops=3, reasoning_mode="low")          # mode says 2, num_loops says 3
    assert out.mean_loops is not None
    assert seen and all(p == 3.0 for p in seen)


def test_mode_prior_kept_when_num_loops_unset(model, monkeypatch):
    seen = record_prior_steps(model, monkeypatch)
    ids = torch.randint(0, 500, (1, 6))
    model(ids, reasoning_mode="high")                             # mode alone: 5 loops, prior 5
    assert seen and all(p == 5.0 for p in seen)


def test_no_mode_leaves_prior_unset(model, monkeypatch):
    seen = record_prior_steps(model, monkeypatch)
    ids = torch.randint(0, 500, (1, 6))
    model(ids, num_loops=3)
    assert seen and all(p is None for p in seen)


def test_early_exit_prior_follows_num_loops(model, monkeypatch):
    seen = record_prior_steps(model, monkeypatch)
    ids = torch.randint(0, 500, (1, 6))
    model.forward_early_exit(ids, num_loops=3, reasoning_mode="low")
    assert seen and all(p == 3.0 for p in seen)
