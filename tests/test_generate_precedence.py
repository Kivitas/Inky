"""Precedence of generate() sampling arguments over the style profile.

An explicit argument must win over the ``style_mode`` profile even when its value equals the old
signature default (0.8, 50, 0.95, 1.1, 4). The parameters default to None, so None means "not given".

Run with: python -B -m pytest tests/test_generate_precedence.py -q -p no:cacheprovider
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inky import InkyConfig, InkyModel, generation  # noqa: E402
from inky.style import STYLE_PROFILES  # noqa: E402

# The formal profile differs from the old defaults on every sampling key we check.
FORMAL = STYLE_PROFILES["formal"]
assert FORMAL["temperature"] != 0.8 and FORMAL["top_k"] != 50 and FORMAL["top_p"] != 0.95
assert FORMAL["no_repeat_ngram_size"] != 4 or FORMAL["repetition_penalty"] != 1.1


def tiny_model() -> InkyModel:
    cfg = InkyConfig(
        highway_gain_init=0.1, vocab_size=512, hidden_size=64, num_attention_heads=4,
        qk_nope_head_dim=12, qk_rope_head_dim=4, v_head_dim=16, q_lora_rank=32, kv_lora_rank=24,
        intermediate_size=96, num_routed_experts=4, num_active_routed=2, ssm_state_dim=16,
        max_recurrent_loops=4, min_recurrent_loops=2, loop_dropout_prob=0.0,
        max_position_embeddings=256, eos_token_id=1, pad_token_id=1,
    )
    torch.manual_seed(0)
    return InkyModel(cfg).eval()


@pytest.fixture
def spies(monkeypatch):
    """Record the sampling values generate() actually uses."""
    seen = {"sample": [], "ngram": []}
    real_sample = generation._sample
    real_ngram = generation._make_ngram_index

    def sample_spy(logits, temperature, top_k, top_p, *rest):
        seen["sample"].append((temperature, top_k, top_p))
        return real_sample(logits, temperature, top_k, top_p, *rest)

    def ngram_spy(n, *args, **kwargs):
        seen["ngram"].append(n)
        return real_ngram(n, *args, **kwargs)

    monkeypatch.setattr(generation, "_sample", sample_spy)
    monkeypatch.setattr(generation, "_make_ngram_index", ngram_spy)
    return seen


PROMPT = torch.tensor([[3, 4, 5]])


def run(model, **kwargs):
    return model.generate(PROMPT, max_new_tokens=2, do_sample=True, **kwargs)


def test_explicit_default_valued_args_beat_profile(spies):
    model = tiny_model()
    run(model, style_mode="formal", temperature=0.8, top_k=50, top_p=0.95, no_repeat_ngram_size=4)
    assert spies["sample"], "sampler was not called"
    for temperature, top_k, top_p in spies["sample"]:
        assert temperature == 0.8
        assert top_k == 50
        assert top_p == 0.95
    assert spies["ngram"] and all(n == 4 for n in spies["ngram"])


def test_unset_args_take_profile_values(spies):
    run(tiny_model(), style_mode="formal")
    temperature, top_k, top_p = spies["sample"][0]
    assert (temperature, top_k, top_p) == (FORMAL["temperature"], FORMAL["top_k"], FORMAL["top_p"])
    assert spies["ngram"][0] == FORMAL["no_repeat_ngram_size"]


def test_explicit_non_default_arg_beats_profile(spies):
    run(tiny_model(), style_mode="formal", temperature=0.3)
    assert spies["sample"][0][0] == 0.3


def test_no_profile_uses_builtin_defaults(spies):
    run(tiny_model())
    temperature, top_k, top_p = spies["sample"][0]
    assert (temperature, top_k, top_p) == (0.8, 50, 0.95)
    assert spies["ngram"][0] == 4


def test_style_overrides_apply_when_arg_not_given(spies):
    run(tiny_model(), style_mode="formal", style_overrides={"temperature": 0.5})
    assert spies["sample"][0][0] == 0.5


def test_explicit_arg_beats_style_overrides(spies):
    run(tiny_model(), style_mode="formal", temperature=0.8, style_overrides={"temperature": 0.5})
    assert spies["sample"][0][0] == 0.8


def test_validation_still_applies_to_explicit_values():
    model = tiny_model()
    with pytest.raises(ValueError, match="top_p"):
        run(model, top_p=0.0)
    with pytest.raises(ValueError, match="no_repeat_ngram_size=1"):
        run(model, no_repeat_ngram_size=1)
    with pytest.raises(ValueError, match="temperature"):
        run(model, temperature=-1.0)
