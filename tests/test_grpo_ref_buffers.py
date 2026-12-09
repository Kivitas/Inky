"""ref_mode="params" must snapshot and swap MoE buffers (balance_bias) too, so it matches ref_mode="copy"."""

import torch

from inky import ContinualGRPOTrainer, InkyModel
from inky.grpo import REASONING_MODES
from test_ultra_jepa_pkm_grpo import _tiny_ultra_config


def _moe_model():
    cfg = _tiny_ultra_config(num_recurrent_layers=1, ssm_mixer_layers=(), enable_jepa=False, enable_memory_bank=False)
    torch.manual_seed(0)
    return InkyModel(cfg)


def _balance_biases(model):
    return [m.balance_bias.detach().clone() for m in model.modules() if hasattr(m, "balance_bias")]


def test_params_ref_matches_copy_after_moe_buffer_changes():
    m = _moe_model()
    assert _balance_biases(m), "tiny model must contain MoE balance_bias buffers"
    kw = dict(lr=3e-3, grpo_epochs=1, ref_ema_decay=None)
    tr_copy = ContinualGRPOTrainer(m, ref_mode="copy", **kw)  # reference = initial policy
    tr_params = ContinualGRPOTrainer(m, ref_mode="params", **kw)  # reference = initial policy
    prompt = torch.tensor([[5, 12]])
    cands = [[10, 20, 30], [90, 91, 92]]
    for _ in range(4):
        tr_params.step_on_group(prompt, cands, explicit_rewards=[1.0, -1.0], reasoning_mode="low")

    # The live balance biases must have moved away from the initial reference values.
    assert any(float(b.abs().max()) > 0 for b in _balance_biases(m))

    batch_ids, resp_mask, _ = tr_copy._collate_group(prompt[0], cands)
    attn = torch.ones_like(batch_ids, dtype=torch.bool)
    attn[:, prompt.shape[1] :] = resp_mask.bool()
    # same deterministic loop count step_on_group uses for reasoning_mode="low"
    args = (batch_ids, attn, REASONING_MODES["low"], "low", None, prompt.shape[1], resp_mask)

    before = {n: b.detach().clone() for n, b in m.named_buffers()}
    lp_copy = tr_copy._ref_log_probs(*args)
    lp_params = tr_params._ref_log_probs(*args)
    assert all(torch.equal(before[n], b) for n, b in m.named_buffers()), "live buffers not restored exactly"

    seq_copy = lp_copy.sum(dim=-1)
    seq_params = lp_params.sum(dim=-1)
    assert seq_copy.shape == (len(cands),)
    assert torch.allclose(seq_params, seq_copy, atol=1e-5, rtol=0), (seq_params, seq_copy)
