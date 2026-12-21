import math
import types

import pytest
import torch

from omni_vla.rl import losses
from omni_vla.rl.flow_sde import FlowSDEPolicy
from omni_vla.rl.flow_sde import SDEConfig


def test_group_normalized_advantages():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    adv = losses.group_normalized_advantages(rewards)
    torch.testing.assert_close(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(adv[1], torch.zeros(4))


def test_discounted_block_return():
    r = torch.tensor([1.0, 1.0, 1.0])
    assert losses.discounted_block_return(r, 0.5).item() == pytest.approx(1.75)


def test_gae_matches_manual():
    rewards = torch.tensor([0.0, 0.0, 1.0])
    values = torch.tensor([0.5, 0.6, 0.7])
    dones = torch.tensor([0.0, 0.0, 1.0])
    adv, ret = losses.compute_gae(rewards, values, dones, torch.tensor(9.0), gamma=0.9, lam=1.0)
    # lambda = 1 -> advantage = discounted return - value; terminal step ignores last_value.
    expected_returns = torch.tensor([0.81, 0.9, 1.0])
    torch.testing.assert_close(ret, expected_returns)
    torch.testing.assert_close(adv, expected_returns - values)


def test_gae_bootstraps_truncated_trajectory():
    _, ret = losses.compute_gae(
        torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor(2.0), gamma=0.5, lam=0.95
    )
    assert ret.item() == pytest.approx(1.0)


@pytest.mark.parametrize("loss_fn", [losses.gspo_policy_loss, losses.token_level_policy_loss])
def test_policy_losses_at_ratio_one(loss_fn):
    logp = torch.randn(4, 10)
    counts = torch.full((4,), 112.0)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    out = loss_fn(logp.clone().requires_grad_(), logp, counts, adv, clip_eps=0.2, kl_coef=0.01)
    assert out.ratio_mean.item() == pytest.approx(1.0)
    assert out.kl.item() == pytest.approx(0.0, abs=1e-7)
    assert out.clip_fraction.item() == 0.0
    assert out.policy_loss.item() == pytest.approx(-adv.mean().item(), abs=1e-6)


def test_gspo_uses_length_normalized_block_ratio():
    counts = torch.tensor([2.0])
    old = torch.zeros(1, 3)
    new = torch.tensor([[0.3, 0.3, 0.0]], requires_grad=True)
    adv = torch.tensor([1.0])
    out = losses.gspo_policy_loss(new, old, counts, adv, clip_eps=10.0, kl_coef=0.0)
    # |A| = 3 transitions * 2 elements = 6 -> s = exp(0.6 / 6)
    assert out.ratio_mean.item() == pytest.approx(math.exp(0.1), rel=1e-6)
    out.loss.backward()
    # d(-s * A)/d new_k = -s / |A| for every k
    torch.testing.assert_close(new.grad, torch.full((1, 3), -math.exp(0.1) / 6))


def test_clipping_blocks_gradient_outside_trust_region():
    old = torch.zeros(1, 1)
    new = torch.tensor([[1.0]], requires_grad=True)  # ratio e > 1.2
    out = losses.token_level_policy_loss(new, old, torch.tensor([1.0]), torch.tensor([1.0]), clip_eps=0.2, kl_coef=0.0)
    out.loss.backward()
    assert new.grad.abs().item() == 0.0
    assert out.clip_fraction.item() == 1.0


def test_value_loss_clipping():
    v = torch.tensor([2.0])
    loss = losses.value_loss(v, torch.tensor([0.0]), torch.tensor([0.0]), clip_range=0.5)
    assert loss.item() == pytest.approx(2.0)  # max(4, 0.25) / 2


# ----------------------------------------------------------------------------------------------
# Stochastic flow sampler, with a tiny stand-in for OmniVLA (no transformer needed).
# ----------------------------------------------------------------------------------------------


class _FakeOmniVLA(torch.nn.Module):
    action_horizon = 6
    action_dim = 4

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.7))

    def encode_context(self, observation):
        return types.SimpleNamespace(state=observation)

    def predict_velocity(self, context, x_t, timestep):
        # u = noise - actions for target actions = state (broadcast): u = (x_t - target) / t
        target = context.state[:, None, None]
        return self.w * (x_t - target) / timestep[:, None, None].clamp_min(1e-3)


def _make_policy(sigma_max=0.1):
    sde = SDEConfig(num_steps=5, sigma_max=sigma_max, scored_horizon=4, scored_action_dim=3)
    return FlowSDEPolicy(_FakeOmniVLA(), sde)


def test_deterministic_sampler_is_euler_ode():
    policy = _make_policy()
    torch.manual_seed(0)
    obs = torch.tensor([0.5, -1.0])
    sample = policy.sample(obs, deterministic=True)
    x = sample.chain[:, 0]
    for k in range(5):
        t = torch.full((2,), 1.0 - k / 5)
        x = x - 0.2 * policy.model.predict_velocity(policy.model.encode_context(obs), x, t)
    torch.testing.assert_close(sample.chain[:, -1], x)
    torch.testing.assert_close(sample.log_probs, torch.zeros(2, 5))


def test_log_prob_matches_sampling_and_has_gradient():
    policy = _make_policy()
    torch.manual_seed(0)
    obs = torch.tensor([0.5, -1.0, 2.0])
    sample = policy.sample(obs)
    assert sample.chain.shape == (3, 6, 6, 4)
    log_probs, _ = policy.log_prob(obs, sample.chain)
    torch.testing.assert_close(log_probs, sample.log_probs)
    log_probs.sum().backward()
    assert policy.model.w.grad is not None
    assert policy.model.w.grad.abs().item() > 0
    assert policy.scored_count() == 12
