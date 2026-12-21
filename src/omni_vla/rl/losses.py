"""Policy-gradient objectives for flow-matching policies: PPO, GRPO and Flow-GSPO.

A stochastic flow-matching policy (see `flow_sde.py`) produces an action block A by K Gaussian
denoising transitions, so log pi(A|s) = sum_k log p(A^{k+1} | A^k, s). Everything here works on
per-transition log-probabilities with shape [B, K], each summed over the action elements that the
transition scores (`counts`, shape [B] or [B, K]).

The three objectives differ in the unit the importance ratio is computed on:

* PPO / GRPO ("token level"): one ratio per denoising transition, using the per-element mean
  log-probability of that transition (as in Flow-GRPO). PPO uses GAE advantages from a critic;
  GRPO uses group-normalised advantages.
* Flow-GSPO ("block level", OmniVLA-RL Eq. 15): one ratio per action block, the geometric mean
  of the likelihood ratio over all scored elements of all K transitions,
      s_i = exp( (log pi_theta(A_i|s) - log pi_old(A_i|s)) / |A_i| ),
  with group-normalised advantages (Eq. 16) and the clipped objective of Eq. 17.
"""

import dataclasses

import torch
from torch import Tensor


@dataclasses.dataclass
class PolicyLossOutput:
    loss: Tensor
    policy_loss: Tensor
    kl: Tensor
    clip_fraction: Tensor
    ratio_mean: Tensor


def group_normalized_advantages(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """OmniVLA-RL Eq. 16: (R_i - mean_j R_j) / std_j R_j, per group.

    Args:
        rewards: [num_groups, G] block returns R_total of the G candidates sampled from the same state.
    Returns:
        [num_groups, G] advantages. Groups whose rewards are all equal get zero advantage.
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)


def discounted_block_return(rewards: Tensor, gamma: float) -> Tensor:
    """R_total = sum_h gamma^h r_h over the last dimension (OmniVLA-RL, below Eq. 16)."""
    discounts = gamma ** torch.arange(rewards.shape[-1], dtype=rewards.dtype, device=rewards.device)
    return (rewards * discounts).sum(dim=-1)


def compute_gae(
    rewards: Tensor, values: Tensor, dones: Tensor, last_value: Tensor, gamma: float, lam: float
) -> tuple[Tensor, Tensor]:
    """Generalised advantage estimation over one trajectory of decision steps.

    Args:
        rewards: [T] reward of each decision step (the discounted return of the executed block).
        values: [T] critic values V(s_t).
        dones: [T] 1.0 where the episode terminated (success) after step t, else 0.0.
        last_value: scalar V(s_T) used to bootstrap a truncated trajectory (ignored if dones[-1] == 1).
        gamma: discount between consecutive decision steps.
        lam: GAE lambda.
    Returns:
        (advantages [T], returns [T]).
    """
    advantages = torch.zeros_like(rewards)
    next_value = last_value
    gae = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(rewards.shape[0])):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages, advantages + values


def _kl_k3(log_ratio: Tensor) -> Tensor:
    """Non-negative KL estimate between pi_old and pi_theta from samples of pi_old (Schulman's k3).

    With r = pi_theta / pi_old: KL(pi_old || pi_theta) ~= (r - 1) - log r.
    OmniVLA-RL Eq. 18 writes the penalty as E[log(pi_theta / pi_old)]; minimising that literally
    would push down the likelihood of sampled actions, so we use the standard non-negative estimator.
    """
    return torch.expm1(log_ratio) - log_ratio


def _clipped_surrogate(log_ratio: Tensor, advantages: Tensor, clip_eps: float) -> tuple[Tensor, Tensor, Tensor]:
    # Clamp the log-ratio before exponentiating so a single bad sample cannot produce inf/nan.
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
    surrogate = torch.minimum(unclipped, clipped)
    clip_fraction = ((ratio - 1.0).abs() > clip_eps).float()
    return surrogate, ratio, clip_fraction


def _per_element(logp_steps: Tensor, counts: Tensor) -> Tensor:
    counts = counts.to(logp_steps.dtype)
    if counts.ndim == 1:
        counts = counts[:, None]
    return logp_steps / counts


def token_level_policy_loss(
    logp_new: Tensor,
    logp_old: Tensor,
    counts: Tensor,
    advantages: Tensor,
    *,
    clip_eps: float,
    kl_coef: float,
) -> PolicyLossOutput:
    """PPO / GRPO clipped objective with one importance ratio per denoising transition.

    Args:
        logp_new: [B, K] log-probabilities under the current policy (with gradients).
        logp_old: [B, K] log-probabilities under the rollout policy.
        counts: [B] or [B, K] number of action elements summed in each entry.
        advantages: [B] advantage of each action block, shared by its K transitions.
    """
    log_ratio = _per_element(logp_new, counts) - _per_element(logp_old, counts)
    surrogate, ratio, clip_fraction = _clipped_surrogate(log_ratio, advantages[:, None], clip_eps)
    policy_loss = -surrogate.mean()
    kl = _kl_k3(log_ratio).mean()
    return PolicyLossOutput(
        loss=policy_loss + kl_coef * kl,
        policy_loss=policy_loss,
        kl=kl,
        clip_fraction=clip_fraction.mean(),
        ratio_mean=ratio.mean(),
    )


def gspo_policy_loss(
    logp_new: Tensor,
    logp_old: Tensor,
    counts: Tensor,
    advantages: Tensor,
    *,
    clip_eps: float,
    kl_coef: float,
) -> PolicyLossOutput:
    """Flow-GSPO objective (OmniVLA-RL Eqs. 15-17): one length-normalised ratio per action block.

    Args:
        logp_new: [B, K] per-transition log-probabilities under the current policy (with gradients).
        logp_old: [B, K] per-transition log-probabilities under the rollout policy.
        counts: [B] or [B, K] number of action elements summed in each entry; |A| is their sum over K.
        advantages: [B] group-normalised advantages.
    """
    counts = counts.to(logp_new.dtype)
    block_length = counts.sum(dim=-1) if counts.ndim == 2 else counts * logp_new.shape[-1]
    log_ratio = (logp_new.sum(dim=-1) - logp_old.sum(dim=-1)) / block_length
    surrogate, ratio, clip_fraction = _clipped_surrogate(log_ratio, advantages, clip_eps)
    policy_loss = -surrogate.mean()
    kl = _kl_k3(log_ratio).mean()
    return PolicyLossOutput(
        loss=policy_loss + kl_coef * kl,
        policy_loss=policy_loss,
        kl=kl,
        clip_fraction=clip_fraction.mean(),
        ratio_mean=ratio.mean(),
    )


def value_loss(values: Tensor, old_values: Tensor, returns: Tensor, clip_range: float | None) -> Tensor:
    """PPO critic loss, optionally with value clipping around the rollout-time values."""
    unclipped = (values - returns) ** 2
    if clip_range is None:
        return 0.5 * unclipped.mean()
    clipped_values = old_values + (values - old_values).clamp(-clip_range, clip_range)
    clipped = (clipped_values - returns) ** 2
    return 0.5 * torch.maximum(unclipped, clipped).mean()
