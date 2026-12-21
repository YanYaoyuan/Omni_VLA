"""Stochastic (SDE) sampling and exact log-likelihoods for the OmniVLA flow-matching action expert.

OmniVLA-RL (Sec. 4) turns the deterministic Euler sampler into a stochastic one so that an action
block has a tractable likelihood. In the paper's convention tau goes from 0 (noise) to 1 (actions):

    A^{tau+delta} = A^tau + [v + (sigma_tau^2 / 2) (A^tau + (1 - tau) v)] delta + sigma_tau sqrt(delta) eps   (Eq. 11)
    sigma_tau = sigma_max (1 - tau),   delta = 1 / K

so each transition is Gaussian with mean mu_tau (Eq. 12) and covariance sigma_tau^2 delta I (Eq. 13), and
log pi(A | s) = sum_tau log N(A^{tau+delta} | mu_tau, sigma_tau^2 delta I) (Eq. 14).

The model itself uses the openpi convention: t = 1 is noise, t = 0 is the action chunk,
x_t = t * noise + (1 - t) * actions and it predicts u = noise - actions. Hence A^tau = x_{1 - tau}
and the paper's velocity is v = -u. With sigma_max = 0 the sampler is exactly `OmniVLA.sample_actions`.
"""

import dataclasses
import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch import nn

if TYPE_CHECKING:
    from omni_vla.models_pytorch.omni_vla import InferenceContext
    from omni_vla.models_pytorch.omni_vla import OmniVLA


@dataclasses.dataclass(frozen=True)
class SDEConfig:
    # Number of denoising steps K (delta = 1 / K).
    num_steps: int = 10
    # sigma_tau = sigma_max * (1 - tau).
    sigma_max: float = 0.1
    # Only the first `scored_horizon` actions of a chunk and the first `scored_action_dim` dimensions enter the
    # log-likelihood: those are the actions that are executed in the environment. The remaining (unexecuted or
    # padding) entries are still sampled, but do not influence the reward, so scoring them only adds noise.
    scored_horizon: int = 16
    scored_action_dim: int = 7


@dataclasses.dataclass
class SDESample:
    # Denoising chain [B, K + 1, H, D]; chain[:, 0] is the initial noise, chain[:, -1] the action chunk.
    chain: Tensor
    # Per-transition log-probabilities [B, K], summed over the scored elements.
    log_probs: Tensor
    # Critic values [B] (zeros if the policy has no value head).
    values: Tensor


def _gaussian_log_prob(x: Tensor, mean: Tensor, std: float) -> Tensor:
    return -0.5 * ((x - mean) / std) ** 2 - math.log(std) - 0.5 * math.log(2 * math.pi)


class ValueHead(nn.Module):
    """Critic for PPO: an MLP on the masked mean of the reasoning (prefix) and spatial (middle) hidden states."""

    def __init__(self, prefix_dim: int, middle_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(prefix_dim + middle_dim),
            nn.Linear(prefix_dim + middle_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _masked_mean(hidden: Tensor, mask: Tensor) -> Tensor:
        mask = mask.to(torch.float32)[..., None]
        return (hidden.to(torch.float32) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

    def forward(self, context: "InferenceContext", *, detach_features: bool = True) -> Tensor:
        prefix_out = context.prefix_out[0] if isinstance(context.prefix_out, (tuple, list)) else context.prefix_out
        middle_out = context.middle_out[0] if isinstance(context.middle_out, (tuple, list)) else context.middle_out
        features = torch.cat(
            [
                self._masked_mean(prefix_out, context.prefix_pad_masks),
                self._masked_mean(middle_out, context.middle_pad_masks),
            ],
            dim=-1,
        )
        if detach_features:
            features = features.detach()
        return self.net(features).squeeze(-1)


class FlowSDEPolicy(nn.Module):
    """Wraps an OmniVLA model as a stochastic policy with exact per-transition log-probabilities."""

    def __init__(
        self,
        model: "OmniVLA",
        sde: SDEConfig,
        *,
        use_value_head: bool = False,
        detach_value_features: bool = True,
    ):
        super().__init__()
        if sde.scored_horizon > model.action_horizon:
            raise ValueError(
                f"scored_horizon={sde.scored_horizon} exceeds the model action horizon {model.action_horizon}"
            )
        self.model = model
        self.sde = sde
        self.detach_value_features = detach_value_features
        self.value_head = None
        if use_value_head:
            prefix_dim = model.reasoning_spatial_expert.reasoning_expert.config.text_config.hidden_size
            middle_dim = model.reasoning_spatial_expert.spatial_expert.config.hidden_size
            self.value_head = ValueHead(prefix_dim, middle_dim)

    # ------------------------------------------------------------------
    # SDE coefficients (paper convention)
    # ------------------------------------------------------------------
    def _step_params(self, k: int, sigma_max: float) -> tuple[float, float, float]:
        delta = 1.0 / self.sde.num_steps
        tau = k * delta
        sigma = sigma_max * (1.0 - tau)
        return tau, delta, sigma

    def _transition_mean(
        self, context: "InferenceContext", x: Tensor, k: int, sigma_max: float
    ) -> tuple[Tensor, float]:
        """Mean mu_tau (Eq. 12) and standard deviation sigma_tau sqrt(delta) of transition k."""
        tau, delta, sigma = self._step_params(k, sigma_max)
        bsize = x.shape[0]
        t = torch.full((bsize,), 1.0 - tau, dtype=torch.float32, device=x.device)
        v = -self.model.predict_velocity(context, x, t).to(torch.float32)
        mean = x + (v + 0.5 * sigma**2 * (x + (1.0 - tau) * v)) * delta
        return mean, sigma * math.sqrt(delta)

    def _scored(self, x: Tensor) -> Tensor:
        return x[:, : self.sde.scored_horizon, : self.sde.scored_action_dim]

    def scored_count(self) -> int:
        """Number of action elements each transition's log-probability is summed over."""
        return self.sde.scored_horizon * self.sde.scored_action_dim

    def _values(self, context: "InferenceContext") -> Tensor:
        if self.value_head is None:
            return torch.zeros(context.state.shape[0], device=context.state.device)
        return self.value_head(context, detach_features=self.detach_value_features)

    # ------------------------------------------------------------------
    # Rollout and training entry points
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, observation, *, deterministic: bool = False) -> SDESample:
        """Sample action chunks with the SDE (or the deterministic Euler ODE if `deterministic`)."""
        context = self.model.encode_context(observation)
        bsize = context.state.shape[0]
        device = context.state.device
        shape = (bsize, self.model.action_horizon, self.model.action_dim)
        sigma_max = 0.0 if deterministic else self.sde.sigma_max

        x = torch.randn(shape, dtype=torch.float32, device=device)
        chain = [x]
        log_probs = []
        for k in range(self.sde.num_steps):
            mean, std = self._transition_mean(context, x, k, sigma_max)
            if std > 0:
                x = mean + std * torch.randn_like(mean)
                log_probs.append(_gaussian_log_prob(self._scored(x), self._scored(mean), std).sum(dim=(1, 2)))
            else:
                x = mean
                log_probs.append(torch.zeros(bsize, device=device))
            chain.append(x)
        return SDESample(
            chain=torch.stack(chain, dim=1),
            log_probs=torch.stack(log_probs, dim=1),
            values=self._values(context).to(torch.float32),
        )

    def log_prob(self, observation, chain: Tensor) -> tuple[Tensor, Tensor]:
        """Per-transition log-probabilities [B, K] of a stored chain, and values [B]. Differentiable.

        All K transitions share one encoded context, so the prefix and spatial tokens are encoded once.
        """
        context = self.model.encode_context(observation)
        log_probs = []
        for k in range(self.sde.num_steps):
            mean, std = self._transition_mean(context, chain[:, k], k, self.sde.sigma_max)
            log_probs.append(_gaussian_log_prob(self._scored(chain[:, k + 1]), self._scored(mean), std).sum(dim=(1, 2)))
        return torch.stack(log_probs, dim=1), self._values(context).to(torch.float32)

    @torch.no_grad()
    def value(self, observation) -> Tensor:
        return self._values(self.model.encode_context(observation)).to(torch.float32)
