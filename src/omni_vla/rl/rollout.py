"""Rollout collection for online RL of OmniVLA in LIBERO.

Two collectors:

* `collect_group_rollouts` (GRPO, Flow-GSPO): at every decision state of an episode, sample G candidate
  action blocks, execute each from the same simulator state, and normalise their block returns within
  the group (OmniVLA-RL Eq. 16). The episode then continues from the end state of one candidate.
* `collect_trajectory_rollouts` (PPO): run `num_envs` episodes in lock-step with one block per decision
  and compute GAE advantages from the critic.
"""

from collections.abc import Callable, Sequence
import dataclasses
import logging

import jax
import numpy as np
import torch

from omni_vla.models import model as _model
from omni_vla.rl import losses as _losses
from omni_vla.rl.flow_sde import FlowSDEPolicy
from omni_vla.rl.libero_env import LiberoTaskEnv

Transform = Callable[[dict], dict]


@dataclasses.dataclass
class Transition:
    # Model inputs after the policy input transforms (unbatched numpy).
    inputs: dict
    # Denoising chain [K + 1, H, D] (float32).
    chain: np.ndarray
    # Rollout-policy per-transition log-probabilities [K].
    old_log_probs: np.ndarray
    advantage: float = 0.0
    # PPO only.
    old_value: float = 0.0
    ret: float = 0.0


@dataclasses.dataclass
class RolloutStats:
    episodes: int = 0
    successes: int = 0
    decisions: int = 0
    env_steps: int = 0
    skipped_groups: int = 0
    mean_block_reward: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.successes / max(self.episodes, 1)


def collate_observation(inputs: Sequence[dict], device: torch.device | str) -> _model.Observation:
    """Batch transformed inputs and convert them to a PyTorch `Observation` (as `Policy.infer` does)."""
    batched = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *inputs)
    tensors = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(device), batched)
    return _model.Observation.from_dict(tensors)


def to_env_actions(inputs: dict, actions: np.ndarray, output_transform: Transform) -> np.ndarray:
    """Model-space action chunk [H, D] -> environment actions, using the policy output transforms."""
    return np.asarray(output_transform({"state": inputs["state"], "actions": actions})["actions"])


def collect_group_rollouts(
    policy: FlowSDEPolicy,
    envs: Sequence[LiberoTaskEnv],
    input_transform: Transform,
    output_transform: Transform,
    *,
    num_episodes: int,
    group_size: int,
    exec_horizon: int,
    device: torch.device | str,
    rng: np.random.Generator,
    filter_zero_std_groups: bool = True,
    continue_with: str = "random",
) -> tuple[list[Transition], RolloutStats]:
    if continue_with not in ("random", "best"):
        raise ValueError(f"continue_with must be 'random' or 'best', got {continue_with!r}")
    stats = RolloutStats()
    transitions: list[Transition] = []
    block_rewards: list[float] = []

    for _ in range(num_episodes):
        env = envs[int(rng.integers(len(envs)))]
        env.reset(rng=rng)
        success = False
        while not env.done:
            start = env.snapshot()
            inputs = input_transform(env.policy_input())
            sample = policy.sample(collate_observation([inputs] * group_size, device))
            chains = sample.chain.cpu().numpy()
            log_probs = sample.log_probs.cpu().numpy()

            rewards, end_states, results = [], [], []
            for g in range(group_size):
                env.restore(start)
                actions = to_env_actions(inputs, chains[g, -1], output_transform)[:exec_horizon]
                result = env.step_block(actions)
                stats.env_steps += result.steps
                rewards.append(result.reward)
                results.append(result)
                end_states.append(env.snapshot())
            block_rewards.extend(rewards)
            stats.decisions += 1

            reward_t = torch.tensor(rewards, dtype=torch.float32)
            if filter_zero_std_groups and float(reward_t.std(unbiased=False)) < 1e-8:
                stats.skipped_groups += 1
            else:
                advantages = _losses.group_normalized_advantages(reward_t[None])[0].numpy()
                transitions.extend(
                    Transition(
                        inputs=inputs,
                        chain=chains[g].astype(np.float32),
                        old_log_probs=log_probs[g].astype(np.float32),
                        advantage=float(advantages[g]),
                    )
                    for g in range(group_size)
                )

            chosen = int(np.argmax(rewards)) if continue_with == "best" else int(rng.integers(group_size))
            env.restore(end_states[chosen])
            success = results[chosen].success
        stats.episodes += 1
        stats.successes += int(success)

    stats.mean_block_reward = float(np.mean(block_rewards)) if block_rewards else 0.0
    return transitions, stats


def collect_trajectory_rollouts(
    policy: FlowSDEPolicy,
    envs: Sequence[LiberoTaskEnv],
    input_transform: Transform,
    output_transform: Transform,
    *,
    num_episodes: int,
    exec_horizon: int,
    device: torch.device | str,
    rng: np.random.Generator,
    gamma: float,
    gae_lambda: float,
) -> tuple[list[Transition], RolloutStats]:
    """PPO rollouts: `len(envs)` episodes in lock-step per round until `num_episodes` are collected.

    `gamma` is the discount between consecutive decisions (blocks); rewards inside a block are already
    discounted by the environment's RewardConfig.gamma.
    """
    stats = RolloutStats()
    transitions: list[Transition] = []
    block_rewards: list[float] = []

    while stats.episodes < num_episodes:
        round_envs = list(envs[: min(len(envs), num_episodes - stats.episodes)])
        for env in round_envs:
            env.reset(rng=rng)
        trajectories: list[list[tuple[Transition, float, float]]] = [[] for _ in round_envs]
        successes = [False] * len(round_envs)

        while not all(env.done for env in round_envs):
            active = [i for i, env in enumerate(round_envs) if not env.done]
            inputs = [input_transform(round_envs[i].policy_input()) for i in active]
            sample = policy.sample(collate_observation(inputs, device))
            chains = sample.chain.cpu().numpy()
            log_probs = sample.log_probs.cpu().numpy()
            values = sample.values.cpu().numpy()
            for j, i in enumerate(active):
                actions = to_env_actions(inputs[j], chains[j, -1], output_transform)[:exec_horizon]
                result = round_envs[i].step_block(actions)
                stats.env_steps += result.steps
                stats.decisions += 1
                block_rewards.append(result.reward)
                successes[i] = successes[i] or result.success
                transition = Transition(
                    inputs=inputs[j],
                    chain=chains[j].astype(np.float32),
                    old_log_probs=log_probs[j].astype(np.float32),
                    old_value=float(values[j]),
                )
                trajectories[i].append((transition, result.reward, float(result.success)))

        # Bootstrap truncated (unsuccessful) episodes with the value of their final state.
        truncated = [i for i in range(len(round_envs)) if not successes[i]]
        last_values = np.zeros(len(round_envs), dtype=np.float32)
        if truncated and policy.value_head is not None:
            final_inputs = [input_transform(round_envs[i].policy_input()) for i in truncated]
            last_values[truncated] = policy.value(collate_observation(final_inputs, device)).cpu().numpy()

        for i, trajectory in enumerate(trajectories):
            rewards = torch.tensor([r for _, r, _ in trajectory], dtype=torch.float32)
            dones = torch.tensor([d for _, _, d in trajectory], dtype=torch.float32)
            values = torch.tensor([t.old_value for t, _, _ in trajectory], dtype=torch.float32)
            advantages, returns = _losses.compute_gae(
                rewards, values, dones, torch.tensor(float(last_values[i])), gamma, gae_lambda
            )
            for (transition, _, _), adv, ret in zip(trajectory, advantages.tolist(), returns.tolist(), strict=True):
                transition.advantage = adv
                transition.ret = ret
                transitions.append(transition)
            stats.episodes += 1
            stats.successes += int(successes[i])

    stats.mean_block_reward = float(np.mean(block_rewards)) if block_rewards else 0.0
    return transitions, stats


@torch.no_grad()
def evaluate(
    policy: FlowSDEPolicy,
    envs: Sequence[LiberoTaskEnv],
    input_transform: Transform,
    output_transform: Transform,
    *,
    episodes_per_env: int,
    exec_horizon: int,
    device: torch.device | str,
    rng: np.random.Generator,
) -> float:
    """Success rate with the deterministic (ODE) sampler."""
    successes, episodes = 0, 0
    for env in envs:
        for _ in range(episodes_per_env):
            env.reset(rng=rng)
            success = False
            while not env.done:
                inputs = input_transform(env.policy_input())
                sample = policy.sample(collate_observation([inputs], device), deterministic=True)
                actions = to_env_actions(inputs, sample.chain[0, -1].cpu().numpy(), output_transform)
                success = env.step_block(actions[:exec_horizon]).success
            successes += int(success)
            episodes += 1
    rate = successes / max(episodes, 1)
    logging.info(f"Eval: {successes}/{episodes} successes ({100 * rate:.1f}%)")
    return rate
