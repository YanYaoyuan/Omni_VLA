"""Online RL fine-tuning of OmniVLA in LIBERO with PPO, GRPO or Flow-GSPO (OmniVLA-RL, Stage III).

The policy starts from a supervised OmniVLA checkpoint (a directory with `model.safetensors` and `assets/`,
as written by scripts/train_omni.py). Action blocks are sampled with the stochastic flow-matching sampler of
`omni_vla.rl.flow_sde`, which gives exact log-likelihoods. Checkpoints are written in the same format, so they
can be served with scripts/serve_policy.py.

Examples:
  # Flow-GSPO (the paper's method)
  python scripts/train_rl.py --config omni_libero --checkpoint-dir ./checkpoints/omni_libero/run/100000 \\
      --algo gspo --exp-name gspo_spatial --task-suite libero_spatial
  # Baselines
  python scripts/train_rl.py ... --algo grpo
  python scripts/train_rl.py ... --algo ppo --num-envs 8

Defaults follow OmniVLA-RL Sec. 5.1 where the paper gives a value (G = 8, eps = 0.2, beta = 0.01,
sigma_max = 0.1, K = 10, H = 16, AdamW with lr 1e-5 and weight decay 0.01, 200 update steps, rollout buffer
refreshed every 10 steps). Values the paper does not state (batch sizes, PPO critic and GAE settings, reward
weights, ...) are our choices and are marked as such below.
"""

import dataclasses
import logging
import pathlib
import shutil
import time
from typing import Literal

import numpy as np
import safetensors.torch
import torch
import tyro

from omni_vla.models_pytorch.omni_config import OmniConfig
from omni_vla.policies import policy_config as _policy_config
from omni_vla.rl import losses as _losses
from omni_vla.rl import rollout as _rollout
from omni_vla.rl.flow_sde import FlowSDEPolicy
from omni_vla.rl.flow_sde import SDEConfig
from omni_vla.rl.libero_env import LiberoTaskEnv
from omni_vla.rl.libero_env import RewardConfig
from omni_vla.training import config as _config


@dataclasses.dataclass
class Args:
    # Training config the checkpoint was trained with (provides the model and the data transforms).
    config: str = "omni_libero"
    # Supervised checkpoint to start from (contains model.safetensors and assets/).
    checkpoint_dir: str = tyro.MISSING
    exp_name: str = tyro.MISSING
    output_dir: str = "./checkpoints/rl"

    algo: Literal["gspo", "grpo", "ppo"] = "gspo"

    # ---------------- Environment ----------------
    task_suite: str = "libero_spatial"
    # Task ids to train on; empty means all tasks of the suite.
    task_ids: tuple[int, ...] = ()
    # Episode step limit; None uses the LIBERO evaluation limit of the suite.
    max_episode_steps: int | None = None
    # Number of environment instances (PPO runs them in lock-step; GRPO/GSPO uses them sequentially).
    num_envs: int = 8
    # Episodes collected per rollout phase (not stated in the paper).
    episodes_per_rollout: int = 8

    # ---------------- Reward (form and weights not stated in the paper) ----------------
    success_reward: float = 1.0
    alignment_coef: float = 1.0
    # Discount inside an action block, R_total = sum_h gamma^h r_h (not stated in the paper).
    block_gamma: float = 0.99

    # ---------------- Policy / SDE (paper values) ----------------
    num_denoise_steps: int = 10  # K
    sigma_max: float = 0.1
    # Actions executed per decision (action block length H).
    exec_horizon: int = 16
    # Environment action dimension (LIBERO: 7); only these dimensions are scored in the likelihood.
    env_action_dim: int = 7

    # ---------------- GRPO / GSPO ----------------
    group_size: int = 8  # G
    # Skip groups whose G rewards are all equal (their advantages are zero).
    filter_zero_std_groups: bool = True
    # Which candidate the episode continues from after a group is evaluated.
    continue_with: Literal["random", "best"] = "random"

    # ---------------- PPO (critic and GAE settings not stated in the paper) ----------------
    gamma: float = 0.99
    gae_lambda: float = 0.95
    vf_coef: float = 0.5
    value_clip: float | None = 0.2
    # Train the critic on detached backbone features so it cannot change the policy.
    detach_value_features: bool = True
    normalize_advantages: bool = True

    # ---------------- Optimisation (paper values unless noted) ----------------
    clip_eps: float = 0.2
    kl_coef: float = 0.01
    lr: float = 1e-5
    value_lr: float = 1e-4  # not stated in the paper
    weight_decay: float = 0.01
    num_updates: int = 200
    # Gradient updates per rollout phase ("rollout buffer refresh every 10 steps").
    updates_per_rollout: int = 10
    # Samples per gradient update and per forward pass (not stated in the paper).
    batch_size: int = 32
    micro_batch_size: int = 2
    max_grad_norm: float = 1.0
    # Parameter dtype during RL. With bfloat16 weights, updates of size lr = 1e-5 are mostly rounded away, so
    # float32 is the default; use bfloat16 (together with a smaller `trainable` set) only if memory requires it.
    precision: Literal["float32", "bfloat16"] = "float32"
    # Recompute the rollout policy's log-probabilities with the training code path (same batching as the
    # updates) before optimising, so the importance ratio starts at exactly 1 despite bf16 numerics.
    recompute_old_log_probs: bool = True
    # "all": every parameter except the frozen VGGT encoder (as in the paper); "experts": reasoning + spatial +
    # action experts and projections, with the SigLIP vision tower frozen; "action_expert": action expert and
    # action/state projections only (lowest memory).
    trainable: Literal["all", "experts", "action_expert"] = "all"

    # ---------------- Logging / checkpointing ----------------
    eval_interval: int = 50
    eval_episodes_per_task: int = 2
    save_interval: int = 50
    seed: int = 42
    wandb_enabled: bool = False
    wandb_project: str = "omni_vla_rl"
    device: str = "cuda"


def set_trainable(model: torch.nn.Module, mode: str) -> None:
    experts = model.reasoning_spatial_expert
    for p in model.parameters():
        p.requires_grad = True
    for p in experts.vggt_encoder.parameters():
        p.requires_grad = False
    if mode == "experts":
        for p in experts.reasoning_expert.vision_tower.parameters():
            p.requires_grad = False
    elif mode == "action_expert":
        for p in model.parameters():
            p.requires_grad = False
        trainable = [
            experts.action_expert,
            model.action_in_proj,
            model.action_out_proj,
            model.state_proj,
            model.action_time_mlp_in,
            model.action_time_mlp_out,
        ]
        for module in trainable:
            for p in module.parameters():
                p.requires_grad = True


def save_checkpoint(model: torch.nn.Module, value_head, source_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    tmp_dir = out_dir.with_name(f"tmp_{out_dir.name}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    safetensors.torch.save_model(model, tmp_dir / "model.safetensors")
    if value_head is not None:
        safetensors.torch.save_model(value_head, tmp_dir / "value_head.safetensors")
    # Keep the normalisation statistics next to the weights so serve_policy.py can load the checkpoint.
    if (source_dir / "assets").exists():
        shutil.copytree(source_dir / "assets", tmp_dir / "assets")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    logging.info(f"Saved checkpoint to {out_dir}")


def update_step(
    policy: FlowSDEPolicy,
    batch: list[_rollout.Transition],
    args: Args,
    device: torch.device,
) -> dict[str, float]:
    """Accumulate gradients of one minibatch over micro-batches. Returns averaged metrics."""
    metrics: dict[str, float] = {}
    num_micro = 0
    for start in range(0, len(batch), args.micro_batch_size):
        micro = batch[start : start + args.micro_batch_size]
        weight = len(micro) / len(batch)
        observation = _rollout.collate_observation([t.inputs for t in micro], device)
        chain = torch.from_numpy(np.stack([t.chain for t in micro])).to(device)
        old_logp = torch.from_numpy(np.stack([t.old_log_probs for t in micro])).to(device)
        advantages = torch.tensor([t.advantage for t in micro], dtype=torch.float32, device=device)
        counts = torch.full((len(micro),), policy.scored_count(), dtype=torch.float32, device=device)

        new_logp, values = policy.log_prob(observation, chain)
        loss_fn = _losses.gspo_policy_loss if args.algo == "gspo" else _losses.token_level_policy_loss
        out = loss_fn(new_logp, old_logp, counts, advantages, clip_eps=args.clip_eps, kl_coef=args.kl_coef)
        loss = out.loss
        step_metrics = {
            "policy_loss": out.policy_loss.item(),
            "kl": out.kl.item(),
            "clip_fraction": out.clip_fraction.item(),
            "ratio": out.ratio_mean.item(),
        }
        if args.algo == "ppo":
            returns = torch.tensor([t.ret for t in micro], dtype=torch.float32, device=device)
            old_values = torch.tensor([t.old_value for t in micro], dtype=torch.float32, device=device)
            v_loss = _losses.value_loss(values, old_values, returns, args.value_clip)
            loss = loss + args.vf_coef * v_loss
            step_metrics["value_loss"] = v_loss.item()

        (loss * weight).backward()
        for k, v in step_metrics.items():
            metrics[k] = metrics.get(k, 0.0) + v
        num_micro += 1
    return {k: v / max(num_micro, 1) for k, v in metrics.items()}


@torch.no_grad()
def recompute_old_log_probs(
    policy: FlowSDEPolicy, buffer: list[_rollout.Transition], micro_batch_size: int, device: torch.device
) -> None:
    for start in range(0, len(buffer), micro_batch_size):
        micro = buffer[start : start + micro_batch_size]
        observation = _rollout.collate_observation([t.inputs for t in micro], device)
        chain = torch.from_numpy(np.stack([t.chain for t in micro])).to(device)
        log_probs, _ = policy.log_prob(observation, chain)
        for t, lp in zip(micro, log_probs.cpu().numpy(), strict=True):
            t.old_log_probs = lp.astype(np.float32)


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    train_config = _config.get_config(args.config)
    if not isinstance(train_config.model, OmniConfig):
        raise ValueError(f"Config '{args.config}' does not use OmniConfig; RL fine-tuning supports OmniVLA only.")
    if args.exec_horizon > train_config.model.action_horizon:
        raise ValueError(
            f"exec_horizon={args.exec_horizon} exceeds the model action horizon {train_config.model.action_horizon}"
        )

    # Reuse the inference pipeline (model loading, input/output transforms, norm stats from the checkpoint).
    source_dir = pathlib.Path(args.checkpoint_dir)
    trained_policy = _policy_config.create_trained_policy(train_config, source_dir, pytorch_device=str(device))
    model = trained_policy.model
    if args.precision == "float32":
        model.to(torch.float32)
    set_trainable(model, args.trainable)
    model.train()

    sde = SDEConfig(
        num_steps=args.num_denoise_steps,
        sigma_max=args.sigma_max,
        scored_horizon=args.exec_horizon,
        scored_action_dim=args.env_action_dim,
    )
    policy = FlowSDEPolicy(
        model, sde, use_value_head=args.algo == "ppo", detach_value_features=args.detach_value_features
    ).to(device)

    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    if policy.value_head is not None:
        param_groups.append({"params": list(policy.value_head.parameters()), "lr": args.value_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Algorithm: {args.algo} | trainable policy parameters: {num_trainable / 1e9:.2f}B")

    task_ids = list(args.task_ids)
    if not task_ids:
        from libero.libero import benchmark  # noqa: PLC0415

        task_ids = list(range(benchmark.get_benchmark_dict()[args.task_suite]().n_tasks))
    reward_cfg = RewardConfig(
        success_reward=args.success_reward, alignment_coef=args.alignment_coef, gamma=args.block_gamma
    )
    envs = [
        LiberoTaskEnv(
            args.task_suite,
            task_ids[i % len(task_ids)],
            reward=reward_cfg,
            max_steps=args.max_episode_steps,
            seed=args.seed + i,
        )
        for i in range(max(args.num_envs, 1))
    ]
    eval_envs = {env.task_id: env for env in envs}.values()

    if args.wandb_enabled:
        import wandb  # noqa: PLC0415

        wandb.init(project=args.wandb_project, name=args.exp_name, config=dataclasses.asdict(args))

    out_root = pathlib.Path(args.output_dir) / args.exp_name
    update = 0
    while update < args.num_updates:
        # ---------------- Rollout ----------------
        model.eval()
        t0 = time.time()
        if args.algo == "ppo":
            buffer, stats = _rollout.collect_trajectory_rollouts(
                policy,
                envs,
                trained_policy.input_transform,
                trained_policy.output_transform,
                num_episodes=args.episodes_per_rollout,
                exec_horizon=args.exec_horizon,
                device=device,
                rng=rng,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )
            if args.normalize_advantages and len(buffer) > 1:
                adv = np.array([t.advantage for t in buffer])
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                for t, a in zip(buffer, adv, strict=True):
                    t.advantage = float(a)
        else:
            buffer, stats = _rollout.collect_group_rollouts(
                policy,
                envs,
                trained_policy.input_transform,
                trained_policy.output_transform,
                num_episodes=args.episodes_per_rollout,
                group_size=args.group_size,
                exec_horizon=args.exec_horizon,
                device=device,
                rng=rng,
                filter_zero_std_groups=args.filter_zero_std_groups,
                continue_with=args.continue_with,
            )
        rollout_time = time.time() - t0
        logging.info(
            f"[update {update}] rollout: {stats.episodes} episodes, success {100 * stats.success_rate:.1f}%, "
            f"{stats.decisions} decisions, {len(buffer)} samples, {stats.skipped_groups} skipped groups, "
            f"mean block reward {stats.mean_block_reward:.4f} ({rollout_time:.0f}s)"
        )
        if not buffer:
            logging.warning("Empty rollout buffer (all groups had identical rewards); collecting again.")
            continue

        # ---------------- Policy updates on this buffer ----------------
        if args.recompute_old_log_probs:
            recompute_old_log_probs(policy, buffer, args.micro_batch_size, device)
        model.train()
        for _ in range(args.updates_per_rollout):
            if update >= args.num_updates:
                break
            idx = rng.choice(len(buffer), size=min(args.batch_size, len(buffer)), replace=False)
            optimizer.zero_grad(set_to_none=True)
            metrics = update_step(policy, [buffer[i] for i in idx], args, device)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in param_groups for p in group["params"]], args.max_grad_norm
            )
            optimizer.step()
            update += 1
            metrics.update(
                grad_norm=float(grad_norm),
                rollout_success_rate=stats.success_rate,
                rollout_block_reward=stats.mean_block_reward,
            )
            logging.info(f"[update {update}] " + " ".join(f"{k}={v:.4g}" for k, v in metrics.items()))
            if args.wandb_enabled:
                wandb.log(metrics, step=update)

            if args.eval_interval > 0 and update % args.eval_interval == 0:
                model.eval()
                rate = _rollout.evaluate(
                    policy,
                    list(eval_envs),
                    trained_policy.input_transform,
                    trained_policy.output_transform,
                    episodes_per_env=args.eval_episodes_per_task,
                    exec_horizon=args.exec_horizon,
                    device=device,
                    rng=rng,
                )
                model.train()
                if args.wandb_enabled:
                    wandb.log({"eval_success_rate": rate}, step=update)
            if args.save_interval > 0 and (update % args.save_interval == 0 or update == args.num_updates):
                save_checkpoint(model, policy.value_head, source_dir, out_root / str(update))

    for env in envs:
        env.close()
    if args.wandb_enabled:
        wandb.finish()


if __name__ == "__main__":
    main(tyro.cli(Args))
