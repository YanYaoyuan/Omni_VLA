# OmniVLA-RL

Code for [**OmniVLA-RL: A Vision-Language-Action Model with Spatial Understanding and Online RL**](https://arxiv.org/abs/2604.17706).

OmniVLA is a vision-language-action model that adds an explicit spatial pathway to a
[π₀](https://www.physicalintelligence.company/blog/pi0)-style flow-matching VLA, and is fine-tuned with online
reinforcement learning (Flow-GSPO; PPO and GRPO baselines are included).

OmniVLA is a mixture of three transformer experts that share attention in each layer:

| Expert | Backbone | Input tokens |
| --- | --- | --- |
| Reasoning expert | PaliGemma (Gemma 2B + SigLIP) | camera images and the language instruction |
| Spatial expert | Gemma 300M | features of the same camera images from a frozen [VGGT](https://github.com/facebookresearch/vggt) encoder |
| Action expert | Gemma 300M | robot state, noisy action chunk and flow-matching timestep |

Attention is blockwise causal: prefix (image + language) → spatial tokens → state/action tokens. At inference time,
the prefix and spatial tokens are encoded once into a KV cache that every denoising step reuses.

The model lives in [`src/omni_vla/models_pytorch/omni_vla.py`](src/omni_vla/models_pytorch/omni_vla.py),
[`vlm_with_spatial.py`](src/omni_vla/models_pytorch/vlm_with_spatial.py) and
[`omni_config.py`](src/omni_vla/models_pytorch/omni_config.py). Training is in
[`scripts/train_omni.py`](scripts/train_omni.py).

This code is built on [openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence: the data
pipeline, policy server, client and the pi0 / pi0.5 implementations come from there, with the package renamed from
`openpi` to `omni_vla`. The upstream documentation is kept in [docs/openpi_README.md](docs/openpi_README.md).

## Installation

```bash
git clone --recurse-submodules https://github.com/YanYaoyuan/Omni_VLA.git
cd Omni_VLA

GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

The PyTorch models expect `transformers==4.53.2` with the patches from openpi applied:

```bash
cp -r ./src/omni_vla/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

See [docs/openpi_README.md](docs/openpi_README.md#pytorch-support) for details (and for the caveat about the uv cache).

## Pretrained weights

A new OmniVLA model is initialised from:

- **PaliGemma / reasoning expert**: a PyTorch pi0 checkpoint (`model.safetensors`). Convert one of the openpi JAX
  checkpoints (for example `gs://openpi-assets/checkpoints/pi0_base`) with
  [`examples/convert_jax_model_to_pytorch.py`](examples/convert_jax_model_to_pytorch.py).
- **VGGT encoder**: `model.safetensors` from [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B).

Pass both paths to the model config (`--model.vlm-pretrained-path`, `--model.vggt-pretrained-path`). The spatial and
action experts and the projection layers start from random weights. To fine-tune an existing OmniVLA checkpoint
instead, use `--model.omni-pretrained-path /path/to/checkpoint_dir`.

## Training on LIBERO

1. Convert the LIBERO data to a LeRobot dataset (see
   [`examples/libero/convert_libero_data_to_lerobot.py`](examples/libero/convert_libero_data_to_lerobot.py)) and
   set `repo_id` in the `omni_libero` config in [`src/omni_vla/training/config.py`](src/omni_vla/training/config.py).

2. Compute normalisation statistics:

   ```bash
   uv run scripts/compute_norm_stats.py --config-name omni_libero
   ```

3. Train (single GPU, or `torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> ...` for multiple GPUs):

   ```bash
   uv run scripts/train_omni.py omni_libero --exp_name omni_libero_run \
       --model.vlm-pretrained-path /path/to/pi0_pytorch/model.safetensors \
       --model.vggt-pretrained-path /path/to/VGGT-1B/model.safetensors
   ```

   Checkpoints are written to `./checkpoints/omni_libero/<exp_name>/<step>/`.

## Evaluation on LIBERO

Start the policy server with a trained checkpoint:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config omni_libero \
    --policy.dir ./checkpoints/omni_libero/omni_libero_run/100000
```

Then run the LIBERO client as described in [examples/libero/README.md](examples/libero/README.md).

## Online RL (PPO, GRPO, Flow-GSPO)

[`scripts/train_rl.py`](scripts/train_rl.py) fine-tunes a trained OmniVLA checkpoint in LIBERO. The code lives in
[`src/omni_vla/rl`](src/omni_vla/rl):

- `flow_sde.py`: turns the flow-matching sampler into an SDE with Gaussian transitions
  (σ_τ = σ_max (1 − τ), K denoising steps), so each action block has an exact log-likelihood.
  `sigma_max = 0` recovers the deterministic sampler used for inference.
- `losses.py`: the objectives. **Flow-GSPO** uses one length-normalised (geometric-mean) importance ratio per
  action block with group-normalised advantages. **GRPO** uses the same advantages with one ratio per denoising
  step. **PPO** uses per-step ratios with GAE advantages from a critic on the reasoning and spatial hidden states.
- `rollout.py` and `libero_env.py`: for GRPO and GSPO, G candidate blocks are sampled at every decision state and
  each is executed from the same simulator state (via a saved MuJoCo state). PPO runs ordinary episodes. The reward
  is task success plus a gripper-to-object alignment term.

The RL loop needs LIBERO installed in the training environment (see
[examples/libero/README.md](examples/libero/README.md)). Then run:

```bash
# Flow-GSPO (default hyper-parameters follow the paper: G=8, eps=0.2, beta=0.01, sigma_max=0.1, K=10, H=16,
# AdamW lr=1e-5, weight decay 0.01, 200 updates, rollout buffer refreshed every 10 updates)
uv run scripts/train_rl.py --config omni_libero \
    --checkpoint-dir ./checkpoints/omni_libero/omni_libero_run/100000 \
    --exp-name gspo_spatial --task-suite libero_spatial --algo gspo

# Baselines
uv run scripts/train_rl.py ... --algo grpo
uv run scripts/train_rl.py ... --algo ppo --num-envs 8
```

RL checkpoints are written to `./checkpoints/rl/<exp_name>/<update>/` in the same format as supervised
checkpoints, so `scripts/serve_policy.py` can serve them. By default every parameter except the frozen VGGT encoder
is trained in float32, which needs a large GPU. `--trainable action_expert` (optionally with
`--precision bfloat16`) reduces memory.

Settings the paper does not specify have their own flags and defaults: batch sizes, reward weights, the
discount inside a block, and the PPO critic/GAE settings. Two places differ from the paper's equations as
written:

- The KL penalty uses the non-negative estimator `(r − 1) − log r`. Eq. 18's `E[log π_θ/π_old]` would lower the
  likelihood of the sampled actions if minimised directly.
- The GSPO length normalisation |A| counts all scored action elements (H × action dims × K), not just H × K.

## License

The code is released under the [Apache 2.0 license](LICENSE), like openpi. Parts of the code are adapted from other
projects that keep their own licenses: VGGT (`src/omni_vla/vggt`, under the
[VGGT License](src/omni_vla/vggt/LICENSE.txt)) and the Hugging Face transformers patches under
`src/omni_vla/models_pytorch/transformers_replace` (Apache 2.0). Gemma / PaliGemma weights are subject to the
[Gemma Terms of Use](LICENSE_GEMMA.txt), and VGGT weights to the license of the VGGT release.

## Acknowledgements

We thank the authors of [openpi](https://github.com/Physical-Intelligence/openpi),
[VGGT](https://github.com/facebookresearch/vggt), [LeRobot](https://github.com/huggingface/lerobot) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) for releasing their code and models.

## Citation

```bibtex
@article{jie2026omnivlarl,
  title   = {OmniVLA-RL: A Vision-Language-Action Model with Spatial Understanding and Online RL},
  author  = {Jie, Haoxiang and Yan, Yaoyuan and Wei, Xiangyu and Wang, Kailin and Yan, Hongjie and Heng, Zhiyou and Chen, Daocheng},
  journal = {arXiv preprint arXiv:2604.17706},
  year    = {2026}
}
```
