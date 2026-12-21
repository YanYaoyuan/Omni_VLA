"""LIBERO environment wrapper for online RL.

Provides what the RL loop needs beyond `examples/libero/main.py`:

* the same observation preprocessing as evaluation (180-degree rotation, resize-with-pad to 224),
* execution of an action block with the OmniVLA-RL reward (binary success + gripper-alignment shaping),
* snapshot / restore of the simulator state, so G candidate blocks can be evaluated from the same state
  (OmniVLA-RL Eq. 16 normalises advantages over G candidates sampled at the same state).

Requires the LIBERO package (`third_party/libero`, see examples/libero/README.md).
"""

import dataclasses
import logging
import math
import pathlib

import numpy as np
from omni_vla_client import image_tools

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render the training data

# Step limits used by the LIBERO evaluation script (longest training demo + margin).
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclasses.dataclass(frozen=True)
class RewardConfig:
    # Reward for completing the task (the episode ends on success).
    success_reward: float = 1.0
    # Weight of the gripper-alignment term. OmniVLA-RL uses "a continuous reward for gripper alignment, based on the
    # distance between the end-effector and the target object" without giving its form or weight; we use the
    # potential-based progress term coef * (d_{t-1} - d_t), which leaves the optimal policy unchanged.
    alignment_coef: float = 1.0
    # Discount gamma used inside a block: R_total = sum_h gamma^h r_h.
    gamma: float = 0.99


@dataclasses.dataclass
class Snapshot:
    sim_state: np.ndarray
    step: int
    prev_distance: float | None
    done: bool


@dataclasses.dataclass
class BlockResult:
    # Discounted return of the executed block.
    reward: float
    success: bool
    # True if the episode ended (success or step limit).
    done: bool
    steps: int


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Copied from robosuite (transform_utils.quat2axisangle)."""
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class LiberoTaskEnv:
    """A single LIBERO task with block-level stepping and state snapshots."""

    def __init__(
        self,
        task_suite_name: str,
        task_id: int,
        *,
        reward: RewardConfig = RewardConfig(),
        resize_size: int = 224,
        num_steps_wait: int = 10,
        max_steps: int | None = None,
        seed: int = 7,
    ):
        # Imported lazily: LIBERO is an optional dependency, only needed for RL in LIBERO.
        from libero.libero import benchmark  # noqa: PLC0415
        from libero.libero import get_libero_path  # noqa: PLC0415
        from libero.libero.envs import OffScreenRenderEnv  # noqa: PLC0415

        suite = benchmark.get_benchmark_dict()[task_suite_name]()
        task = suite.get_task(task_id)
        self.task_suite_name = task_suite_name
        self.task_id = task_id
        self.prompt = str(task.language)
        self.initial_states = suite.get_task_init_states(task_id)
        bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
        )
        self.env.seed(seed)
        self.reward_cfg = reward
        self.resize_size = resize_size
        self.num_steps_wait = num_steps_wait
        self.max_steps = max_steps if max_steps is not None else MAX_STEPS.get(task_suite_name, 520)

        self._obs = None
        self._step = 0
        self._prev_distance: float | None = None
        self._done = False
        self._warned_no_target = False

    # ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._done

    def reset(self, init_state_idx: int | None = None, rng: np.random.Generator | None = None) -> None:
        if init_state_idx is None:
            rng = rng or np.random.default_rng()
            init_state_idx = int(rng.integers(len(self.initial_states)))
        self.env.reset()
        obs = self.env.set_init_state(self.initial_states[init_state_idx])
        # Let objects settle, as in the evaluation script.
        for _ in range(self.num_steps_wait):
            obs, _, _, _ = self.env.step(LIBERO_DUMMY_ACTION)
        self._obs = obs
        self._step = 0
        self._done = False
        self._prev_distance = self._target_distance(obs)

    def policy_input(self) -> dict:
        """Raw policy input in the format of `LiberoInputs` (same as examples/libero/main.py)."""
        obs = self._obs
        # Rotate 180 degrees to match the training data.
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, self.resize_size, self.resize_size))
        wrist_img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist_img, self.resize_size, self.resize_size)
        )
        return {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": np.concatenate(
                (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
            ),
            "prompt": self.prompt,
        }

    def step_block(self, actions: np.ndarray) -> BlockResult:
        """Execute an action block (stops early on success or at the step limit)."""
        if self._done:
            raise RuntimeError("step_block called on a finished episode")
        rewards = []
        success = False
        for action in actions:
            obs, _, env_done, _ = self.env.step(np.asarray(action, dtype=np.float64).tolist())
            self._obs = obs
            self._step += 1
            r = 0.0
            distance = self._target_distance(obs)
            if distance is not None and self._prev_distance is not None:
                r += self.reward_cfg.alignment_coef * (self._prev_distance - distance)
            self._prev_distance = distance
            if env_done:
                success = True
                r += self.reward_cfg.success_reward
            rewards.append(r)
            if success or self._step >= self.max_steps:
                break
        self._done = success or self._step >= self.max_steps
        gamma = self.reward_cfg.gamma
        block_return = float(sum(gamma**h * r for h, r in enumerate(rewards)))
        return BlockResult(reward=block_return, success=success, done=self._done, steps=len(rewards))

    # ------------------------------------------------------------------
    def snapshot(self) -> Snapshot:
        return Snapshot(
            sim_state=np.array(self.env.env.sim.get_state().flatten()),
            step=self._step,
            prev_distance=self._prev_distance,
            done=self._done,
        )

    def restore(self, snapshot: Snapshot) -> None:
        # `set_init_state` restores the MuJoCo state and regenerates observations. Controller targets are
        # recomputed from the next (delta) action, so no controller state needs restoring.
        self._obs = self.env.set_init_state(snapshot.sim_state)
        self._step = snapshot.step
        self._prev_distance = snapshot.prev_distance
        self._done = snapshot.done

    def close(self) -> None:
        self.env.close()

    # ------------------------------------------------------------------
    def _target_distance(self, obs: dict) -> float | None:
        """Distance between the end-effector and the first object of interest of the task."""
        if self.reward_cfg.alignment_coef == 0.0:
            return None
        target = self._target_position(obs)
        if target is None:
            return None
        return float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - target))

    def _target_position(self, obs: dict) -> np.ndarray | None:
        inner = self.env.env
        for name in getattr(inner, "obj_of_interest", []) or []:
            key = f"{name}_pos"
            if key in obs:
                return np.asarray(obs[key])
            body_ids = getattr(inner, "obj_body_id", {})
            if name in body_ids:
                return np.array(inner.sim.data.body_xpos[body_ids[name]])
        if not self._warned_no_target:
            logging.warning(
                f"No object of interest found for task '{self.prompt}'; the gripper-alignment reward is disabled."
            )
            self._warned_no_target = True
        return None
