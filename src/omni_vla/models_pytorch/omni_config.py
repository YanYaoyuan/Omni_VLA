import dataclasses

import omni_vla.models.pi0_config as _pi0_config
from omni_vla.models import model as _model


@dataclasses.dataclass(frozen=True)
class OmniConfig(_pi0_config.Pi0Config):
    """Configuration for OmniVLA (PyTorch only).

    OmniVLA = PaliGemma reasoning expert + Gemma spatial expert (fed with frozen VGGT features)
    + Gemma action expert, trained with flow matching.
    """

    dtype: str = "bfloat16"
    action_expert_variant: str = "gemma_300m"

    # ------------------------------------------------------------------
    # Pretrained weights used to initialise a fresh OmniVLA before training.
    # Both are optional; leave as None when loading a full OmniVLA checkpoint instead.
    # ------------------------------------------------------------------
    # PyTorch pi0 checkpoint (`model.safetensors`, e.g. converted with
    # examples/convert_jax_model_to_pytorch.py). Its PaliGemma weights initialise the reasoning expert.
    vlm_pretrained_path: str | None = None
    # VGGT-1B checkpoint (`model.safetensors`, https://huggingface.co/facebook/VGGT-1B).
    vggt_pretrained_path: str | None = None

    # ------------------------------------------------------------------
    # OmniVLA pretrained checkpoint (for fine-tuning). Loaded after the weights above.
    # ------------------------------------------------------------------
    omni_pretrained_path: str | None = None

    action_dim: int = 32
    action_horizon: int = 50

    # The OmniVLA PyTorch model only implements the pi0-style (continuous state) variant.
    pi05: bool = False

    # VGGT expects images in [0, 1]. Observations reach the model in [-1, 1], and the checkpoints
    # trained for the paper applied `x * 2 - 1` on top of that (so VGGT saw values in [-3, 1]).
    # Keep this True to reproduce/serve those checkpoints; set it to False for new training runs
    # to feed VGGT the range it was pretrained on.
    vggt_legacy_input_scaling: bool = True

    def __post_init__(self):
        if self.pi05:
            raise ValueError("OmniConfig does not support pi05=True; the OmniVLA model is pi0-style only.")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 128)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", False)

    @property
    def model_type(self) -> _model.ModelType:
        # OmniVLA reuses the pi0 input pipeline (tokenizer, image resizing, state/action padding).
        return _model.ModelType.PI0

    def get_pytorch_model(self, device=None):
        """Build an (uninitialised) OmniVLA model from this config."""
        from omni_vla.models_pytorch.omni_vla import OmniVLA

        return OmniVLA(config=self, device=device)
