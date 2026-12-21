import logging
from typing import Literal

from safetensors.torch import load_file
import torch
from torch import nn
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.cache_utils import Cache
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma

from omni_vla.vggt.models.vggt import VGGT

logger = logging.getLogger(__name__)

_PI0_PALIGEMMA_PREFIX = "paligemma_with_expert.paligemma."


def _remap_legacy_paligemma_key(key: str) -> str:
    """Map pi0 checkpoint keys written with the newer transformers layout to the older one.

    transformers>=4.52 nests PaliGemma as `model.language_model.*` / `model.vision_tower.*`, while older
    versions used `language_model.model.*` / `vision_tower.*`.
    """
    if key.startswith("model.language_model."):
        return "language_model.model." + key[len("model.language_model.") :]
    if key.startswith("model."):
        return key[len("model.") :]
    if key == "lm_head.weight":
        return "language_model.lm_head.weight"
    return key


def _log_load_result(name: str, num_loaded: int, missing: list[str], unexpected: list[str]) -> None:
    logger.info(f"Loaded {num_loaded} tensors into {name} ({len(missing)} missing, {len(unexpected)} unexpected)")
    if missing:
        logger.warning(f"{name} missing keys (first 20): {missing[:20]}")
    if unexpected:
        logger.warning(f"{name} unexpected keys (first 20): {unexpected[:20]}")


def load_paligemma_from_pi0_checkpoint(paligemma: nn.Module, path: str) -> None:
    """Initialise the reasoning expert from the PaliGemma part of a PyTorch pi0 checkpoint."""
    state_dict = load_file(path, device="cpu")
    paligemma_state = {
        k[len(_PI0_PALIGEMMA_PREFIX) :]: v for k, v in state_dict.items() if k.startswith(_PI0_PALIGEMMA_PREFIX)
    }
    if not paligemma_state:
        raise ValueError(f"No '{_PI0_PALIGEMMA_PREFIX}*' tensors found in {path}; is this a PyTorch pi0 checkpoint?")

    # Pick whichever key layout matches the installed transformers version.
    model_keys = set(paligemma.state_dict().keys())
    remapped = {_remap_legacy_paligemma_key(k): v for k, v in paligemma_state.items()}
    if len(model_keys & remapped.keys()) > len(model_keys & paligemma_state.keys()):
        paligemma_state = remapped

    missing, unexpected = paligemma.load_state_dict(paligemma_state, strict=False)
    _log_load_result("reasoning_expert", len(paligemma_state), missing, unexpected)


def load_vggt_checkpoint(vggt: nn.Module, path: str) -> None:
    """Load VGGT weights. Heads that are disabled (feature_only=True) show up as unexpected keys."""
    state_dict = load_file(path, device="cpu")
    missing, unexpected = vggt.load_state_dict(state_dict, strict=False)
    _log_load_result("vggt_encoder", len(state_dict), missing, unexpected)
    if missing:
        raise ValueError(f"VGGT checkpoint {path} is missing {len(missing)} encoder weights, e.g. {missing[:5]}")

# Define the complete layer computation function for gradient checkpointing
def compute_layer_complete(
    layer_idx, inputs_embeds, attention_mask, position_ids, reasoning_expert, spatial_expert, action_expert
):
    models = [reasoning_expert, spatial_expert, action_expert]
    query_states = []
    key_states = []
    value_states = []


    for i, hidden_states in enumerate(inputs_embeds):
        
         # ======================== 自动兼容所有模型 ========================
        if hasattr(models[i], 'language_model'):
            # PaliGemma 路径
            layer = models[i].language_model.layers[layer_idx]
        elif hasattr(models[i], 'model'):
            # GemmaForCausalLM 路径
            layer = models[i].model.layers[layer_idx]
        else:
            # 普通 GemmaModel 路径
            layer = models[i].layers[layer_idx]
        # All models are GemmaForCausalLM, require .model.layers
        # layer = models[i].model.layers[layer_idx]
        hidden_states = layer.input_layernorm(hidden_states)  # noqa: PLW2901
        
        if isinstance(hidden_states, (tuple, list)):
            hidden_states = hidden_states[0]

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        query_states.append(query_state)
        key_states.append(key_state)
        value_states.append(value_state)
    # Concatenate and process attention
    query_states = torch.cat(query_states, dim=2)
    key_states = torch.cat(key_states, dim=2)
    value_states = torch.cat(value_states, dim=2)
    
    # reasoning_expert.language_model is GemmaForCausalLM, requires .model.rotary_emb
    cos, sin = reasoning_expert.language_model.rotary_emb(query_states, position_ids)

    # seq_len = query_states.shape[2]



    
    query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=1
    )
    batch_size = query_states.shape[0]
    # reasoning_expert.language_model is GemmaForCausalLM, requires .model.layers
    scaling = reasoning_expert.language_model.layers[layer_idx].self_attn.scaling
    # Attention computation
    att_output, _ = modeling_gemma.eager_attention_forward(
        reasoning_expert.language_model.layers[layer_idx].self_attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling,
    )
    # Get head_dim from the current layer, not from the model
    head_dim = reasoning_expert.language_model.layers[layer_idx].self_attn.head_dim
    num_attention_heads = reasoning_expert.language_model.layers[layer_idx].self_attn.config.num_attention_heads
    att_output = att_output.reshape(batch_size, -1, 1 * num_attention_heads * head_dim)
    # Process layer outputs
    outputs_embeds = []
    start_pos = 0
    for i, hidden_states in enumerate(inputs_embeds):
        # All models are GemmaForCausalLM, require .model.layers
        if hasattr(models[i], 'language_model'):
            # PaliGemma 路径
            layer = models[i].language_model.layers[layer_idx]
        elif hasattr(models[i], 'model'):
            # GemmaForCausalLM 路径
            layer = models[i].model.layers[layer_idx]
        else:
            # 普通 GemmaModel 路径
            layer = models[i].layers[layer_idx]
        # layer = models[i].model.layers[layer_idx]
        end_pos = start_pos + hidden_states.shape[1]
        if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
            att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
        # first residual
        residual_len = out_emb.shape[1]  # Corresponding length of current att_output
        hidden_states = hidden_states[:, :residual_len, :]
        out_emb = out_emb + hidden_states
        after_first_residual = out_emb.clone()
        out_emb = layer.post_attention_layernorm(out_emb)
        # The patched transformers (transformers_replace) RMSNorm returns (normed, gate).
        if isinstance(out_emb, (tuple, list)):
            out_emb = out_emb[0]
        # Convert to bfloat16 if the next layer (mlp) uses bfloat16
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out_emb = out_emb.to(dtype=torch.bfloat16)
        out_emb = layer.mlp(out_emb)
        # second residual
        out_emb = out_emb + after_first_residual
        outputs_embeds.append(out_emb)
        start_pos = end_pos
    return outputs_embeds


class VLMWithSpatialActionExpertModel(
    nn.Module
):
    """PaliGemma reasoning expert + Gemma spatial expert (on VGGT features) + Gemma action expert."""
    def __init__(
        self,
        vlm_config,
        spatial_expert_config,
        action_expert_config,
        vlm_pretrained_path: str | None = None,
        vggt_pretrained_path: str | None = None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        super().__init__()
        reasoning_expert_config = vlm_config

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = reasoning_expert_config.width
        vlm_config_hf.text_config.intermediate_size = reasoning_expert_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = reasoning_expert_config.num_heads
        vlm_config_hf.text_config.head_dim = reasoning_expert_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = reasoning_expert_config.depth
        vlm_config_hf.text_config.num_key_value_heads = reasoning_expert_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        # vlm_config_hf.text_config.adarms_cond_dim = reasoning_expert_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        self.reasoning_expert = PaliGemmaForConditionalGeneration(config=vlm_config_hf)


        "Spatial expert config"
        spatial_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=spatial_expert_config.head_dim,
            hidden_size=spatial_expert_config.width,
            intermediate_size=spatial_expert_config.mlp_dim,
            num_attention_heads=spatial_expert_config.num_heads,
            num_hidden_layers=spatial_expert_config.depth,
            num_key_value_heads=spatial_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            # use_adarms=use_adarms[1],
            # adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )
        

        self.vggt_encoder = VGGT(enable_camera=False,
                                    enable_point=False,
                                    enable_depth=False,
                                    enable_track=False,
                                    feature_only=True,
                                )

        # self.spatial_projector = nn.Linear(768, spatial_expert_config_hf.width)
        self.spatial_expert = GemmaForCausalLM(config=spatial_expert_config_hf)

        "Actor expert config"
        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            # use_adarms=use_adarms[1],
            # adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        
        self.action_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.action_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)

        # Load pretrained weights after the dtype cast; load_state_dict copies into the existing dtypes.
        if vlm_pretrained_path:
            load_paligemma_from_pi0_checkpoint(self.reasoning_expert, vlm_pretrained_path)
        if vggt_pretrained_path:
            load_vggt_checkpoint(self.vggt_encoder, vggt_pretrained_path)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            # "vision_tower.vision_model.embeddings.patch_embedding.weight",
            # "vision_tower.vision_model.embeddings.patch_embedding.bias",
            # "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)


    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None and inputs_embeds[2] is None:
            prefix_output = self.reasoning_expert.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_hidden_states=True,
            )
            past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.hidden_states[-1]
            middle_output = None
            suffix_output = None
            
        elif inputs_embeds[0] is None and inputs_embeds[2] is None:
            middle_output = self.spatial_expert.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_hidden_states=True,
            )
            past_key_values = middle_output.past_key_values
            prefix_output = None
            middle_output = middle_output.hidden_states[-1]
            suffix_output = None
            
        elif inputs_embeds[0] is None and inputs_embeds[1] is None:
            suffix_output = self.action_expert.forward(
                inputs_embeds=inputs_embeds[2],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_hidden_states=True,
            )
            past_key_values = None
            prefix_output = None
            middle_output = None
            suffix_output = suffix_output.hidden_states[-1]
        else:
            models = [self.reasoning_expert, self.spatial_expert, self.action_expert]
            num_layers = self.reasoning_expert.config.text_config.num_hidden_layers

            # Check if gradient checkpointing is enabled (flags are set by OmniVLA.gradient_checkpointing_enable)
            use_gradient_checkpointing = (
                getattr(self.reasoning_expert, "gradient_checkpointing", False)
                and getattr(self.spatial_expert.model, "gradient_checkpointing", False)
                and getattr(self.action_expert.model, "gradient_checkpointing", False)
                and self.training
            ) or (getattr(self, "gradient_checkpointing", False) and self.training)

            # Process all layers with gradient checkpointing if enabled
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        reasoning_expert=self.reasoning_expert,
                        spatial_expert=self.spatial_expert, 
                        action_expert=self.action_expert,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        reasoning_expert=self.reasoning_expert,
                        spatial_expert=self.spatial_expert, 
                        action_expert=self.action_expert,
                    )

            # final norm
            def compute_final_norms(inputs_embeds):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    # All models are GemmaForCausalLM, require .model.norm
                    if hasattr(models[i], 'language_model'):
                        # PaliGemma 路径
                        out_emb = models[i].language_model.norm(hidden_states)
                    elif hasattr(models[i], 'model'):
                        # GemmaForCausalLM 路径
                        out_emb = models[i].model.norm(hidden_states)
                    else:
                        # 普通 GemmaModel 路径
                        out_emb = models[i].norm(hidden_states)
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # Apply gradient checkpointing to final norm if enabled
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms,
                    inputs_embeds,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds)

            past_key_values = None
            prefix_output = outputs_embeds[0]
            middle_output = outputs_embeds[1]
            suffix_output = outputs_embeds[2]

        return [prefix_output, middle_output, suffix_output], past_key_values