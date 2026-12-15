"""Convert diffusers SD3 checkpoints to `StableDiffusion3Backbone`.

The weights are read from the `transformer/`, `vae/`, `text_encoder/`,
`text_encoder_2/`, and optional `text_encoder_3/` folders of a diffusers
pipeline repo, such as `hf://stabilityai/stable-diffusion-3.5-medium`, through
`DiffusersPresetLoader`.
"""

import numpy as np

from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
from keras_hub.src.models.stable_diffusion_3.mmdit import MMDiT
from keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone import (  # noqa: E501
    StableDiffusion3Backbone,
)
from keras_hub.src.models.stable_diffusion_3.t5_encoder import T5Encoder
from keras_hub.src.models.vae.vae_backbone import VAEBackbone
from keras_hub.src.utils.diffusers.convert_flux import CheckedLoader
from keras_hub.src.utils.diffusers.convert_flux import port_dense
from keras_hub.src.utils.diffusers.convert_flux import port_fused_dense
from keras_hub.src.utils.diffusers.convert_flux import port_norm_out
from keras_hub.src.utils.diffusers.convert_flux2 import _port_conv2d
from keras_hub.src.utils.diffusers.convert_flux2 import _port_group_norm
from keras_hub.src.utils.diffusers.convert_flux2 import _port_vae_attention
from keras_hub.src.utils.diffusers.convert_flux2 import _port_vae_resnet
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = StableDiffusion3Backbone

CLIP_CLASSES = ("CLIPTextModelWithProjection", "CLIPTextModel")


def convert_backbone_config(hf_config):
    """Convert a diffusers `SD3Transformer2DModel` config to kwargs."""
    sample_size = hf_config.get("sample_size", 128)
    image_size = sample_size * 8
    num_heads = hf_config["num_attention_heads"]
    attention_head_dim = hf_config["attention_head_dim"]
    dual_layers = hf_config.get("dual_attention_layers") or ()
    return {
        "mmdit_patch_size": hf_config["patch_size"],
        "mmdit_hidden_dim": num_heads * attention_head_dim,
        "mmdit_num_layers": hf_config["num_layers"],
        "mmdit_num_heads": num_heads,
        "mmdit_position_size": hf_config.get("pos_embed_max_size", 192),
        "mmdit_qk_norm": hf_config.get("qk_norm"),
        "mmdit_dual_attention_indices": (
            tuple(dual_layers) if dual_layers else None
        ),
        "latent_channels": hf_config["in_channels"],
        "image_shape": (image_size, image_size, 3),
    }


def convert_weights(backbone, loader):
    """Port diffusers `SD3Transformer2DModel` weights into `backbone`.

    Args:
        backbone: A `StableDiffusion3Backbone` or `MMDiT`.
        loader: A `SafetensorLoader` over the diffusers `transformer/` weights.
    """
    if isinstance(backbone, StableDiffusion3Backbone):
        mmdit = backbone.diffuser
    elif isinstance(backbone, MMDiT):
        mmdit = backbone
    else:
        raise ValueError(
            "The provided backbone must be an instance of "
            f"`StableDiffusion3Backbone` or `MMDiT`. Received: {type(backbone)}"
        )

    loader = CheckedLoader(loader)

    # Patch & positional embeddings.
    patch_conv = mmdit.patch_embedding.patch_embedding
    loader.assign(
        patch_conv.kernel,
        np.transpose(loader.get_tensor("pos_embed.proj.weight"), (2, 3, 1, 0)),
    )
    loader.assign(patch_conv.bias, loader.get_tensor("pos_embed.proj.bias"))
    loader.assign(
        mmdit.position_embedding.position_embeddings,
        loader.get_tensor("pos_embed.pos_embed")[0],
    )

    # Timestep, pooled text, and context embeddings.
    port_dense(
        loader,
        mmdit.timestep_embedding.mlp.dense1,
        "time_text_embed.timestep_embedder.linear_1",
    )
    port_dense(
        loader,
        mmdit.timestep_embedding.mlp.dense2,
        "time_text_embed.timestep_embedder.linear_2",
    )
    port_dense(
        loader,
        mmdit.vector_embedding.dense1,
        "time_text_embed.text_embedder.linear_1",
    )
    port_dense(
        loader,
        mmdit.vector_embedding.dense2,
        "time_text_embed.text_embedder.linear_2",
    )
    port_dense(loader, mmdit.context_embedding, "context_embedder")

    # Joint MMDiT / MMDiT-X blocks.
    for i, block in enumerate(mmdit.joint_blocks):
        prefix = f"transformer_blocks.{i}"
        attn = f"{prefix}.attn"

        xb = block.x_block
        port_dense(loader, xb.ada_layer_norm.dense, f"{prefix}.norm1.linear")
        port_fused_dense(
            loader,
            xb.attention_qkv,
            [f"{attn}.to_q", f"{attn}.to_k", f"{attn}.to_v"],
        )
        if xb.qk_norm is not None:
            loader.assign(
                xb.q_norm.scale, loader.get_tensor(f"{attn}.norm_q.weight")
            )
            loader.assign(
                xb.k_norm.scale, loader.get_tensor(f"{attn}.norm_k.weight")
            )
        port_dense(loader, xb.attention_proj, f"{attn}.to_out.0")
        port_dense(loader, xb.mlp.dense1, f"{prefix}.ff.net.0.proj")
        port_dense(loader, xb.mlp.dense2, f"{prefix}.ff.net.2")

        if xb.use_dual_attention:
            attn2 = f"{prefix}.attn2"
            port_fused_dense(
                loader,
                xb.attention_qkv2,
                [f"{attn2}.to_q", f"{attn2}.to_k", f"{attn2}.to_v"],
            )
            if xb.qk_norm is not None:
                loader.assign(
                    xb.q_norm2.scale,
                    loader.get_tensor(f"{attn2}.norm_q.weight"),
                )
                loader.assign(
                    xb.k_norm2.scale,
                    loader.get_tensor(f"{attn2}.norm_k.weight"),
                )
            port_dense(loader, xb.attention_proj2, f"{attn2}.to_out.0")

        cb = block.context_block
        if cb.use_projection:
            port_dense(
                loader,
                cb.ada_layer_norm.dense,
                f"{prefix}.norm1_context.linear",
            )
        else:
            # `context_pre_only=True` uses `AdaLayerNormContinuous` `(scale,
            # shift)`, whereas `MMDiT` splits `(shift, scale)`.
            port_norm_out(
                loader,
                cb.ada_layer_norm.dense,
                f"{prefix}.norm1_context.linear",
            )
        port_fused_dense(
            loader,
            cb.attention_qkv,
            [f"{attn}.add_q_proj", f"{attn}.add_k_proj", f"{attn}.add_v_proj"],
        )
        if cb.qk_norm is not None:
            loader.assign(
                cb.q_norm.scale,
                loader.get_tensor(f"{attn}.norm_added_q.weight"),
            )
            loader.assign(
                cb.k_norm.scale,
                loader.get_tensor(f"{attn}.norm_added_k.weight"),
            )
        if cb.use_projection:
            port_dense(loader, cb.attention_proj, f"{attn}.to_add_out")
            port_dense(loader, cb.mlp.dense1, f"{prefix}.ff_context.net.0.proj")
            port_dense(loader, cb.mlp.dense2, f"{prefix}.ff_context.net.2")

    port_norm_out(
        loader, mmdit.output_ada_layer_norm.dense, "norm_out.linear"
    )
    port_dense(loader, mmdit.output_dense, "proj_out")
    loader.check_complete(mmdit)


def convert_vae_config(hf_vae_config):
    """Convert a diffusers `AutoencoderKL` config to `VAEBackbone` kwargs."""
    if hf_vae_config.get("use_quant_conv", False) or hf_vae_config.get(
        "use_post_quant_conv", False
    ):
        raise ValueError(
            "`VAEBackbone` does not use `quant_conv` or `post_quant_conv`. "
            "Received a VAE config with `use_quant_conv=True` or "
            "`use_post_quant_conv=True`."
        )
    if hf_vae_config.get("norm_num_groups", 32) != 32:
        raise ValueError(
            "`VAEBackbone` only supports `norm_num_groups=32`. "
            f"Received: {hf_vae_config.get('norm_num_groups')}"
        )
    filters = list(hf_vae_config["block_out_channels"])
    layers_per_block = hf_vae_config["layers_per_block"]
    shift = hf_vae_config.get("shift_factor")
    return {
        "encoder_num_filters": filters,
        "encoder_num_blocks": [layers_per_block] * len(filters),
        "decoder_num_filters": filters[::-1],
        "decoder_num_blocks": [layers_per_block + 1] * len(filters),
        "input_channels": hf_vae_config.get("in_channels", 3),
        "sample_channels": 2 * hf_vae_config["latent_channels"],
        "output_channels": hf_vae_config.get("out_channels", 3),
        "scale": hf_vae_config.get("scaling_factor", 1.5305),
        "shift": 0.0 if shift is None else shift,
    }


def convert_vae_weights(vae, loader):
    """Port diffusers `AutoencoderKL` weights into `VAEBackbone`."""
    loader = CheckedLoader(loader)
    encoder = vae.encoder
    _port_conv2d(loader, encoder.input_projection, "encoder.conv_in")
    block_index = 0
    for i, _ in enumerate(encoder.stackwise_num_filters):
        for j in range(encoder.stackwise_num_blocks[i]):
            _port_vae_resnet(
                loader,
                encoder.blocks[block_index],
                f"encoder.down_blocks.{i}.resnets.{j}",
            )
            block_index += 1
        if i != len(encoder.stackwise_num_filters) - 1:
            _port_conv2d(
                loader,
                encoder.downsamples[2 * i + 1],
                f"encoder.down_blocks.{i}.downsamplers.0.conv",
            )
    _port_vae_resnet(loader, encoder.mid_block_0, "encoder.mid_block.resnets.0")
    _port_vae_attention(
        loader, encoder.mid_attention, "encoder.mid_block.attentions.0"
    )
    _port_vae_resnet(loader, encoder.mid_block_1, "encoder.mid_block.resnets.1")
    _port_group_norm(loader, encoder.output_norm, "encoder.conv_norm_out")
    _port_conv2d(loader, encoder.output_projection, "encoder.conv_out")

    decoder = vae.decoder
    _port_conv2d(loader, decoder.input_projection, "decoder.conv_in")
    _port_vae_resnet(loader, decoder.mid_block_0, "decoder.mid_block.resnets.0")
    _port_vae_attention(
        loader, decoder.mid_attention, "decoder.mid_block.attentions.0"
    )
    _port_vae_resnet(loader, decoder.mid_block_1, "decoder.mid_block.resnets.1")
    block_index = 0
    for i, _ in enumerate(decoder.stackwise_num_filters):
        for j in range(decoder.stackwise_num_blocks[i]):
            _port_vae_resnet(
                loader,
                decoder.blocks[block_index],
                f"decoder.up_blocks.{i}.resnets.{j}",
            )
            block_index += 1
        if i != len(decoder.stackwise_num_filters) - 1:
            _port_conv2d(
                loader,
                decoder.upsamples[2 * i + 1],
                f"decoder.up_blocks.{i}.upsamplers.0.conv",
            )
    _port_group_norm(loader, decoder.output_norm, "decoder.conv_norm_out")
    _port_conv2d(loader, decoder.output_projection, "decoder.conv_out")
    loader.check_complete(vae)


def convert_clip_config(hf_clip_config):
    """Convert a diffusers CLIP text config to `CLIPTextEncoder` kwargs."""
    hidden_size = hf_clip_config["hidden_size"]
    return {
        "vocabulary_size": hf_clip_config["vocab_size"],
        "embedding_dim": hidden_size,
        "hidden_dim": hidden_size,
        "num_layers": hf_clip_config["num_hidden_layers"],
        "num_heads": hf_clip_config["num_attention_heads"],
        "intermediate_dim": hf_clip_config["intermediate_size"],
        "intermediate_activation": hf_clip_config.get(
            "hidden_act", "quick_gelu"
        ),
        "intermediate_output_index": -2,
        "max_sequence_length": hf_clip_config.get(
            "max_position_embeddings", 77
        ),
    }


def convert_clip_weights(clip, loader):
    """Port HF `CLIPTextModelWithProjection` weights into `CLIPTextEncoder`."""
    loader = CheckedLoader(loader)
    loader.assign(
        clip.embedding.token_embedding.embeddings,
        loader.get_tensor("text_model.embeddings.token_embedding.weight"),
    )
    loader.assign(
        clip.embedding.position_embedding.position_embeddings,
        loader.get_tensor("text_model.embeddings.position_embedding.weight"),
    )

    hidden_dim = clip.hidden_dim
    num_heads = clip.num_heads
    head_dim = hidden_dim // num_heads

    for i, block in enumerate(clip.encoder_layers):
        prefix = f"text_model.encoder.layers.{i}"
        loader.assign(
            block.layer_norm_1.gamma,
            loader.get_tensor(f"{prefix}.layer_norm1.weight"),
        )
        loader.assign(
            block.layer_norm_1.beta,
            loader.get_tensor(f"{prefix}.layer_norm1.bias"),
        )
        attn = block.attention
        for keras_proj, hf_proj in (
            ("query_dense", "q_proj"),
            ("key_dense", "k_proj"),
            ("value_dense", "v_proj"),
        ):
            dense = getattr(attn, keras_proj)
            kernel = loader.get_tensor(
                f"{prefix}.self_attn.{hf_proj}.weight"
            ).T.reshape(hidden_dim, num_heads, head_dim)
            loader.assign(dense.kernel, kernel)
            bias = loader.get_tensor(
                f"{prefix}.self_attn.{hf_proj}.bias"
            ).reshape(num_heads, head_dim)
            loader.assign(dense.bias, bias)
        loader.assign(
            attn.output_dense.kernel,
            loader.get_tensor(f"{prefix}.self_attn.out_proj.weight").T.reshape(
                num_heads, head_dim, hidden_dim
            ),
        )
        loader.assign(
            attn.output_dense.bias,
            loader.get_tensor(f"{prefix}.self_attn.out_proj.bias"),
        )
        loader.assign(
            block.layer_norm_2.gamma,
            loader.get_tensor(f"{prefix}.layer_norm2.weight"),
        )
        loader.assign(
            block.layer_norm_2.beta,
            loader.get_tensor(f"{prefix}.layer_norm2.bias"),
        )
        port_dense(loader, block.dense_1, f"{prefix}.mlp.fc1")
        port_dense(loader, block.dense_2, f"{prefix}.mlp.fc2")

    loader.assign(
        clip.layer_norm.gamma,
        loader.get_tensor("text_model.final_layer_norm.weight"),
    )
    loader.assign(
        clip.layer_norm.beta,
        loader.get_tensor("text_model.final_layer_norm.bias"),
    )
    loader.check_complete(
        clip,
        ignore=["text_projection.weight", "text_model.embeddings.position_ids"],
    )


def convert_t5_config(hf_t5_config):
    """Convert HF `T5Config` to `T5Encoder` kwargs."""
    ff_proj = hf_t5_config.get("feed_forward_proj", "relu")
    if ff_proj.startswith("gated-"):
        use_gated_activation = True
        activation = ff_proj[len("gated-") :]
    else:
        use_gated_activation = False
        activation = ff_proj
    return {
        "vocabulary_size": hf_t5_config["vocab_size"],
        "num_layers": hf_t5_config["num_layers"],
        "num_heads": hf_t5_config["num_heads"],
        "hidden_dim": hf_t5_config["d_model"],
        "intermediate_dim": hf_t5_config["d_ff"],
        "key_value_dim": hf_t5_config.get("d_kv"),
        "dropout": hf_t5_config.get("dropout_rate", 0.1),
        "activation": activation,
        "use_gated_activation": use_gated_activation,
        "layer_norm_epsilon": hf_t5_config.get("layer_norm_epsilon", 1e-6),
        "tie_embedding_weights": hf_t5_config.get("tie_word_embeddings", True),
    }


def convert_t5_weights(t5, loader):
    """Port HF `T5EncoderModel` weights into `T5Encoder`."""
    loader = CheckedLoader(loader)
    try:
        emb = loader.get_tensor("shared.weight")
    except Exception:
        emb = loader.get_tensor("encoder.embed_tokens.weight")
    loader.assign(t5.token_embedding.embeddings, emb)

    for i, block in enumerate(t5.encoder_transformer_layers):
        prefix = f"encoder.block.{i}"
        loader.assign(
            block.self_attention_layer_norm.weight,
            loader.get_tensor(f"{prefix}.layer.0.layer_norm.weight"),
        )
        attn = block.self_attention
        for keras_proj, hf_proj in (
            ("query_projector", "q"),
            ("key_projector", "k"),
            ("value_projector", "v"),
            ("output_projector", "o"),
        ):
            proj = getattr(attn, keras_proj)
            loader.assign(
                proj.kernel,
                loader.get_tensor(
                    f"{prefix}.layer.0.SelfAttention.{hf_proj}.weight"
                ).T,
            )
        if attn.use_relative_attention_bias:
            loader.assign(
                attn.relative_attention_bias,
                loader.get_tensor(
                    f"{prefix}.layer.0.SelfAttention."
                    "relative_attention_bias.weight"
                ),
            )
        loader.assign(
            block.layer_norm.weight,
            loader.get_tensor(f"{prefix}.layer.1.layer_norm.weight"),
        )
        if block.use_gated_activation:
            loader.assign(
                block.input_projector.kernel,
                loader.get_tensor(
                    f"{prefix}.layer.1.DenseReluDense.wi_0.weight"
                ).T,
            )
            loader.assign(
                block.gate_projector.kernel,
                loader.get_tensor(
                    f"{prefix}.layer.1.DenseReluDense.wi_1.weight"
                ).T,
            )
        else:
            loader.assign(
                block.input_projector.kernel,
                loader.get_tensor(
                    f"{prefix}.layer.1.DenseReluDense.wi.weight"
                ).T,
            )
        loader.assign(
            block.output_projector.kernel,
            loader.get_tensor(f"{prefix}.layer.1.DenseReluDense.wo.weight").T,
        )

    loader.assign(
        t5.encoder_layer_norm.weight,
        loader.get_tensor("encoder.final_layer_norm.weight"),
    )
    loader.check_complete(
        t5, ignore=["encoder.embed_tokens.weight", "shared.weight"]
    )


def _load_clip(loader, folder_name, keras_name, load_weights, dtype):
    comp_class = loader.component_class(folder_name)
    if comp_class not in CLIP_CLASSES:
        raise ValueError(
            f"`StableDiffusion3Backbone` needs a CLIP text encoder in "
            f"`{folder_name}`. Received: {comp_class!r}"
        )
    hf_config = load_json(loader.preset, f"{folder_name}/config.json")
    clip = CLIPTextEncoder(
        **convert_clip_config(hf_config), dtype=dtype, name=keras_name
    )
    if load_weights:
        loader.load_component_weights(folder_name, clip, convert_clip_weights)
    return clip


def _load_vae(loader, load_weights, dtype):
    hf_config = loader.load_component_config("vae", "AutoencoderKL")
    vae = VAEBackbone(
        **convert_vae_config(hf_config), dtype=dtype, name="vae"
    )
    if load_weights:
        loader.load_component_weights("vae", vae, convert_vae_weights)
    return vae


def _load_t5(loader, load_weights, dtype):
    hf_config = loader.load_component_config("text_encoder_3", "T5EncoderModel")
    t5 = T5Encoder(**convert_t5_config(hf_config), dtype=dtype, name="t5")
    if load_weights:
        loader.load_component_weights(
            "text_encoder_3", t5, convert_t5_weights
        )
    return t5


def load_components(loader, load_weights, **kwargs):
    """Load `vae`, `clip_l`, `clip_g`, optional `t5`, and scheduler settings."""
    dtype = kwargs.get("dtype")
    components = {}
    if "vae" not in kwargs:
        components["vae"] = _load_vae(loader, load_weights, dtype)
    if "clip_l" not in kwargs:
        components["clip_l"] = _load_clip(
            loader, "text_encoder", "clip_l", load_weights, dtype
        )
    if "clip_g" not in kwargs:
        components["clip_g"] = _load_clip(
            loader, "text_encoder_2", "clip_g", load_weights, dtype
        )
    if (
        "t5" not in kwargs
        and loader.component_class("text_encoder_3") == "T5EncoderModel"
    ):
        components["t5"] = _load_t5(loader, load_weights, dtype)
    if loader.has_component("scheduler"):
        sched_cfg = load_json(loader.preset, "scheduler/scheduler_config.json")
        if sched_cfg:
            if "num_train_timesteps" not in kwargs:
                components["num_train_timesteps"] = sched_cfg.get(
                    "num_train_timesteps", 1000
                )
            if "shift" not in kwargs:
                components["shift"] = sched_cfg.get("shift", 3.0)
    return components


def _port_clip_projection(projection_layer, loader):
    try:
        loader.get_tensor("text_projection.weight")
    except Exception:
        return
    loader.port_weight(
        projection_layer.dense.kernel,
        "text_projection.weight",
        hook_fn=lambda x, _: x.T,
    )


def convert_component_weights(backbone, loader, **kwargs):
    """Port CLIP `text_projection` weights into `backbone`'s projections."""
    if not isinstance(backbone, StableDiffusion3Backbone):
        return
    if "clip_l" not in kwargs and loader.has_component("text_encoder"):
        loader.load_component_weights(
            "text_encoder", backbone.clip_l_projection, _port_clip_projection
        )
    if "clip_g" not in kwargs and loader.has_component("text_encoder_2"):
        loader.load_component_weights(
            "text_encoder_2", backbone.clip_g_projection, _port_clip_projection
        )
