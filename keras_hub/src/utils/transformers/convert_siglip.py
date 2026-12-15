import numpy as np

from keras_hub.src.models.siglip.siglip_backbone import SigLIPBackbone
from keras_hub.src.models.siglip.siglip_text_encoder import SigLIPTextEncoder
from keras_hub.src.models.siglip.siglip_vision_encoder import (
    SigLIPVisionEncoder,
)
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = SigLIPBackbone


def _map_activation(hidden_act):
    if hidden_act in ("gelu_pytorch_tanh", "gelu_new"):
        return "gelu_approximate"
    return hidden_act


def convert_backbone_config(transformers_config):
    vision_config = transformers_config.get("vision_config", {})
    text_config = transformers_config.get("text_config", {})

    image_size = vision_config.get("image_size", 224)
    vision_encoder = SigLIPVisionEncoder(
        patch_size=vision_config.get("patch_size", 16),
        hidden_dim=vision_config.get("hidden_size", 768),
        num_layers=vision_config.get("num_hidden_layers", 12),
        num_heads=vision_config.get("num_attention_heads", 12),
        intermediate_dim=vision_config.get("intermediate_size", 3072),
        intermediate_activation=_map_activation(
            vision_config.get("hidden_act", "gelu_pytorch_tanh")
        ),
        layer_norm_epsilon=vision_config.get("layer_norm_eps", 1e-6),
        image_shape=(image_size, image_size, 3),
    )

    text_hidden_dim = text_config.get("hidden_size", 768)
    text_encoder = SigLIPTextEncoder(
        vocabulary_size=text_config.get("vocab_size", 32000),
        embedding_dim=text_hidden_dim,
        hidden_dim=text_hidden_dim,
        num_layers=text_config.get("num_hidden_layers", 12),
        num_heads=text_config.get("num_attention_heads", 12),
        intermediate_dim=text_config.get("intermediate_size", 3072),
        intermediate_activation=_map_activation(
            text_config.get("hidden_act", "gelu_pytorch_tanh")
        ),
        layer_norm_epsilon=text_config.get("layer_norm_eps", 1e-6),
        max_sequence_length=text_config.get("max_position_embeddings", 64),
        projection_dim=text_config.get("projection_size", text_hidden_dim),
    )

    return {
        "vision_encoder": vision_encoder,
        "text_encoder": text_encoder,
    }


def convert_weights(backbone, loader, transformers_config):
    def port_ln(keras_ln, hf_prefix):
        loader.port_weight(keras_ln.gamma, f"{hf_prefix}.weight")
        loader.port_weight(keras_ln.beta, f"{hf_prefix}.bias")

    def port_dense(keras_dense, hf_prefix):
        loader.port_weight(
            keras_dense.kernel,
            f"{hf_prefix}.weight",
            hook_fn=lambda x, _: np.transpose(x),
        )
        if keras_dense.bias is not None:
            loader.port_weight(keras_dense.bias, f"{hf_prefix}.bias")

    def port_mha(keras_mha, hf_prefix, num_heads, hidden_dim):
        head_dim = hidden_dim // num_heads
        for proj, dense in (
            ("q_proj", keras_mha.query_dense),
            ("k_proj", keras_mha.key_dense),
            ("v_proj", keras_mha.value_dense),
        ):
            loader.port_weight(
                dense.kernel,
                f"{hf_prefix}.{proj}.weight",
                hook_fn=lambda x, _: np.reshape(
                    x.T, (hidden_dim, num_heads, head_dim)
                ),
            )
            loader.port_weight(
                dense.bias,
                f"{hf_prefix}.{proj}.bias",
                hook_fn=lambda x, _: np.reshape(x, (num_heads, head_dim)),
            )
        loader.port_weight(
            keras_mha.output_dense.kernel,
            f"{hf_prefix}.out_proj.weight",
            hook_fn=lambda x, _: np.reshape(
                x.T, (num_heads, head_dim, hidden_dim)
            ),
        )
        loader.port_weight(
            keras_mha.output_dense.bias,
            f"{hf_prefix}.out_proj.bias",
        )

    def port_encoder_layers(encoder_layers, hf_prefix):
        for i, block in enumerate(encoder_layers):
            layer_prefix = f"{hf_prefix}.{i}"
            port_ln(block.layer_norm1, f"{layer_prefix}.layer_norm1")
            port_mha(
                block.self_attn,
                f"{layer_prefix}.self_attn",
                block.num_heads,
                block.hidden_dim,
            )
            port_ln(block.layer_norm2, f"{layer_prefix}.layer_norm2")
            port_dense(block.mlp.fc1, f"{layer_prefix}.mlp.fc1")
            port_dense(block.mlp.fc2, f"{layer_prefix}.mlp.fc2")

    # SigLIP head.
    loader.port_weight(
        backbone.siglip_head.logit_scale,
        "logit_scale",
        hook_fn=lambda x, shape: np.reshape(x, shape),
    )
    loader.port_weight(
        backbone.siglip_head.logit_bias,
        "logit_bias",
        hook_fn=lambda x, shape: np.reshape(x, shape),
    )

    # Vision encoder.
    vision = backbone.vision_encoder
    loader.port_weight(
        vision.embedding.patch_embedding.kernel,
        "vision_model.embeddings.patch_embedding.weight",
        hook_fn=lambda x, _: np.transpose(x, (2, 3, 1, 0)),
    )
    loader.port_weight(
        vision.embedding.patch_embedding.bias,
        "vision_model.embeddings.patch_embedding.bias",
    )
    loader.port_weight(
        vision.embedding.position_embedding.embeddings,
        "vision_model.embeddings.position_embedding.weight",
    )
    port_encoder_layers(vision.encoder_layers, "vision_model.encoder.layers")
    port_ln(vision.post_layer_norm, "vision_model.post_layernorm")

    # Vision MAP pooling head.
    head = vision.head
    loader.port_weight(head.probe, "vision_model.head.probe")
    v_heads = head.num_heads
    v_hidden = head.hidden_dim
    v_head_dim = v_hidden // v_heads
    for idx, dense in enumerate(
        (
            head.attention.query_dense,
            head.attention.key_dense,
            head.attention.value_dense,
        )
    ):
        loader.port_weight(
            dense.kernel,
            "vision_model.head.attention.in_proj_weight",
            hook_fn=lambda x, _, part=idx: np.reshape(
                np.split(x, 3, axis=0)[part].T,
                (v_hidden, v_heads, v_head_dim),
            ),
        )
        loader.port_weight(
            dense.bias,
            "vision_model.head.attention.in_proj_bias",
            hook_fn=lambda x, _, part=idx: np.reshape(
                np.split(x, 3, axis=0)[part],
                (v_heads, v_head_dim),
            ),
        )
    loader.port_weight(
        head.attention.output_dense.kernel,
        "vision_model.head.attention.out_proj.weight",
        hook_fn=lambda x, _: np.reshape(x.T, (v_heads, v_head_dim, v_hidden)),
    )
    loader.port_weight(
        head.attention.output_dense.bias,
        "vision_model.head.attention.out_proj.bias",
    )
    port_ln(head.layer_norm, "vision_model.head.layernorm")
    port_dense(head.mlp.fc1, "vision_model.head.mlp.fc1")
    port_dense(head.mlp.fc2, "vision_model.head.mlp.fc2")

    # Text encoder.
    text = backbone.text_encoder
    loader.port_weight(
        text.embedding.token_embedding.embeddings,
        "text_model.embeddings.token_embedding.weight",
    )
    loader.port_weight(
        text.embedding.position_embedding.embeddings,
        "text_model.embeddings.position_embedding.weight",
    )
    port_encoder_layers(text.encoder_layers, "text_model.encoder.layers")
    port_ln(text.post_layer_norm, "text_model.final_layer_norm")
    port_dense(text.head, "text_model.head")


def convert_tokenizer(cls, preset, **kwargs):
    if check_file_exists(preset, "spiece.model"):
        return cls(get_file(preset, "spiece.model"), **kwargs)
    return cls(get_file(preset, "tokenizer.model"), **kwargs)


def load_image_converter_config(preset, transformers_config):
    if not check_file_exists(preset, "preprocessor_config.json"):
        return None
    preprocessor_config = load_json(preset, "preprocessor_config.json")
    mean = preprocessor_config.get("image_mean", [0.5, 0.5, 0.5])
    std = preprocessor_config.get("image_std", [0.5, 0.5, 0.5])
    rescale_factor = preprocessor_config.get("rescale_factor", 1.0 / 255.0)
    scale = [rescale_factor / s for s in std]
    offset = [-m / s for m, s in zip(mean, std)]
    vision_config = transformers_config.get("vision_config", {})
    size = preprocessor_config.get("size", {})
    image_size = size.get("height", vision_config.get("image_size", 224))
    resample = preprocessor_config.get("resample", 3)
    interpolation = "bicubic" if resample == 3 else "bilinear"
    return {
        "image_size": (image_size, image_size),
        "scale": scale,
        "offset": offset,
        "interpolation": interpolation,
    }


def load_preprocessor_config(preset, transformers_config):
    text_config = transformers_config.get("text_config", {})
    max_len = text_config.get("max_position_embeddings")
    if max_len is not None:
        return {"sequence_length": max_len}
    return {}
