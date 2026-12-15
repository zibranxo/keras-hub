import numpy as np

from keras_hub.src.models.electra.electra_backbone import ElectraBackbone
from keras_hub.src.utils.preset_utils import HF_TOKENIZER_CONFIG_FILE
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = ElectraBackbone


def convert_backbone_config(transformers_config):
    hidden_dim = transformers_config["hidden_size"]
    return {
        "vocab_size": transformers_config["vocab_size"],
        "num_layers": transformers_config["num_hidden_layers"],
        "num_heads": transformers_config["num_attention_heads"],
        "hidden_dim": hidden_dim,
        "embedding_dim": transformers_config.get("embedding_size", hidden_dim),
        "intermediate_dim": transformers_config["intermediate_size"],
        "dropout": transformers_config.get("hidden_dropout_prob", 0.1),
        "max_sequence_length": transformers_config.get(
            "max_position_embeddings", 512
        ),
        "num_segments": transformers_config.get("type_vocab_size", 2),
    }


def convert_weights(backbone, loader, transformers_config):
    if loader.has_tensor("embeddings.LayerNorm.gamma"):
        ln_gamma, ln_beta = "gamma", "beta"
    else:
        ln_gamma, ln_beta = "weight", "bias"

    # Embedding layers.
    loader.port_weight(
        keras_variable=backbone.get_layer("token_embedding").embeddings,
        hf_weight_key="embeddings.word_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.get_layer(
            "position_embedding"
        ).position_embeddings,
        hf_weight_key="embeddings.position_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.get_layer("segment_embedding").embeddings,
        hf_weight_key="embeddings.token_type_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.get_layer("embeddings_layer_norm").beta,
        hf_weight_key=f"embeddings.LayerNorm.{ln_beta}",
    )
    loader.port_weight(
        keras_variable=backbone.get_layer("embeddings_layer_norm").gamma,
        hf_weight_key=f"embeddings.LayerNorm.{ln_gamma}",
    )
    if backbone.hidden_dim != backbone.embedding_dim:
        loader.port_weight(
            keras_variable=backbone.get_layer("embeddings_projection").kernel,
            hf_weight_key="embeddings_project.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=backbone.get_layer("embeddings_projection").bias,
            hf_weight_key="embeddings_project.bias",
        )

    def transpose_and_reshape(x, shape):
        return np.reshape(np.transpose(x), shape)

    # Attention blocks.
    for i in range(backbone.num_layers):
        block = backbone.get_layer(f"transformer_layer_{i}")
        attn = block._self_attention_layer
        hf_prefix = f"encoder.layer.{i}"

        loader.port_weight(
            keras_variable=attn.query_dense.kernel,
            hf_weight_key=f"{hf_prefix}.attention.self.query.weight",
            hook_fn=transpose_and_reshape,
        )
        loader.port_weight(
            keras_variable=attn.query_dense.bias,
            hf_weight_key=f"{hf_prefix}.attention.self.query.bias",
            hook_fn=lambda hf_tensor, shape: np.reshape(hf_tensor, shape),
        )
        loader.port_weight(
            keras_variable=attn.key_dense.kernel,
            hf_weight_key=f"{hf_prefix}.attention.self.key.weight",
            hook_fn=transpose_and_reshape,
        )
        loader.port_weight(
            keras_variable=attn.key_dense.bias,
            hf_weight_key=f"{hf_prefix}.attention.self.key.bias",
            hook_fn=lambda hf_tensor, shape: np.reshape(hf_tensor, shape),
        )
        loader.port_weight(
            keras_variable=attn.value_dense.kernel,
            hf_weight_key=f"{hf_prefix}.attention.self.value.weight",
            hook_fn=transpose_and_reshape,
        )
        loader.port_weight(
            keras_variable=attn.value_dense.bias,
            hf_weight_key=f"{hf_prefix}.attention.self.value.bias",
            hook_fn=lambda hf_tensor, shape: np.reshape(hf_tensor, shape),
        )
        loader.port_weight(
            keras_variable=attn.output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.attention.output.dense.weight",
            hook_fn=transpose_and_reshape,
        )
        loader.port_weight(
            keras_variable=attn.output_dense.bias,
            hf_weight_key=f"{hf_prefix}.attention.output.dense.bias",
            hook_fn=lambda hf_tensor, shape: np.reshape(hf_tensor, shape),
        )
        loader.port_weight(
            keras_variable=block._self_attention_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.attention.output.LayerNorm.{ln_beta}",
        )
        loader.port_weight(
            keras_variable=block._self_attention_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.attention.output.LayerNorm.{ln_gamma}",
        )

        # MLP layers.
        loader.port_weight(
            keras_variable=block._feedforward_intermediate_dense.kernel,
            hf_weight_key=f"{hf_prefix}.intermediate.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=block._feedforward_intermediate_dense.bias,
            hf_weight_key=f"{hf_prefix}.intermediate.dense.bias",
        )
        loader.port_weight(
            keras_variable=block._feedforward_output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.output.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=block._feedforward_output_dense.bias,
            hf_weight_key=f"{hf_prefix}.output.dense.bias",
        )
        loader.port_weight(
            keras_variable=block._feedforward_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.output.LayerNorm.{ln_beta}",
        )
        loader.port_weight(
            keras_variable=block._feedforward_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.output.LayerNorm.{ln_gamma}",
        )

    if loader.has_tensor("pooler.dense.weight"):
        loader.port_weight(
            keras_variable=backbone.get_layer("pooled_dense").kernel,
            hf_weight_key="pooler.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=backbone.get_layer("pooled_dense").bias,
            hf_weight_key="pooler.dense.bias",
        )


def convert_tokenizer(cls, preset, **kwargs):
    lowercase = False
    if check_file_exists(preset, HF_TOKENIZER_CONFIG_FILE):
        transformers_config = load_json(preset, HF_TOKENIZER_CONFIG_FILE)
        lowercase = transformers_config.get("do_lower_case", False)
    return cls(
        get_file(preset, "vocab.txt"),
        lowercase=lowercase,
        **kwargs,
    )
