import numpy as np

from keras_hub.src.models.opt.opt_backbone import OPTBackbone
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = OPTBackbone


def convert_backbone_config(transformers_config):
    return {
        "vocabulary_size": transformers_config["vocab_size"],
        "num_layers": transformers_config["num_hidden_layers"],
        "num_heads": transformers_config["num_attention_heads"],
        "hidden_dim": transformers_config["hidden_size"],
        "intermediate_dim": transformers_config["ffn_dim"],
        "dropout": transformers_config.get("dropout", 0.1),
        "max_sequence_length": transformers_config.get(
            "max_position_embeddings", 2048
        ),
    }


def convert_weights(backbone, loader, transformers_config):
    def transpose_and_reshape(x, shape):
        return np.reshape(np.transpose(x), shape)

    # Embeddings.
    loader.port_weight(
        keras_variable=backbone.embeddings.token_embedding.embeddings,
        hf_weight_key="decoder.embed_tokens.weight",
    )
    loader.port_weight(
        keras_variable=backbone.embeddings.position_embedding.position_embeddings,  # noqa: E501
        hf_weight_key="decoder.embed_positions.weight",
        hook_fn=lambda hf_tensor, _: hf_tensor[2:, :],
    )

    # Decoder layers.
    for i in range(backbone.num_layers):
        layer = backbone.transformer_layers[i]
        hf_prefix = f"decoder.layers.{i}"

        loader.port_weight(
            keras_variable=layer._self_attention_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.self_attn_layer_norm.weight",
        )
        loader.port_weight(
            keras_variable=layer._self_attention_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.self_attn_layer_norm.bias",
        )

        attn = layer._self_attention_layer
        for proj, dense in (
            ("q_proj", attn._query_dense),
            ("k_proj", attn._key_dense),
            ("v_proj", attn._value_dense),
        ):
            loader.port_weight(
                keras_variable=dense.kernel,
                hf_weight_key=f"{hf_prefix}.self_attn.{proj}.weight",
                hook_fn=transpose_and_reshape,
            )
            loader.port_weight(
                keras_variable=dense.bias,
                hf_weight_key=f"{hf_prefix}.self_attn.{proj}.bias",
                hook_fn=lambda hf_tensor, shape: np.reshape(hf_tensor, shape),
            )
        loader.port_weight(
            keras_variable=attn._output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.self_attn.out_proj.weight",
            hook_fn=transpose_and_reshape,
        )
        loader.port_weight(
            keras_variable=attn._output_dense.bias,
            hf_weight_key=f"{hf_prefix}.self_attn.out_proj.bias",
        )

        loader.port_weight(
            keras_variable=layer._feedforward_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.final_layer_norm.weight",
        )
        loader.port_weight(
            keras_variable=layer._feedforward_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.final_layer_norm.bias",
        )
        loader.port_weight(
            keras_variable=layer._feedforward_intermediate_dense.kernel,
            hf_weight_key=f"{hf_prefix}.fc1.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=layer._feedforward_intermediate_dense.bias,
            hf_weight_key=f"{hf_prefix}.fc1.bias",
        )
        loader.port_weight(
            keras_variable=layer._feedforward_output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.fc2.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=layer._feedforward_output_dense.bias,
            hf_weight_key=f"{hf_prefix}.fc2.bias",
        )

    # Final layer norm.
    if loader.has_tensor("decoder.final_layer_norm.weight"):
        loader.port_weight(
            keras_variable=backbone.layer_norm.gamma,
            hf_weight_key="decoder.final_layer_norm.weight",
        )
        loader.port_weight(
            keras_variable=backbone.layer_norm.beta,
            hf_weight_key="decoder.final_layer_norm.bias",
        )


def convert_tokenizer(cls, preset, **kwargs):
    if check_file_exists(preset, "vocab.json") and check_file_exists(
        preset, "merges.txt"
    ):
        return cls(
            vocabulary=get_file(preset, "vocab.json"),
            merges=get_file(preset, "merges.txt"),
            **kwargs,
        )
    tokenizer_config = load_json(preset, "tokenizer.json")
    vocab = dict(tokenizer_config["model"]["vocab"])
    added_tokens = tokenizer_config.get("added_tokens", [])
    for token in added_tokens:
        vocab[token["content"]] = token["id"]
    merges = [
        " ".join(m) if isinstance(m, list) else m
        for m in tokenizer_config["model"]["merges"]
    ]
    unsplittable = [token["content"] for token in added_tokens]
    return cls(
        vocabulary=vocab,
        merges=merges,
        unsplittable_tokens=unsplittable or None,
        **kwargs,
    )
