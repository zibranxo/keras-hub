import numpy as np

from keras_hub.src.models.f_net.f_net_backbone import FNetBackbone
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file

backbone_cls = FNetBackbone


def convert_backbone_config(transformers_config):
    return {
        "vocabulary_size": transformers_config["vocab_size"],
        "num_layers": transformers_config["num_hidden_layers"],
        "hidden_dim": transformers_config["hidden_size"],
        "intermediate_dim": transformers_config["intermediate_size"],
        "dropout": transformers_config.get("hidden_dropout_prob", 0.1),
        "max_sequence_length": transformers_config.get(
            "max_position_embeddings", 512
        ),
        "num_segments": transformers_config.get("type_vocab_size", 4),
    }


def convert_weights(backbone, loader, transformers_config):
    # Embedding layers.
    loader.port_weight(
        keras_variable=backbone.token_embedding.embeddings,
        hf_weight_key="embeddings.word_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.position_embedding.position_embeddings,
        hf_weight_key="embeddings.position_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.segment_embedding.embeddings,
        hf_weight_key="embeddings.token_type_embeddings.weight",
    )
    loader.port_weight(
        keras_variable=backbone.embeddings_layer_norm.gamma,
        hf_weight_key="embeddings.LayerNorm.weight",
    )
    loader.port_weight(
        keras_variable=backbone.embeddings_layer_norm.beta,
        hf_weight_key="embeddings.LayerNorm.bias",
    )
    loader.port_weight(
        keras_variable=backbone.embedding_projection.kernel,
        hf_weight_key="embeddings.projection.weight",
        hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
    )
    loader.port_weight(
        keras_variable=backbone.embedding_projection.bias,
        hf_weight_key="embeddings.projection.bias",
    )

    # FNet encoder blocks.
    for i in range(backbone.num_layers):
        layer = backbone.get_layer(f"f_net_layer_{i}")
        hf_prefix = f"encoder.layer.{i}"

        loader.port_weight(
            keras_variable=layer._mixing_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.fourier.output.LayerNorm.weight",
        )
        loader.port_weight(
            keras_variable=layer._mixing_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.fourier.output.LayerNorm.bias",
        )
        loader.port_weight(
            keras_variable=layer._intermediate_dense.kernel,
            hf_weight_key=f"{hf_prefix}.intermediate.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=layer._intermediate_dense.bias,
            hf_weight_key=f"{hf_prefix}.intermediate.dense.bias",
        )
        loader.port_weight(
            keras_variable=layer._output_dense.kernel,
            hf_weight_key=f"{hf_prefix}.output.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=layer._output_dense.bias,
            hf_weight_key=f"{hf_prefix}.output.dense.bias",
        )
        loader.port_weight(
            keras_variable=layer._output_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.output.LayerNorm.weight",
        )
        loader.port_weight(
            keras_variable=layer._output_layer_norm.beta,
            hf_weight_key=f"{hf_prefix}.output.LayerNorm.bias",
        )

    if loader.has_tensor("pooler.dense.weight"):
        loader.port_weight(
            keras_variable=backbone.pooled_dense.kernel,
            hf_weight_key="pooler.dense.weight",
            hook_fn=lambda hf_tensor, _: np.transpose(hf_tensor, axes=(1, 0)),
        )
        loader.port_weight(
            keras_variable=backbone.pooled_dense.bias,
            hf_weight_key="pooler.dense.bias",
        )


def convert_tokenizer(cls, preset, **kwargs):
    if check_file_exists(preset, "spiece.model"):
        return cls(get_file(preset, "spiece.model"), **kwargs)
    return cls(get_file(preset, "tokenizer.model"), **kwargs)
