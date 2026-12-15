import re

import numpy as np

from keras_hub.src.models.moonshine.moonshine_backbone import MoonshineBackbone
from keras_hub.src.utils.preset_utils import check_file_exists
from keras_hub.src.utils.preset_utils import get_file
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = MoonshineBackbone


def convert_backbone_config(transformers_config):
    hidden_dim = transformers_config["hidden_size"]
    intermediate_dim = transformers_config["intermediate_size"]
    if intermediate_dim % hidden_dim == 0:
        ff_expansion = intermediate_dim // hidden_dim
    else:
        ff_expansion = intermediate_dim / hidden_dim

    rope_theta = transformers_config.get("rope_parameters", {}).get(
        "rope_theta"
    )
    if rope_theta is None:
        rope_theta = transformers_config.get("rope_theta", 10000.0)

    encoder_hidden_act = transformers_config.get("encoder_hidden_act", "gelu")
    decoder_hidden_act = transformers_config.get("decoder_hidden_act", "silu")

    return {
        "vocabulary_size": transformers_config["vocab_size"],
        "filter_dim": hidden_dim,
        "encoder_num_layers": transformers_config["encoder_num_hidden_layers"],
        "decoder_num_layers": transformers_config["decoder_num_hidden_layers"],
        "hidden_dim": hidden_dim,
        "intermediate_dim": intermediate_dim,
        "encoder_num_heads": transformers_config["encoder_num_attention_heads"],
        "decoder_num_heads": transformers_config["decoder_num_attention_heads"],
        "feedforward_expansion_factor": ff_expansion,
        "encoder_use_swiglu_activation": encoder_hidden_act == "silu",
        "decoder_use_swiglu_activation": decoder_hidden_act == "silu",
        "max_position_embeddings": transformers_config.get(
            "max_position_embeddings", 2048
        ),
        # Hugging Face only pads Q/K/V inside attention, keeping projection
        # weights and rotary dimensions unpadded.
        "pad_head_dim_to_multiple_of": None,
        "partial_rotary_factor": transformers_config.get(
            "partial_rotary_factor", 0.62
        ),
        "dropout": 0.0,
        "initializer_range": transformers_config.get("initializer_range", 0.02),
        "rope_theta": rope_theta,
        "attention_bias": transformers_config.get("attention_bias", False),
        "attention_dropout": transformers_config.get("attention_dropout", 0.0),
    }


def _qkv_kernel_hook(hf_tensor, keras_shape):
    return np.reshape(np.transpose(hf_tensor), keras_shape)


def _qkv_bias_hook(hf_tensor, keras_shape):
    return np.reshape(hf_tensor, keras_shape)


def _conv_kernel_hook(hf_tensor, _):
    # HF Conv1d weight is (out, in, k); Keras Conv1D kernel is (k, in, out).
    return np.transpose(hf_tensor, axes=(2, 1, 0))


def _port_attention_block(loader, attn_layer, hf_prefix):
    loader.port_weight(
        keras_variable=attn_layer._query_dense.kernel,
        hf_weight_key=f"{hf_prefix}.q_proj.weight",
        hook_fn=_qkv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=attn_layer._key_dense.kernel,
        hf_weight_key=f"{hf_prefix}.k_proj.weight",
        hook_fn=_qkv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=attn_layer._value_dense.kernel,
        hf_weight_key=f"{hf_prefix}.v_proj.weight",
        hook_fn=_qkv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=attn_layer._output_dense.kernel,
        hf_weight_key=f"{hf_prefix}.o_proj.weight",
        hook_fn=_qkv_kernel_hook,
    )
    if attn_layer._query_dense.bias is not None:
        loader.port_weight(
            keras_variable=attn_layer._query_dense.bias,
            hf_weight_key=f"{hf_prefix}.q_proj.bias",
            hook_fn=_qkv_bias_hook,
        )
    if attn_layer._key_dense.bias is not None:
        loader.port_weight(
            keras_variable=attn_layer._key_dense.bias,
            hf_weight_key=f"{hf_prefix}.k_proj.bias",
            hook_fn=_qkv_bias_hook,
        )
    if attn_layer._value_dense.bias is not None:
        loader.port_weight(
            keras_variable=attn_layer._value_dense.bias,
            hf_weight_key=f"{hf_prefix}.v_proj.bias",
            hook_fn=_qkv_bias_hook,
        )
    if attn_layer._output_dense.bias is not None:
        loader.port_weight(
            keras_variable=attn_layer._output_dense.bias,
            hf_weight_key=f"{hf_prefix}.o_proj.bias",
        )


def _port_mlp(loader, mlp_layer, hf_prefix):
    loader.port_weight(
        keras_variable=mlp_layer.dense_1.kernel,
        hf_weight_key=f"{hf_prefix}.fc1.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )
    loader.port_weight(
        keras_variable=mlp_layer.dense_1.bias,
        hf_weight_key=f"{hf_prefix}.fc1.bias",
    )
    loader.port_weight(
        keras_variable=mlp_layer.dense_2.kernel,
        hf_weight_key=f"{hf_prefix}.fc2.weight",
        hook_fn=lambda x, _: np.transpose(x),
    )
    loader.port_weight(
        keras_variable=mlp_layer.dense_2.bias,
        hf_weight_key=f"{hf_prefix}.fc2.bias",
    )


def convert_weights(backbone, loader, transformers_config):
    # Audio feature extractor.
    loader.port_weight(
        keras_variable=backbone.conv1.kernel,
        hf_weight_key="encoder.conv1.weight",
        hook_fn=_conv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=backbone.group_norm.gamma,
        hf_weight_key="encoder.groupnorm.weight",
    )
    loader.port_weight(
        keras_variable=backbone.group_norm.beta,
        hf_weight_key="encoder.groupnorm.bias",
    )
    loader.port_weight(
        keras_variable=backbone.conv2.kernel,
        hf_weight_key="encoder.conv2.weight",
        hook_fn=_conv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=backbone.conv2.bias,
        hf_weight_key="encoder.conv2.bias",
    )
    loader.port_weight(
        keras_variable=backbone.conv3.kernel,
        hf_weight_key="encoder.conv3.weight",
        hook_fn=_conv_kernel_hook,
    )
    loader.port_weight(
        keras_variable=backbone.conv3.bias,
        hf_weight_key="encoder.conv3.bias",
    )

    # Encoder blocks.
    for i, block in enumerate(backbone.encoder_blocks):
        hf_prefix = f"encoder.layers.{i}"
        loader.port_weight(
            keras_variable=block.self_attention_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.input_layernorm.weight",
        )
        _port_attention_block(
            loader, block.self_attention_layer, f"{hf_prefix}.self_attn"
        )
        loader.port_weight(
            keras_variable=block.feedforward_layer_norm.gamma,
            hf_weight_key=f"{hf_prefix}.post_attention_layernorm.weight",
        )
        _port_mlp(loader, block.feedforward, f"{hf_prefix}.mlp")

    loader.port_weight(
        keras_variable=backbone.encoder_final_layer_norm.gamma,
        hf_weight_key="encoder.layer_norm.weight",
    )

    # Decoder embeddings.
    loader.port_weight(
        keras_variable=backbone.token_embedding.embeddings,
        hf_weight_key="decoder.embed_tokens.weight",
    )

    # Decoder blocks.
    for i, block in enumerate(backbone.decoder_blocks):
        hf_prefix = f"decoder.layers.{i}"
        loader.port_weight(
            keras_variable=block.norm1.gamma,
            hf_weight_key=f"{hf_prefix}.input_layernorm.weight",
        )
        _port_attention_block(
            loader, block.self_attention, f"{hf_prefix}.self_attn"
        )
        loader.port_weight(
            keras_variable=block.norm2.gamma,
            hf_weight_key=f"{hf_prefix}.post_attention_layernorm.weight",
        )
        _port_attention_block(
            loader, block.cross_attention, f"{hf_prefix}.encoder_attn"
        )
        loader.port_weight(
            keras_variable=block.norm3.gamma,
            hf_weight_key=f"{hf_prefix}.final_layernorm.weight",
        )
        _port_mlp(loader, block.ff, f"{hf_prefix}.mlp")

    loader.port_weight(
        keras_variable=backbone.decoder_post_norm.gamma,
        hf_weight_key="decoder.norm.weight",
    )


def _build_sentencepiece_proto(tokenizer_config):
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

    vocab = dict(tokenizer_config["model"]["vocab"])
    merges = list(tokenizer_config["model"]["merges"])

    if merges and isinstance(merges[0], list) and len(merges[0]) == 2:
        merges = [" ".join(m) for m in merges]

    special_token_strings = set()
    for token_info in tokenizer_config.get("added_tokens", []):
        content = token_info["content"]
        vocab[content] = token_info["id"]
        if token_info.get("special", False):
            special_token_strings.add(content)

    merge_result_rank = {}
    for rank, rule in enumerate(merges):
        parts = rule.split(" ", 1)
        if len(parts) == 2:
            merge_result_rank[parts[0] + parts[1]] = rank

    byte_re = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
    has_byte_fallback = sum(1 for t in vocab if byte_re.match(t)) == 256

    model_proto = sp_pb2.ModelProto()
    ts = model_proto.trainer_spec
    ts.model_type = sp_pb2.TrainerSpec.BPE
    ts.vocab_size = len(vocab)
    ts.byte_fallback = has_byte_fallback
    ts.unk_id = vocab.get("<unk>", 0)
    ts.bos_id = vocab.get("<s>", 1)
    ts.eos_id = vocab.get("</s>", 2)
    ts.pad_id = -1

    ns = model_proto.normalizer_spec
    ns.name = "identity"
    ns.add_dummy_prefix = True
    ns.escape_whitespaces = True
    ns.remove_extra_whitespaces = False

    dns = model_proto.denormalizer_spec
    dns.add_dummy_prefix = True
    dns.escape_whitespaces = True
    dns.remove_extra_whitespaces = False

    base_score = -float(len(merges) + 1)

    for token_str, token_id in sorted(vocab.items(), key=lambda kv: kv[1]):
        piece = model_proto.pieces.add()
        if not token_str:
            piece.piece = f"<unused_{token_id}>"
            piece.type = sp_pb2.ModelProto.SentencePiece.UNUSED
            piece.score = 0.0
            continue
        piece.piece = token_str
        if token_str == "<unk>":
            piece.type = sp_pb2.ModelProto.SentencePiece.UNKNOWN
            piece.score = 0.0
        elif byte_re.match(token_str):
            piece.type = sp_pb2.ModelProto.SentencePiece.BYTE
            piece.score = 0.0
        elif token_str in special_token_strings:
            piece.type = sp_pb2.ModelProto.SentencePiece.USER_DEFINED
            piece.score = 0.0
        elif token_str in merge_result_rank:
            piece.type = sp_pb2.ModelProto.SentencePiece.NORMAL
            piece.score = -float(merge_result_rank[token_str])
        else:
            piece.type = sp_pb2.ModelProto.SentencePiece.NORMAL
            piece.score = base_score

    return model_proto.SerializeToString()


def convert_tokenizer(cls, preset, **kwargs):
    if check_file_exists(preset, "tokenizer.model"):
        proto = get_file(preset, "tokenizer.model")
        return cls(proto=proto, **kwargs)
    tokenizer_config = load_json(preset, "tokenizer.json")
    proto_bytes = _build_sentencepiece_proto(tokenizer_config)
    return cls(proto=proto_bytes, **kwargs)


def load_audio_converter_config(preset, transformers_config):
    if not check_file_exists(preset, "preprocessor_config.json"):
        return {}
    preprocessor_config = load_json(preset, "preprocessor_config.json")
    return {
        "sampling_rate": preprocessor_config.get("sampling_rate", 16000),
        "padding_value": preprocessor_config.get("padding_value", 0.0),
        "do_normalize": preprocessor_config.get("do_normalize", False),
    }
