import numpy as np

from keras_hub.src.models.d_fine.d_fine_backbone import DFineBackbone
from keras_hub.src.models.hgnetv2.hgnetv2_backbone import HGNetV2Backbone
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = DFineBackbone


def convert_task_config(transformers_config):
    num_classes = len(transformers_config.get("id2label", {}))
    if not num_classes:
        num_classes = transformers_config.get("num_labels", 80)
    return {"num_classes": num_classes}


def load_image_converter_config(preset, transformers_config):
    preprocessor_config = load_json(preset, "preprocessor_config.json")
    if preprocessor_config is None:
        return None

    do_rescale = preprocessor_config.get("do_rescale", True)
    rescale_factor = preprocessor_config.get("rescale_factor", 1.0 / 255.0)
    do_normalize = preprocessor_config.get("do_normalize", False)

    if do_normalize:
        mean = preprocessor_config.get("image_mean", [0.485, 0.456, 0.406])
        std = preprocessor_config.get("image_std", [0.229, 0.224, 0.225])
        base = rescale_factor if do_rescale else 1.0
        scale = [base / s for s in std]
        offset = [-m / s for m, s in zip(mean, std)]
    else:
        scale = rescale_factor if do_rescale else None
        offset = None

    size = preprocessor_config.get("size", {"height": 640, "width": 640})
    if isinstance(size, dict):
        image_size = (size.get("height", 640), size.get("width", 640))
    else:
        image_size = (int(size), int(size))

    resample = preprocessor_config.get("resample", 2)
    interpolation = "bicubic" if resample == 3 else "bilinear"

    return {
        "image_size": image_size,
        "scale": scale,
        "offset": offset,
        "interpolation": interpolation,
        "crop_to_aspect_ratio": False,
    }


def _resolve_image_size(transformers_config):
    image_size = (
        transformers_config.get("anchor_image_size")
        or transformers_config.get("eval_size")
        or (640, 640)
    )
    if isinstance(image_size, int):
        return (image_size, image_size)
    return (int(image_size[0]), int(image_size[1]))


def convert_backbone_config(transformers_config):
    bcfg = transformers_config.get("backbone_config")
    if not bcfg:
        raise ValueError(
            "Expected `backbone_config` in D-FINE transformers config."
        )
    if bcfg.get("model_type") != "hgnet_v2":
        raise ValueError(
            "Only `hgnet_v2` backbones are supported for D-FINE conversion. "
            f"Received: {bcfg.get('model_type')}"
        )

    image_size = _resolve_image_size(transformers_config)
    image_shape = (image_size[0], image_size[1], 3)

    stackwise_stage_filters = [
        [in_ch, mid_ch, out_ch, num_blocks, num_layers, kernel_size]
        for in_ch, mid_ch, out_ch, num_blocks, num_layers, kernel_size in zip(
            bcfg["stage_in_channels"],
            bcfg["stage_mid_channels"],
            bcfg["stage_out_channels"],
            bcfg["stage_num_blocks"],
            bcfg["stage_numb_of_layers"],
            bcfg["stage_kernel_size"],
        )
    ]
    hgnetv2_backbone = HGNetV2Backbone(
        depths=bcfg["depths"],
        embedding_size=bcfg["embedding_size"],
        hidden_sizes=bcfg["hidden_sizes"],
        stem_channels=bcfg["stem_channels"],
        hidden_act=bcfg.get("hidden_act", "relu"),
        use_learnable_affine_block=bcfg.get(
            "use_learnable_affine_block", False
        ),
        stackwise_stage_filters=stackwise_stage_filters,
        apply_downsample=bcfg["stage_downsample"],
        use_lightweight_conv_block=bcfg["stage_light_block"],
        image_shape=image_shape,
        out_features=bcfg.get("out_features"),
    )

    num_labels = len(transformers_config.get("id2label", {}))
    if not num_labels:
        num_labels = transformers_config.get("num_labels", 80)

    return {
        "backbone": hgnetv2_backbone,
        "decoder_in_channels": transformers_config["decoder_in_channels"],
        "encoder_hidden_dim": transformers_config["encoder_hidden_dim"],
        "num_labels": num_labels,
        "num_denoising": transformers_config.get("num_denoising", 100),
        "learn_initial_query": transformers_config.get(
            "learn_initial_query", False
        ),
        "num_queries": transformers_config.get("num_queries", 300),
        "anchor_image_size": image_size,
        "feat_strides": transformers_config["feat_strides"],
        "num_feature_levels": transformers_config["num_feature_levels"],
        "hidden_dim": transformers_config["d_model"],
        "encoder_in_channels": transformers_config["encoder_in_channels"],
        "encode_proj_layers": transformers_config["encode_proj_layers"],
        "num_attention_heads": transformers_config.get(
            "encoder_attention_heads", 8
        ),
        "encoder_ffn_dim": transformers_config.get("encoder_ffn_dim", 1024),
        "num_encoder_layers": transformers_config.get("encoder_layers", 1),
        "hidden_expansion": transformers_config.get("hidden_expansion", 1.0),
        "depth_multiplier": transformers_config.get("depth_mult", 1.0),
        "eval_idx": transformers_config.get("eval_idx", -1),
        "num_decoder_layers": transformers_config["decoder_layers"],
        "decoder_attention_heads": transformers_config.get(
            "decoder_attention_heads", 8
        ),
        "decoder_ffn_dim": transformers_config.get("decoder_ffn_dim", 1024),
        "decoder_n_points": transformers_config["decoder_n_points"],
        "lqe_hidden_dim": transformers_config.get("lqe_hidden_dim", 64),
        "num_lqe_layers": transformers_config.get("lqe_layers", 2),
        "decoder_method": transformers_config.get("decoder_method", "default"),
        "label_noise_ratio": transformers_config.get("label_noise_ratio", 0.5),
        "box_noise_scale": transformers_config.get("box_noise_scale", 1.0),
        "image_shape": image_shape,
        "out_features": bcfg.get("out_features"),
    }


def convert_weights(backbone, loader, transformers_config):
    def port_conv2d(conv_layer, hf_key):
        loader.port_weight(
            conv_layer.kernel,
            f"{hf_key}.weight",
            hook_fn=lambda x, _: np.transpose(x, (2, 3, 1, 0)),
        )
        if conv_layer.bias is not None:
            loader.port_weight(conv_layer.bias, f"{hf_key}.bias")

    def port_bn(bn_layer, hf_key):
        loader.port_weight(bn_layer.gamma, f"{hf_key}.weight")
        loader.port_weight(bn_layer.beta, f"{hf_key}.bias")
        loader.port_weight(bn_layer.moving_mean, f"{hf_key}.running_mean")
        loader.port_weight(bn_layer.moving_variance, f"{hf_key}.running_var")

    def port_dense(dense_layer, hf_key):
        loader.port_weight(
            dense_layer.kernel,
            f"{hf_key}.weight",
            hook_fn=lambda x, _: x.T,
        )
        if dense_layer.bias is not None:
            loader.port_weight(dense_layer.bias, f"{hf_key}.bias")

    def port_ln(ln_layer, hf_key):
        loader.port_weight(ln_layer.gamma, f"{hf_key}.weight")
        loader.port_weight(ln_layer.beta, f"{hf_key}.bias")

    def port_hgnet_conv(conv_block, hf_key):
        port_conv2d(conv_block.convolution, f"{hf_key}.convolution")
        port_bn(conv_block.normalization, f"{hf_key}.normalization")
        if hasattr(conv_block.lab, "scale"):
            loader.port_weight(
                conv_block.lab.scale,
                f"{hf_key}.lab.scale",
                hook_fn=lambda x, s: np.reshape(x, s),
            )
            loader.port_weight(
                conv_block.lab.bias,
                f"{hf_key}.lab.bias",
                hook_fn=lambda x, s: np.reshape(x, s),
            )

    def port_dfine_conv_norm(layer, hf_key):
        port_conv2d(layer.convolution, f"{hf_key}.conv")
        port_bn(layer.normalization, f"{hf_key}.norm")

    def port_mlp(mlp_layer, hf_key):
        for i, dense in enumerate(mlp_layer.dense_layers):
            port_dense(dense, f"{hf_key}.layers.{i}")

    def port_csp_rep_elan4(block, hf_key):
        port_dfine_conv_norm(block.conv1, f"{hf_key}.conv1")
        port_dfine_conv_norm(block.conv2, f"{hf_key}.conv2")
        port_dfine_conv_norm(block.conv3, f"{hf_key}.conv3")
        port_dfine_conv_norm(block.conv4, f"{hf_key}.conv4")
        for csp_name in ("csp_rep1", "csp_rep2"):
            csp = getattr(block, csp_name)
            csp_key = f"{hf_key}.{csp_name}"
            port_dfine_conv_norm(csp.conv1, f"{csp_key}.conv1")
            port_dfine_conv_norm(csp.conv2, f"{csp_key}.conv2")
            for b_idx, bottleneck in enumerate(csp.bottleneck_layers):
                b_key = f"{csp_key}.bottlenecks.{b_idx}"
                port_dfine_conv_norm(bottleneck.conv1_layer, f"{b_key}.conv1")
                port_dfine_conv_norm(bottleneck.conv2_layer, f"{b_key}.conv2")

    def port_self_attn(attn_layer, hf_key):
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            proj = getattr(attn_layer, proj_name)
            loader.port_weight(
                proj.kernel,
                f"{hf_key}.{proj_name}.weight",
                hook_fn=lambda x, s: np.reshape(x.T, s),
            )
            loader.port_weight(
                proj.bias,
                f"{hf_key}.{proj_name}.bias",
                hook_fn=lambda x, s: np.reshape(x, s),
            )
        port_dense(attn_layer.out_proj, f"{hf_key}.o_proj")

    # 1. HGNetV2 vision backbone.
    hgnet = backbone.backbone
    bb_prefix = "model.backbone.model"
    embedder = hgnet.embedder_layer
    for keras_attr, hf_stem in (
        ("stem1_layer", "stem1"),
        ("stem2a_layer", "stem2a"),
        ("stem2b_layer", "stem2b"),
        ("stem3_layer", "stem3"),
        ("stem4_layer", "stem4"),
    ):
        port_hgnet_conv(
            getattr(embedder, keras_attr), f"{bb_prefix}.embedder.{hf_stem}"
        )

    for s_idx, stage in enumerate(hgnet.encoder_layer.stages_list):
        stage_key = f"{bb_prefix}.encoder.stages.{s_idx}"
        if hasattr(stage.downsample_layer, "convolution"):
            port_hgnet_conv(stage.downsample_layer, f"{stage_key}.downsample")
        for b_idx, block in enumerate(stage.blocks_list):
            block_key = f"{stage_key}.blocks.{b_idx}"
            for l_idx, layer in enumerate(block.layer_list):
                layer_key = f"{block_key}.layers.{l_idx}"
                if hasattr(layer, "convolution"):
                    port_hgnet_conv(layer, layer_key)
                else:
                    port_hgnet_conv(layer.conv1_layer, f"{layer_key}.conv1")
                    port_hgnet_conv(layer.conv2_layer, f"{layer_key}.conv2")
            port_hgnet_conv(
                block.aggregation_squeeze_conv, f"{block_key}.aggregation.0"
            )
            port_hgnet_conv(
                block.aggregation_excitation_conv, f"{block_key}.aggregation.1"
            )

    # 2. Encoder input projections.
    for i, (conv, bn) in enumerate(backbone.encoder_input_proj_layers):
        port_conv2d(conv, f"model.encoder_input_proj.{i}.0")
        port_bn(bn, f"model.encoder_input_proj.{i}.1")

    # 3. Hybrid encoder (AIFI + FPN + PAN).
    hybrid = backbone.encoder
    for i, enc in enumerate(hybrid.encoder):
        for j, layer in enumerate(enc.encoder_layer):
            enc_key = f"model.encoder.aifi.{i}.layers.{j}"
            port_self_attn(layer.self_attn, f"{enc_key}.self_attn")
            port_ln(
                layer.self_attn_layer_norm, f"{enc_key}.self_attn_layer_norm"
            )
            port_dense(layer.fc1, f"{enc_key}.mlp.layers.0")
            port_dense(layer.fc2, f"{enc_key}.mlp.layers.1")
            port_ln(layer.final_layer_norm, f"{enc_key}.final_layer_norm")

    for i, lat_conv in enumerate(hybrid.lateral_convs):
        port_dfine_conv_norm(lat_conv, f"model.encoder.lateral_convs.{i}")
    for i, fpn_block in enumerate(hybrid.fpn_blocks):
        port_csp_rep_elan4(fpn_block, f"model.encoder.fpn_blocks.{i}")
    for i, ds_conv in enumerate(hybrid.downsample_convs):
        ds_key = f"model.encoder.downsample_convs.{i}"
        port_dfine_conv_norm(ds_conv.conv1, f"{ds_key}.conv1")
        port_dfine_conv_norm(ds_conv.conv2, f"{ds_key}.conv2")
    for i, pan_block in enumerate(hybrid.pan_blocks):
        port_csp_rep_elan4(pan_block, f"model.encoder.pan_blocks.{i}")

    # 4. Encoder output projections, heads, decoder projections, denoising.
    port_dense(backbone.enc_output_layers[0], "model.enc_output.0")
    port_ln(backbone.enc_output_layers[1], "model.enc_output.1")
    port_dense(backbone.enc_score_head, "model.enc_score_head")
    port_mlp(backbone.enc_bbox_head, "model.enc_bbox_head")

    for i, proj in enumerate(backbone.decoder_input_proj_layers):
        if isinstance(proj, list):
            port_conv2d(proj[0], f"model.decoder_input_proj.{i}.0")
            port_bn(proj[1], f"model.decoder_input_proj.{i}.1")

    if backbone.denoising_class_embed is not None:
        loader.port_weight(
            backbone.denoising_class_embed.embeddings,
            "model.denoising_class_embed.weight",
        )

    # 5. Decoder.
    decoder = backbone.decoder
    loader.port_weight(decoder.reg_scale, "model.decoder.reg_scale")
    loader.port_weight(decoder.upsampling_factor, "model.decoder.up")
    port_mlp(decoder.query_pos_head, "model.decoder.query_pos_head")
    port_mlp(decoder.pre_bbox_head, "model.decoder.pre_bbox_head")

    for i, layer in enumerate(decoder.decoder_layers):
        dec_key = f"model.decoder.layers.{i}"
        port_self_attn(layer.self_attn, f"{dec_key}.self_attn")
        port_ln(layer.self_attn_layer_norm, f"{dec_key}.self_attn_layer_norm")

        enc_attn = layer.encoder_attn
        loader.port_weight(
            enc_attn.num_points_scale,
            f"{dec_key}.encoder_attn.num_points_scale",
        )
        for proj_name in ("sampling_offsets", "attention_weights"):
            proj = getattr(enc_attn, proj_name)
            loader.port_weight(
                proj.kernel,
                f"{dec_key}.encoder_attn.{proj_name}.weight",
                hook_fn=lambda x, s: np.reshape(x.T, s),
            )
            loader.port_weight(
                proj.bias,
                f"{dec_key}.encoder_attn.{proj_name}.bias",
                hook_fn=lambda x, s: np.reshape(x, s),
            )

        port_dense(layer.fc1, f"{dec_key}.mlp.layers.0")
        port_dense(layer.fc2, f"{dec_key}.mlp.layers.1")
        port_ln(layer.final_layer_norm, f"{dec_key}.final_layer_norm")
        port_ln(layer.gateway.norm, f"{dec_key}.gateway.norm")
        port_dense(layer.gateway.gate, f"{dec_key}.gateway.gate")

    for i, head in enumerate(decoder.class_embed):
        port_dense(head, f"model.decoder.class_embed.{i}")
    for i, head in enumerate(decoder.bbox_embed):
        port_mlp(head, f"model.decoder.bbox_embed.{i}")
    for i, lqe in enumerate(decoder.lqe_layers):
        port_mlp(lqe.reg_conf, f"model.decoder.lqe_layers.{i}.reg_conf")
