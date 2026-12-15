import json
import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.stable_diffusion_3.stable_diffusion_3_backbone import (  # noqa: E501
    StableDiffusion3Backbone,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.diffusers import convert_sd3


def _randomize_weights(module, torch, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(0.0, 0.2)


def _save_tiny_sd3_preset(preset_dir):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")

    transformer = diffusers.SD3Transformer2DModel(
        sample_size=2,
        patch_size=2,
        in_channels=4,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        caption_projection_dim=16,
        pooled_projection_dim=20,
        out_channels=4,
        pos_embed_max_size=8,
        dual_attention_layers=(0,),
        qk_norm="rms_norm",
    ).eval()
    _randomize_weights(transformer, torch, seed=0)
    transformer.save_pretrained(os.path.join(preset_dir, "transformer"))

    vae = diffusers.AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        use_quant_conv=False,
        use_post_quant_conv=False,
        scaling_factor=1.5305,
        shift_factor=0.0609,
    ).eval()
    _randomize_weights(vae, torch, seed=1)
    vae.save_pretrained(os.path.join(preset_dir, "vae"))

    clip_l = transformers.CLIPTextModelWithProjection(
        transformers.CLIPTextConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=16,
            projection_dim=8,
            hidden_act="quick_gelu",
            bos_token_id=0,
            eos_token_id=31,
        )
    ).eval()
    _randomize_weights(clip_l, torch, seed=2)
    clip_l.save_pretrained(os.path.join(preset_dir, "text_encoder"))

    clip_g = transformers.CLIPTextModelWithProjection(
        transformers.CLIPTextConfig(
            vocab_size=32,
            hidden_size=12,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=16,
            projection_dim=12,
            hidden_act="gelu",
            bos_token_id=0,
            eos_token_id=31,
        )
    ).eval()
    _randomize_weights(clip_g, torch, seed=3)
    clip_g.save_pretrained(os.path.join(preset_dir, "text_encoder_2"))

    t5 = transformers.T5EncoderModel(
        transformers.T5Config(
            vocab_size=32,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=2,
            num_heads=2,
            feed_forward_proj="gated-gelu",
            is_encoder_decoder=False,
        )
    ).eval()
    _randomize_weights(t5, torch, seed=4)
    t5.save_pretrained(os.path.join(preset_dir, "text_encoder_3"))

    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=3.0
    )
    scheduler.save_pretrained(os.path.join(preset_dir, "scheduler"))

    model_index = {
        "_class_name": "StableDiffusion3Pipeline",
        "transformer": ["diffusers", "SD3Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
        "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
        "text_encoder_3": ["transformers", "T5EncoderModel"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    with open(os.path.join(preset_dir, "model_index.json"), "w") as f:
        json.dump(model_index, f)

    return transformer, vae, clip_l, clip_g, t5


class TestConvertSD3(TestCase):
    def test_convert_backbone_config(self):
        cfg = {
            "_class_name": "SD3Transformer2DModel",
            "attention_head_dim": 64,
            "caption_projection_dim": 1536,
            "dual_attention_layers": [0, 1, 2],
            "in_channels": 16,
            "joint_attention_dim": 4096,
            "num_attention_heads": 24,
            "num_layers": 24,
            "out_channels": 16,
            "patch_size": 2,
            "pooled_projection_dim": 2048,
            "pos_embed_max_size": 384,
            "qk_norm": "rms_norm",
            "sample_size": 128,
        }
        converted = convert_sd3.convert_backbone_config(cfg)
        self.assertEqual(converted["mmdit_patch_size"], 2)
        self.assertEqual(converted["mmdit_hidden_dim"], 1536)
        self.assertEqual(converted["mmdit_num_layers"], 24)
        self.assertEqual(converted["mmdit_num_heads"], 24)
        self.assertEqual(converted["mmdit_position_size"], 384)
        self.assertEqual(converted["mmdit_qk_norm"], "rms_norm")
        self.assertEqual(
            converted["mmdit_dual_attention_indices"], (0, 1, 2)
        )
        self.assertEqual(converted["latent_channels"], 16)
        self.assertEqual(converted["image_shape"], (1024, 1024, 3))

    def test_load_preset_and_component_parity(self):
        torch = pytest.importorskip("torch")
        preset_dir = self.get_temp_dir()
        hf_transformer, hf_vae, hf_clip_l, hf_clip_g, hf_t5 = (
            _save_tiny_sd3_preset(preset_dir)
        )

        backbone = Backbone.from_preset(preset_dir)
        self.assertIsInstance(backbone, StableDiffusion3Backbone)
        self.assertIsNotNone(backbone.t5)

        # 1. MMDiT parity.
        rng = np.random.default_rng(10)
        latents = rng.standard_normal((1, 2, 2, 4)).astype("float32")
        context = rng.standard_normal((1, 5, 16)).astype("float32")
        pooled = rng.standard_normal((1, 20)).astype("float32")
        timesteps = np.array([[250.0]], dtype="float32")
        k_mmdit = ops.convert_to_numpy(
            backbone.diffuser(
                {
                    "latent": latents,
                    "context": context,
                    "pooled_projection": pooled,
                    "timestep": timesteps,
                },
                training=False,
            )
        )
        with torch.no_grad():
            h_mmdit = (
                hf_transformer(
                    hidden_states=torch.from_numpy(latents).permute(0, 3, 1, 2),
                    encoder_hidden_states=torch.from_numpy(context),
                    pooled_projections=torch.from_numpy(pooled),
                    timestep=torch.from_numpy(timesteps[:, 0]),
                    return_dict=False,
                )[0]
                .permute(0, 2, 3, 1)
                .numpy()
            )
        self.assertAllClose(k_mmdit, h_mmdit, atol=1e-4, rtol=1e-4)

        # 2. VAE parity (decoder; encoder is deterministic when using mode).
        latent_dec = rng.standard_normal((1, 4, 4, 4)).astype("float32")
        k_dec = ops.convert_to_numpy(
            backbone.vae.decode(latent_dec, training=False)
        )
        with torch.no_grad():
            h_dec = (
                hf_vae.decode(
                    torch.from_numpy(latent_dec).permute(0, 3, 1, 2),
                    return_dict=False,
                )[0]
                .permute(0, 2, 3, 1)
                .numpy()
            )
        self.assertAllClose(k_dec, h_dec, atol=1e-4, rtol=1e-4)

        # 3. CLIP-L / CLIP-G parity including text_projection.
        token_ids = np.array([[0, 3, 7, 31, 1]], dtype="int32")
        for k_clip, k_proj, hf_clip in (
            (backbone.clip_l, backbone.clip_l_projection, hf_clip_l),
            (backbone.clip_g, backbone.clip_g_projection, hf_clip_g),
        ):
            k_out = k_clip({"token_ids": token_ids}, training=False)
            k_pooled = ops.convert_to_numpy(
                k_proj(k_out["sequence_output"], token_ids, training=False)
            )
            with torch.no_grad():
                h_out = hf_clip(
                    torch.from_numpy(token_ids), output_hidden_states=True
                )
            self.assertAllClose(
                ops.convert_to_numpy(k_out["intermediate_output"]),
                h_out.hidden_states[-2].numpy(),
                atol=1e-4,
                rtol=1e-4,
            )
            self.assertAllClose(
                k_pooled,
                h_out.text_embeds.numpy(),
                atol=1e-4,
                rtol=1e-4,
            )

        # 4. T5 parity.
        t5_ids = np.array([[2, 5, 8, 1, 0]], dtype="int32")
        t5_mask = np.array([[1, 1, 1, 1, 0]], dtype="int32")
        k_t5 = ops.convert_to_numpy(
            backbone.t5(
                {"token_ids": t5_ids, "padding_mask": t5_mask},
                training=False,
            )
        )
        with torch.no_grad():
            h_t5 = hf_t5(
                input_ids=torch.from_numpy(t5_ids),
                attention_mask=torch.from_numpy(t5_mask),
            ).last_hidden_state.numpy()
        self.assertAllClose(k_t5, h_t5, atol=1e-3, rtol=1e-3)
