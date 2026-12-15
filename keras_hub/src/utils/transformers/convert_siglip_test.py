import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.siglip.siglip_backbone import SigLIPBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_siglip


class ConvertSigLIPTest(TestCase):
    def test_convert_backbone_config_defaults(self):
        # Mirrors google/siglip-base-patch16-224 where many defaults are
        # omitted from config.json.
        config = {
            "model_type": "siglip",
            "vision_config": {
                "model_type": "siglip_vision_model",
                "patch_size": 16,
            },
            "text_config": {
                "hidden_size": 768,
                "intermediate_size": 3072,
                "model_type": "siglip_text_model",
                "num_attention_heads": 12,
                "vocab_size": 32000,
            },
        }
        keras_config = convert_siglip.convert_backbone_config(config)
        self.assertEqual(
            keras_config["vision_encoder"].image_shape, (224, 224, 3)
        )
        self.assertEqual(keras_config["vision_encoder"].patch_size, 16)
        self.assertEqual(keras_config["vision_encoder"].num_layers, 12)
        self.assertEqual(keras_config["text_encoder"].vocabulary_size, 32000)
        self.assertEqual(keras_config["text_encoder"].max_sequence_length, 64)

    def test_convert_tiny_hf_model_numerical_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        cfg = transformers.SiglipConfig(
            vision_config=transformers.SiglipVisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=32,
                patch_size=8,
            ),
            text_config=transformers.SiglipTextConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                max_position_embeddings=16,
                projection_size=16,
            ),
        )
        hf_model = transformers.SiglipModel(cfg).eval()
        preset_dir = self.get_temp_dir()
        hf_model.save_pretrained(preset_dir, safe_serialization=True)

        keras_backbone = Backbone.from_preset(preset_dir)
        self.assertIsInstance(keras_backbone, SigLIPBackbone)

        rng = np.random.default_rng(0)
        images = rng.uniform(-1, 1, size=(2, 32, 32, 3)).astype("float32")
        pt_images = torch.from_numpy(np.transpose(images, (0, 3, 1, 2)))
        token_ids = rng.integers(0, 32, size=(2, 16), dtype="int32")

        with torch.no_grad():
            hf_out = hf_model(
                pixel_values=pt_images,
                input_ids=torch.from_numpy(token_ids).long(),
            )
            hf_vision_logits = hf_out.logits_per_image.numpy()
            hf_text_logits = hf_out.logits_per_text.numpy()
            hf_vision_embeds = hf_out.vision_model_output.pooler_output.numpy()
            hf_text_embeds = hf_out.text_model_output.pooler_output.numpy()

        keras_out = keras_backbone({"images": images, "token_ids": token_ids})
        keras_vision_embeds = ops.convert_to_numpy(
            keras_backbone.get_vision_embeddings(images)
        )
        keras_text_embeds = ops.convert_to_numpy(
            keras_backbone.get_text_embeddings(token_ids)
        )
        self.assertAllClose(
            hf_vision_embeds, keras_vision_embeds, atol=1e-4, rtol=1e-4
        )
        self.assertAllClose(
            hf_text_embeds, keras_text_embeds, atol=1e-4, rtol=1e-4
        )
        self.assertAllClose(
            hf_vision_logits,
            ops.convert_to_numpy(keras_out["vision_logits"]),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertAllClose(
            hf_text_logits,
            ops.convert_to_numpy(keras_out["text_logits"]),
            atol=1e-4,
            rtol=1e-4,
        )
