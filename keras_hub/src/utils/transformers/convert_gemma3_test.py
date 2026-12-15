import json
import os

import pytest

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.gemma3.gemma3_backbone import Gemma3Backbone
from keras_hub.src.models.gemma3.gemma3_causal_lm import Gemma3CausalLM
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_gemma3


class TestTask(TestCase):
    @pytest.mark.extra_large
    def test_convert_tiny_preset(self):
        model = Gemma3CausalLM.from_preset("google/gemma-3-1b-it")
        prompt = "What is the capital of India?"
        model.generate([prompt], max_length=15)

    @pytest.mark.extra_large
    def test_backbone_from_hf_preset(self):
        model = Gemma3Backbone.from_preset(
            "hf://microsoft/harrier-oss-v1-270m",
            load_weights=False,
        )
        # harrier 270m: hidden_dim=640, num_layers=18
        self.assertEqual(model.hidden_dim, 640)
        self.assertEqual(model.num_layers, 18)

    @pytest.mark.extra_large
    def test_class_detection(self):
        preset_name = "google/gemma-3-1b-it"
        model = CausalLM.from_preset(
            preset_name,
            load_weights=False,
        )
        self.assertIsInstance(model, Gemma3CausalLM)
        model = Backbone.from_preset(
            preset_name,
            load_weights=False,
        )
        self.assertIsInstance(model, Gemma3Backbone)

    def test_convert_backbone_config_missing_head_dim(self):
        config = {
            "model_type": "gemma3_text",
            "vocab_size": 256,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
        }
        keras_config = convert_gemma3.convert_backbone_config(config)
        self.assertEqual(keras_config["head_dim"], 256)
        self.assertTrue(keras_config["query_head_dim_normalize"])

        preset_dir = self.get_temp_dir()
        with open(os.path.join(preset_dir, "config.json"), "w") as f:
            json.dump(config, f)
        backbone = Gemma3Backbone.from_preset(preset_dir, load_weights=False)
        self.assertEqual(backbone.head_dim, 256)

    def test_270m_presets_registered(self):
        self.assertIn("gemma3_270m", Gemma3Backbone.presets)
        self.assertIn("gemma3_instruct_270m", Gemma3Backbone.presets)
