import json
import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.audio_to_text import AudioToText
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.moonshine.moonshine_audio_to_text import (
    MoonshineAudioToText,
)
from keras_hub.src.models.moonshine.moonshine_backbone import MoonshineBackbone
from keras_hub.src.models.moonshine.moonshine_tokenizer import (
    MoonshineTokenizer,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_moonshine


class ConvertMoonshineTest(TestCase):
    def test_convert_backbone_config(self):
        config = {
            "model_type": "moonshine",
            "vocab_size": 32768,
            "hidden_size": 288,
            "intermediate_size": 1152,
            "encoder_num_hidden_layers": 6,
            "decoder_num_hidden_layers": 6,
            "encoder_num_attention_heads": 8,
            "decoder_num_attention_heads": 8,
            "encoder_hidden_act": "gelu",
            "decoder_hidden_act": "silu",
            "max_position_embeddings": 194,
            "pad_head_dim_to_multiple_of": 8,
            "partial_rotary_factor": 0.9,
            "rope_theta": 10000.0,
        }
        keras_config = convert_moonshine.convert_backbone_config(config)
        self.assertEqual(keras_config["vocabulary_size"], 32768)
        self.assertEqual(keras_config["filter_dim"], 288)
        self.assertEqual(keras_config["feedforward_expansion_factor"], 4)
        self.assertFalse(keras_config["encoder_use_swiglu_activation"])
        self.assertTrue(keras_config["decoder_use_swiglu_activation"])
        self.assertIsNone(keras_config["pad_head_dim_to_multiple_of"])
        self.assertEqual(keras_config["partial_rotary_factor"], 0.9)

    def test_convert_tiny_hf_model_numerical_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        cfg = transformers.MoonshineConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=128,
            encoder_num_hidden_layers=2,
            decoder_num_hidden_layers=2,
            encoder_num_attention_heads=4,
            decoder_num_attention_heads=4,
            encoder_num_key_value_heads=4,
            decoder_num_key_value_heads=4,
            max_position_embeddings=64,
            pad_head_dim_to_multiple_of=8,
            partial_rotary_factor=0.75,
            encoder_hidden_act="gelu",
            decoder_hidden_act="silu",
        )
        hf_model = transformers.MoonshineForConditionalGeneration(cfg).eval()
        preset_dir = self.get_temp_dir()
        hf_model.save_pretrained(preset_dir, safe_serialization=True)

        # Write minimal tokenizer.json and preprocessor_config.json.
        vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
        for i in range(3, 64):
            vocab[f"tok_{i}"] = i
        vocab[""] = 63
        with open(os.path.join(preset_dir, "tokenizer.json"), "w") as f:
            json.dump(
                {
                    "model": {"type": "BPE", "vocab": vocab, "merges": []},
                    "added_tokens": [
                        {"id": 0, "content": "<unk>", "special": True},
                        {"id": 1, "content": "<s>", "special": True},
                        {"id": 2, "content": "</s>", "special": True},
                    ],
                },
                f,
            )
        with open(
            os.path.join(preset_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump(
                {
                    "sampling_rate": 16000,
                    "padding_value": 0.0,
                    "do_normalize": False,
                },
                f,
            )

        keras_backbone = Backbone.from_preset(preset_dir)
        self.assertIsInstance(keras_backbone, MoonshineBackbone)
        keras_task = AudioToText.from_preset(preset_dir)
        self.assertIsInstance(keras_task, MoonshineAudioToText)
        self.assertIsInstance(
            keras_task.preprocessor.tokenizer, MoonshineTokenizer
        )

        rng = np.random.default_rng(0)
        audio = rng.normal(size=(1, 1000)).astype("float32")
        dec_ids = np.array([[1, 5, 10]], dtype="int32")
        with torch.no_grad():
            hf_out = hf_model(
                input_values=torch.from_numpy(audio),
                attention_mask=torch.ones((1, 1000), dtype=torch.long),
                decoder_input_ids=torch.from_numpy(dec_ids).long(),
                decoder_attention_mask=torch.ones((1, 3), dtype=torch.long),
            )
            hf_enc = hf_out.encoder_last_hidden_state.numpy()
            hf_logits = hf_out.logits.numpy()

        keras_inputs = {
            "encoder_input_values": audio[..., None],
            "encoder_padding_mask": np.ones((1, 1000), dtype=bool),
            "decoder_token_ids": dec_ids,
            "decoder_padding_mask": np.ones((1, 3), dtype=bool),
        }
        bb_out = keras_backbone(keras_inputs)
        self.assertAllClose(
            hf_enc,
            ops.convert_to_numpy(bb_out["encoder_sequence_output"]),
            atol=1e-4,
            rtol=1e-4,
        )
        keras_logits = ops.convert_to_numpy(keras_task(keras_inputs))
        self.assertAllClose(hf_logits, keras_logits, atol=1e-3, rtol=1e-3)

    @pytest.mark.extra_large
    def test_convert_moonshine_tiny_preset(self):
        model = MoonshineAudioToText.from_preset(
            "hf://moonshine-ai/moonshine-tiny"
        )
        audio = np.zeros((1, 16000, 1), dtype="float32")
        output = model.generate({"audio": audio}, max_length=10)
        self.assertIsInstance(output, list)
