import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.f_net.f_net_backbone import FNetBackbone
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_fnet


class ConvertFNetTest(TestCase):
    def test_convert_backbone_config(self):
        config = {
            "model_type": "fnet",
            "vocab_size": 32000,
            "num_hidden_layers": 12,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "hidden_dropout_prob": 0.1,
            "max_position_embeddings": 512,
            "type_vocab_size": 4,
        }
        keras_config = convert_fnet.convert_backbone_config(config)
        self.assertEqual(keras_config["vocabulary_size"], 32000)
        self.assertEqual(keras_config["num_layers"], 12)
        self.assertEqual(keras_config["hidden_dim"], 768)
        self.assertEqual(keras_config["intermediate_dim"], 3072)
        self.assertEqual(keras_config["num_segments"], 4)

    def test_convert_tiny_hf_model_numerical_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        cfg = transformers.FNetConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            max_position_embeddings=32,
            type_vocab_size=4,
            hidden_dropout_prob=0.0,
        )
        hf_model = transformers.FNetModel(cfg).eval()
        preset_dir = self.get_temp_dir()
        hf_model.save_pretrained(preset_dir, safe_serialization=True)

        keras_backbone = Backbone.from_preset(preset_dir)
        self.assertIsInstance(keras_backbone, FNetBackbone)

        token_ids = np.array([[2, 5, 6, 7, 3, 1]], dtype="int32")
        segment_ids = np.array([[0, 0, 0, 1, 1, 0]], dtype="int32")
        with torch.no_grad():
            hf_out = hf_model(
                input_ids=torch.from_numpy(token_ids).long(),
                token_type_ids=torch.from_numpy(segment_ids).long(),
            )
            hf_seq = hf_out.last_hidden_state.numpy()
            hf_pool = hf_out.pooler_output.numpy()

        keras_out = keras_backbone(
            {"token_ids": token_ids, "segment_ids": segment_ids}
        )
        self.assertAllClose(
            hf_seq,
            ops.convert_to_numpy(keras_out["sequence_output"]),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertAllClose(
            hf_pool,
            ops.convert_to_numpy(keras_out["pooled_output"]),
            atol=1e-4,
            rtol=1e-4,
        )
