import json
import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.electra.electra_backbone import ElectraBackbone
from keras_hub.src.models.electra.electra_tokenizer import ElectraTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.tokenizer import Tokenizer
from keras_hub.src.utils.transformers import convert_electra


class ConvertElectraTest(TestCase):
    def test_convert_backbone_config(self):
        config = {
            "model_type": "electra",
            "vocab_size": 30522,
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "embedding_size": 128,
            "hidden_size": 256,
            "intermediate_size": 1024,
            "hidden_dropout_prob": 0.1,
            "max_position_embeddings": 512,
            "type_vocab_size": 2,
        }
        keras_config = convert_electra.convert_backbone_config(config)
        self.assertEqual(keras_config["vocab_size"], 30522)
        self.assertEqual(keras_config["embedding_dim"], 128)
        self.assertEqual(keras_config["hidden_dim"], 256)

    def test_convert_tiny_hf_models_numerical_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        for idx, (emb_size, hid_size) in enumerate([(8, 16), (16, 16)]):
            cfg = transformers.ElectraConfig(
                vocab_size=32,
                embedding_size=emb_size,
                hidden_size=hid_size,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=32,
                type_vocab_size=2,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
            hf_model = transformers.ElectraModel(cfg).eval()
            preset_dir = os.path.join(self.get_temp_dir(), f"electra_{idx}")
            hf_model.save_pretrained(preset_dir, safe_serialization=True)

            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [
                f"tok{i}" for i in range(5, 32)
            ]
            with open(os.path.join(preset_dir, "vocab.txt"), "w") as f:
                f.write("\n".join(vocab) + "\n")
            with open(
                os.path.join(preset_dir, "tokenizer_config.json"), "w"
            ) as f:
                json.dump({"do_lower_case": True}, f)

            keras_backbone = Backbone.from_preset(preset_dir)
            self.assertIsInstance(keras_backbone, ElectraBackbone)
            keras_tok = Tokenizer.from_preset(preset_dir)
            self.assertIsInstance(keras_tok, ElectraTokenizer)
            self.assertTrue(keras_tok.lowercase)

            token_ids = np.array([[2, 5, 6, 7, 3, 0]], dtype="int32")
            segment_ids = np.array([[0, 0, 0, 1, 1, 0]], dtype="int32")
            padding_mask = np.array([[1, 1, 1, 1, 1, 0]], dtype="int32")

            with torch.no_grad():
                hf_out = hf_model(
                    input_ids=torch.from_numpy(token_ids).long(),
                    token_type_ids=torch.from_numpy(segment_ids).long(),
                    attention_mask=torch.from_numpy(padding_mask).long(),
                ).last_hidden_state.numpy()

            keras_out = ops.convert_to_numpy(
                keras_backbone(
                    {
                        "token_ids": token_ids,
                        "segment_ids": segment_ids,
                        "padding_mask": padding_mask,
                    }
                )["sequence_output"]
            )
            self.assertAllClose(
                hf_out[:, :5], keras_out[:, :5], atol=1e-4, rtol=1e-4
            )
