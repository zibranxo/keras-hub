import json
import os

import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.opt.opt_backbone import OPTBackbone
from keras_hub.src.models.opt.opt_causal_lm import OPTCausalLM
from keras_hub.src.models.opt.opt_tokenizer import OPTTokenizer
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.tokenizers.tokenizer import Tokenizer
from keras_hub.src.utils.transformers import convert_opt


class ConvertOPTTest(TestCase):
    def test_convert_backbone_config(self):
        config = {
            "model_type": "opt",
            "vocab_size": 50272,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "hidden_size": 768,
            "ffn_dim": 3072,
            "dropout": 0.1,
            "max_position_embeddings": 2048,
        }
        keras_config = convert_opt.convert_backbone_config(config)
        self.assertEqual(keras_config["vocabulary_size"], 50272)
        self.assertEqual(keras_config["num_layers"], 12)
        self.assertEqual(keras_config["num_heads"], 12)
        self.assertEqual(keras_config["hidden_dim"], 768)
        self.assertEqual(keras_config["intermediate_dim"], 3072)
        self.assertEqual(keras_config["max_sequence_length"], 2048)

    def test_convert_tiny_hf_model_numerical_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        cfg = transformers.OPTConfig(
            vocab_size=32,
            hidden_size=16,
            word_embed_proj_dim=16,
            ffn_dim=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=32,
            dropout=0.0,
            attention_dropout=0.0,
        )
        hf_model = transformers.OPTForCausalLM(cfg).eval()
        preset_dir = self.get_temp_dir()
        hf_model.save_pretrained(preset_dir, safe_serialization=True)

        vocab = {"<unk>": 0, "<pad>": 1, "</s>": 2, "a": 3, "b": 4, "ab": 5}
        with open(os.path.join(preset_dir, "vocab.json"), "w") as f:
            json.dump(vocab, f)
        with open(os.path.join(preset_dir, "merges.txt"), "w") as f:
            f.write("#version: 0.2\na b\n")

        keras_backbone = Backbone.from_preset(preset_dir)
        self.assertIsInstance(keras_backbone, OPTBackbone)
        keras_lm = CausalLM.from_preset(preset_dir)
        self.assertIsInstance(keras_lm, OPTCausalLM)
        keras_tok = Tokenizer.from_preset(preset_dir)
        self.assertIsInstance(keras_tok, OPTTokenizer)

        token_ids = np.array([[2, 3, 4, 5, 1]], dtype="int32")
        padding_mask = np.array([[1, 1, 1, 1, 0]], dtype="int32")
        with torch.no_grad():
            hf_out = hf_model(
                input_ids=torch.from_numpy(token_ids).long(),
                attention_mask=torch.from_numpy(padding_mask).long(),
                output_hidden_states=True,
            )
            hf_hidden = hf_out.hidden_states[-1].numpy()
            hf_logits = hf_out.logits.numpy()

        keras_inputs = {"token_ids": token_ids, "padding_mask": padding_mask}
        keras_hidden = ops.convert_to_numpy(keras_backbone(keras_inputs))
        keras_logits = ops.convert_to_numpy(keras_lm(keras_inputs))
        self.assertAllClose(
            hf_hidden[:, :4], keras_hidden[:, :4], atol=1e-4, rtol=1e-4
        )
        self.assertAllClose(
            hf_logits[:, :4], keras_logits[:, :4], atol=1e-4, rtol=1e-4
        )
