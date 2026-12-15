import json
import os

import numpy as np
import pytest

from keras_hub.src.models.d_fine.d_fine_backbone import DFineBackbone
from keras_hub.src.models.d_fine.d_fine_object_detector import (
    DFineObjectDetector,
)
from keras_hub.src.models.object_detector import ObjectDetector
from keras_hub.src.tests.test_case import TestCase


class TestConvertDFine(TestCase):
    def test_convert_tiny_d_fine_and_parity(self):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        safetensors_torch = pytest.importorskip("safetensors.torch")

        hf_config = transformers.DFineConfig(
            d_model=32,
            encoder_hidden_dim=32,
            decoder_in_channels=[32, 32],
            encoder_in_channels=[16, 32],
            encoder_layers=1,
            encoder_ffn_dim=64,
            encoder_attention_heads=4,
            encode_proj_layers=[1],
            hidden_expansion=0.5,
            depth_mult=0.5,
            decoder_layers=2,
            decoder_ffn_dim=64,
            decoder_attention_heads=4,
            decoder_n_points=[2, 2],
            feat_strides=[16, 32],
            num_feature_levels=2,
            num_queries=10,
            num_labels=5,
            num_denoising=4,
            eval_idx=-1,
            eval_size=64,
            lqe_layers=2,
            lqe_hidden_dim=16,
            id2label={str(i): f"cls_{i}" for i in range(5)},
            label2id={f"cls_{i}": i for i in range(5)},
            backbone_config=transformers.HGNetV2Config(
                num_channels=3,
                embedding_size=8,
                stem_channels=[3, 8, 8],
                hidden_sizes=[16, 16, 16, 32],
                depths=[1, 1, 1, 1],
                stage_in_channels=[8, 16, 16, 16],
                stage_mid_channels=[8, 8, 8, 16],
                stage_out_channels=[16, 16, 16, 32],
                stage_num_blocks=[1, 1, 1, 1],
                stage_numb_of_layers=[1, 1, 1, 1],
                stage_kernel_size=[3, 3, 5, 5],
                stage_downsample=[False, True, True, True],
                stage_light_block=[False, False, True, True],
                out_features=["stage3", "stage4"],
                use_learnable_affine_block=True,
            ),
        )
        torch.manual_seed(0)
        hf_model = transformers.DFineForObjectDetection(hf_config)
        hf_model.eval()

        temp_dir = self.get_temp_dir()
        hf_config.save_pretrained(temp_dir)
        state_dict = {
            k: v.detach().cpu().contiguous()
            for k, v in hf_model.state_dict().items()
            if not k.startswith("class_embed.")
            and not k.startswith("bbox_embed.")
        }
        safetensors_torch.save_file(
            state_dict, os.path.join(temp_dir, "model.safetensors")
        )
        with open(
            os.path.join(temp_dir, "preprocessor_config.json"), "w"
        ) as f:
            json.dump(
                {
                    "do_normalize": False,
                    "do_rescale": True,
                    "rescale_factor": 1.0 / 255.0,
                    "size": {"height": 64, "width": 64},
                },
                f,
            )

        keras_backbone = DFineBackbone.from_preset(temp_dir)
        detector = ObjectDetector.from_preset(temp_dir)
        self.assertIsInstance(detector, DFineObjectDetector)
        self.assertEqual(detector.num_classes, 5)

        rng = np.random.default_rng(42)
        pixel_values = rng.uniform(0.0, 1.0, size=(1, 64, 64, 3)).astype(
            "float32"
        )
        with torch.no_grad():
            hf_out = hf_model(
                pixel_values=torch.from_numpy(pixel_values).permute(0, 3, 1, 2)
            )
        keras_out = keras_backbone(pixel_values, training=False)

        self.assertAllClose(
            keras_out["intermediate_logits"][:, -1],
            hf_out.logits.detach().cpu().numpy(),
            atol=1e-4,
            rtol=1e-4,
        )
        self.assertAllClose(
            keras_out["intermediate_reference_points"][:, -1],
            hf_out.pred_boxes.detach().cpu().numpy(),
            atol=1e-4,
            rtol=1e-4,
        )
