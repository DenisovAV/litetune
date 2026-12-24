"""The litert-torch extension `convert` exports an LFM2.5-VL checkpoint trained on pictures with.

LiteRT-LM v0.21.0 copies `adapter output rows x encoder output width` values
from the vision encoder into the adapter and zero-fills the rest
(`runtime/executor/vision_litert_compiled_model_executor.cc:888-913`, the shrink
factor at `runtime/executor/vision/vision_executor_utils.cc:258-320`;
google-ai-edge/LiteRT-LM#3246, open at v0.21.0). litert-torch 0.11.1's own
`lfm2_vl` extension exports an encoder that gives 1,024 rows of 768 and an
adapter that pools them to 256 (`model_ext/lfm2_vl/vision_exportable.py:84`), so
the runtime hands the adapter the top quarter of the picture: on the spike's 16
numbered rows the stock export read rows 1 to 5, the export below rows 1 to 15
(lora_project/measurements/2026-12-23-vlm-tune-spike/README.md, spatial probe).

`EXTENSION_SOURCE` moves the projector's 2x2 pixel-unshuffle from the adapter
into the encoder, as the spike's `scripts/export_lfm_fixed.py` did and as
google-ai-edge/litert-samples PR #590 (`lfm2_5_vl_extension.py`, head 7ec4751c67)
does: the encoder gives 256 rows of 3,072, the adapter maps 256 rows to 256
tokens. It subclasses litert-torch's own exportables and extension, so the
vision tower's computation, its patches and the export defaults stay the
exporter's; only the place of the unshuffle moves. It also answers the bundle's
`lfm2` model type with the fields Google's `LFM2.5-VL-450M_int8_ekv2048` file
carries (lora_project/measurements/2026-12-23-vlm-tune-spike/notes/
lfm25-ekv2048-metadata.pbtext), among them `image_tensor_height` and
`image_tensor_width` 512, with which LiteRT-LM's LFM2 processor resizes a picture
straight to 512 x 512 (`lfm2_data_processor.cc:72-90`,
`stb_image_preprocessor.cc:443-470` at v0.21.0) -- the resize `tune` trains with.

The source runs in `envs.EXPORT_VISION`, where litert-torch and transformers are
installed and litetune is not: `convert` writes it into the export's output
directory and hands the exporter its path (`--extension_modules`, which takes a
`.py` file: `load_extension_modules` in litert-torch 0.11.1
`model_ext/extension.py:1469-1497`).
"""

from __future__ import annotations

# The file `convert` writes the source to, in the export's output directory.
EXTENSION_FILE = "litetune_lfm2_vl_pooled_vision.py"

EXTENSION_SOURCE = r'''
"""litetune's litert-torch extension for an LFM2.5-VL vision tower: the 2x2 unshuffle in the
encoder, so that LiteRT-LM hands the adapter every row (google-ai-edge/LiteRT-LM#3246)."""

import torch
from litert_lm_builder.runtime.proto import llm_model_type_pb2, token_pb2
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext.lfm2_vl import extension as lfm2_vl_extension
from litert_torch.generative.export_hf.model_ext.lfm2_vl import vision_exportable

# One 512 x 512 tile of 16 x 16 patches, pooled 2 x 2: what litert-torch's own encoder exports
# (`vision_exportable.py`, `spatial_shapes` [[32, 32]]) and what the bundle's metadata names.
GRID = 32
IMAGE_SIZE = 512
PATCH_SIZE = 16


def _pooled_rows(model):
    factor = model.config.downsample_factor
    return (GRID // factor) * (GRID // factor)


class PooledVisionEncoder(vision_exportable.LiteRTExportableModuleForLFM2VisionEncoder):
    """The exporter's encoder, then the projector's pixel_unshuffle: [1, 256, 4 * 768]."""

    def forward(self, images):
        features = super().forward(images)["features"]
        projector = self.model.model.multi_modal_projector
        grid = features.reshape(1, GRID, GRID, features.shape[-1])
        pooled = projector.pixel_unshuffle(grid)
        return {"features": pooled.reshape(1, -1, pooled.shape[-1])}


class PooledVisionAdapter(vision_exportable.LiteRTExportableModuleForLFM2VisionAdapter):
    """The projector after its unshuffle: [1, 256, 4 * 768] -> [1, 256, hidden]."""

    def forward(self, soft_tokens):
        projector = self.model.model.multi_modal_projector
        hidden = soft_tokens
        if projector.use_layer_norm:
            hidden = projector.layer_norm(hidden)
        hidden = projector.linear_2(projector.act(projector.linear_1(hidden)))
        return {"mm_embedding": hidden}

    def get_sample_inputs(self, model_config, **kwargs):
        factor = self.model.config.downsample_factor
        width = self.model.config.vision_config.hidden_size * factor * factor
        rows = _pooled_rows(self.model)
        return {"vision_adapter": ({"soft_tokens": torch.zeros((1, rows, width))}, {})}


class LitetunePooledLfm2VlExtension(lfm2_vl_extension.Lfm2VlExtension):
    """litert-torch's `lfm2_vl` extension with the pooled encoder and the full `lfm2` type."""

    model_types = ("lfm2_vl",)

    def get_vision_exportables(self, model_config, export_config=None):
        del model_config, export_config
        return extension.VisionExportablesSpec(
            encoder_cls=PooledVisionEncoder,
            adapter_cls=PooledVisionAdapter,
            eoi_cls=None,
        )

    def get_llm_model_type_proto(self, model_config, export_config):
        del export_config
        vision = model_config.vision_config
        factor = model_config.downsample_factor
        return llm_model_type_pb2.LlmModelType(
            lfm2=llm_model_type_pb2.Lfm2(
                start_of_image_token=token_pb2.TokenUnion(token_str="<|image_start|>"),
                end_of_image_token=token_pb2.TokenUnion(token_str="<|image_end|>"),
                patch_width=vision.patch_size,
                patch_height=vision.patch_size,
                max_num_patches=GRID * GRID,
                pooling_kernel_size=factor,
                image_tensor_height=IMAGE_SIZE,
                image_tensor_width=IMAGE_SIZE,
                normalization_mean=[0.5, 0.5, 0.5],
                normalization_std=[0.5, 0.5, 0.5],
                normalization_rescale_factor=1.0 / 255.0,
            )
        )


extension.register_model_extension(override=True)(LitetunePooledLfm2VlExtension)
'''

# The file `convert` writes `TEXT_EXTENSION_SOURCE` to, for a checkpoint of the family exported
# without pictures (`models.ModelRules.export_extension`).
TEXT_EXTENSION_FILE = "litetune_lfm2_vl_text_loader.py"

TEXT_EXTENSION_SOURCE = r'''
"""litetune's litert-torch extension module for an LFM2.5-VL checkpoint exported for text alone.

For `--task=text_generation` litert-torch 0.11.1's `lfm2_vl` extension names the loader
`AutoModelForImageTextToText` (`model_ext/lfm2_vl/extension.py:49-50`), and `load_model` looks
the name up in `transformers.__dict__` (`core/export_lib.py:774-775`). transformers 5.27.1's
top-level module is lazy and holds a name there only once it has been read, so the lookup
raised `KeyError: 'AutoModelForImageTextToText'` on LiquidAI/LFM2.5-VL-450M (2026-12-23).
Reading it here, when the exporter imports this module before it loads the model
(`export.py:475-476`, in `_resolve_plan` before `run_export_tasks` loads it), is all this
module does: it defines no extension.
"""

import transformers

transformers.AutoModelForImageTextToText
'''
