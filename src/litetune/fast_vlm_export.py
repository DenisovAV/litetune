"""The litert-torch extensions `convert` exports a SmolVLM2 or an InternVL3 checkpoint with.

litert-torch 0.11.1 has no extension for the `smolvlm` model type (none in
`model_ext/`), so its `image_text_to_text` task has no vision graphs to export
for it. litert-community's `SmolVLM2-500M.litertlm` (revision 0243cfa30742) was
made outside the exporter: the two vision graphs by `litert_torch.convert`, the
decoder by `export_hf` from the text tower saved as a Llama, and the bundle by
hand (john-rocky/hf-to-litertlm at d6ff19973fa5, `ship_smolvlm2.sh`;
lora_project/measurements/2026-12-23-vlm-tune-spike/notes/
litert-community-files.md). That bundle is typed `fast_vlm` with
`image_tensor_height` and `image_tensor_width` 512: LiteRT-LM v0.21.0's FastVLM
processor resizes a picture straight to that size, hands the encoder its pixels
as `[1, 512, 512, 3]` in [0, 1], and splits the prompt on `<image_soft_token>`
(`fastvlm_data_processor.cc:51-67`).

`SMOLVLM2_SOURCE` makes the same bundle through `export_hf` itself, so that a
SmolVLM2 checkpoint converts the way every other litetune checkpoint does:

- the encoder is the checkpoint's vision tower with the processor's
  normalisation in front (`(x - 0.5) / 0.5`, `image_mean` and `image_std` of its
  `processor_config.json`) and the connector's 4 x 4 pixel shuffle behind it:
  `[1, 512, 512, 3]` -> `[1, 64, 12288]`. Its patch positions are 0 to 1,023, the
  ones `SmolVLMVisionEmbeddings` gives a picture whose patches are all real, read
  without its `bucketize`, as the community converter does
  (`convert_smolvlm2_vision.py` there);
- the adapter is the connector's projection: `[1, 64, 12288]` -> `[1, 64, 960]`.
  The shuffle sits in the encoder, not the adapter as in the community file, so
  that the encoder gives as many rows as the adapter gives tokens, the shape
  LiteRT-LM v0.21.0 hands the adapter whole (`lfm2_vl_export`, #3246);
- the bundle is typed `fast_vlm` at 512 x 512;
- the metadata carries no start token. The template prints `<|im_start|>` itself,
  and LiteRT-LM v0.21.0 sends the start token's text ahead of a session's first
  turn as well (`ApplyPromptTemplates`, `session_utils.cc`), so a bundle with
  both reads the prompt with two; litert-community's file carries none either.

For text rows (`--task=text_generation`) it gives the exporter the class the
checkpoint loads with, `AutoModelForImageTextToText` (`SmolVLMForConditionalGeneration`
has no causal-LM class in transformers 5.27.1), and reads that name first, for
the reason `lfm2_vl_export.TEXT_EXTENSION_SOURCE` does; the bundle is then the
exporter's text bundle, with no vision graph and no `fast_vlm` type.

The source runs in `envs.EXPORT_VISION`, where litert-torch is installed and
litetune is not: `convert` writes it beside the bundles and names it with
`--extension_modules`, as for LFM2.5-VL.
"""

from __future__ import annotations

# The file `convert` writes `SMOLVLM2_SOURCE` to, in the export's output directory.
SMOLVLM2_FILE = "litetune_smolvlm2_fast_vlm.py"

SMOLVLM2_SOURCE = r'''
"""litetune's litert-torch extension for SmolVLM2 (`smolvlm`): its vision tower as a fast_vlm
bundle's encoder and adapter, and its text rows through the class it loads with."""

import torch
import transformers
from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import extension

# transformers' lazy module holds the name in its dictionary only once it has been read, and
# the exporter looks the loader up there (`core/export_lib.py:774-775`).
transformers.AutoModelForImageTextToText

# One 512 x 512 picture, what the bundle's metadata sizes it to and the checkpoint's
# `vision_config.image_size`; the processor's `image_mean` and `image_std`.
IMAGE_SIZE = 512
MEAN = 0.5
STD = 0.5


def _check(model):
    vision = model.config.vision_config
    if vision.image_size != IMAGE_SIZE:
        raise ValueError(
            "litetune exports SmolVLM2 pictures at %d x %d; this checkpoint's vision tower "
            "takes %d" % (IMAGE_SIZE, IMAGE_SIZE, vision.image_size)
        )


def _rows_and_width(model):
    config = model.config
    grid = config.vision_config.image_size // config.vision_config.patch_size
    factor = config.scale_factor
    return (grid // factor) ** 2, config.vision_config.hidden_size * factor * factor


class SmolVlmVisionEncoder(exportable_module.ExportableModuleBase):
    """The processor's normalisation, the vision tower and the connector's pixel shuffle."""

    def __init__(self, model, export_config):
        super().__init__(export_config)
        _check(model)
        self.model = model

    def forward(self, images):
        vision = self.model.model.vision_model
        connector = self.model.model.connector
        pixels = ((images - MEAN) / STD).permute(0, 3, 1, 2)
        embeds = vision.embeddings.patch_embedding(pixels).flatten(2).transpose(1, 2)
        positions = torch.arange(embeds.shape[1], device=embeds.device)
        embeds = embeds + vision.embeddings.position_embedding(positions)
        hidden = vision.encoder(inputs_embeds=embeds).last_hidden_state
        hidden = vision.post_layernorm(hidden)
        return {"features": connector.pixel_shuffle(hidden, connector.scale_factor)}

    def get_sample_inputs(self, model_config, **kwargs):
        return {"vision_encoder": ({"images": torch.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3))}, {})}


class SmolVlmVisionAdapter(exportable_module.ExportableModuleBase):
    """The connector's projection of the shuffled rows into the text tower's width."""

    def __init__(self, model, export_config, tokenizer):
        super().__init__(export_config)
        self.model = model

    def forward(self, soft_tokens):
        return {"mm_embedding": self.model.model.connector.modality_projection(soft_tokens)}

    def get_sample_inputs(self, model_config, **kwargs):
        rows, width = _rows_and_width(self.model)
        return {"vision_adapter": ({"soft_tokens": torch.zeros((1, rows, width))}, {})}


class LitetuneSmolVlmExtension(extension.ModelExtension):
    """SmolVLM2 as a fast_vlm bundle, and its text rows as a text bundle."""

    model_types = ("smolvlm",)

    def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
        del config_dict, target
        if task != extension.ExportTask.TEXT_GENERATION:
            return None
        return extension.ExportDefaults(
            task=task,
            export_kwargs={"auto_model_override": "AutoModelForImageTextToText"},
        )

    def get_vision_exportables(self, model_config, export_config=None):
        del model_config, export_config
        return extension.VisionExportablesSpec(
            encoder_cls=SmolVlmVisionEncoder,
            adapter_cls=SmolVlmVisionAdapter,
            eoi_cls=None,
        )

    def get_llm_model_type_proto(self, model_config, export_config):
        del model_config
        if not export_config.export_vision_encoder:
            return None
        return llm_model_type_pb2.LlmModelType(
            fast_vlm=llm_model_type_pb2.FastVlm(
                image_tensor_height=IMAGE_SIZE, image_tensor_width=IMAGE_SIZE
            )
        )

    def build_llm_metadata(
        self, source_model_artifacts, export_config, exported_model_artifacts, llm_metadata
    ):
        # The template prints `<|im_start|>` itself, and a session would push the start
        # token's text before it a second time (`ApplyPromptTemplates`); litert-community's
        # bundle names none.
        del source_model_artifacts, export_config, exported_model_artifacts
        llm_metadata.ClearField("start_token")
        return llm_metadata


extension.register_model_extension(override=True)(LitetuneSmolVlmExtension)
'''

# The file `convert` writes `INTERNVL3_SOURCE` to, in the export's output directory.
INTERNVL3_FILE = "litetune_internvl3_fast_vlm.py"

# The same bundle for OpenGVLab/InternVL3-1B-hf (`internvl`, transformers-native, no remote
# code), as litert-community's `InternVL3-1B.litertlm` at 11ebfbfb7673 lays it out
# (john-rocky/hf-to-litertlm at d6ff19973fa5, `convert_internvl_vision_split.py`; read
# 2026-12-23): the encoder is ImageNet's normalisation, the vision tower, its class row
# dropped and the 0.5 pixel shuffle, `[1, 448, 448, 3]` -> `[1, 256, 4096]`; the adapter is the
# projector, `[1, 256, 4096]` -> `[1, 256, 896]`; the bundle is typed `fast_vlm` at 448 x 448
# with no start token. The steps are `InternVLModel.get_image_features` in transformers 5.27.1
# with the checkpoint's `vision_feature_layer` -1 and `vision_feature_select_strategy`
# "default", which the module checks.
INTERNVL3_SOURCE = r'''
"""litetune's litert-torch extension for InternVL3 (`internvl`): its vision tower as a fast_vlm
bundle's encoder and adapter, and its text rows through the class it loads with."""

import torch
import transformers
from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import extension

# transformers' lazy module holds the name in its dictionary only once it has been read, and
# the exporter looks the loader up there (`core/export_lib.py:774-775`).
transformers.AutoModelForImageTextToText

# One 448 x 448 picture, what the bundle's metadata sizes it to and the checkpoint's
# `vision_config.image_size`; the processor's `image_mean` and `image_std` (ImageNet's).
IMAGE_SIZE = 448
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _check(model):
    config = model.config
    if list(config.vision_config.image_size) != [IMAGE_SIZE, IMAGE_SIZE]:
        raise ValueError(
            "litetune exports InternVL3 pictures at %d x %d; this checkpoint's vision tower "
            "takes %s" % (IMAGE_SIZE, IMAGE_SIZE, config.vision_config.image_size)
        )
    if config.vision_feature_layer != -1 or config.vision_feature_select_strategy != "default":
        raise ValueError(
            "litetune exports InternVL3's last vision layer without its class row; this "
            "checkpoint selects layer %s by %r"
            % (config.vision_feature_layer, config.vision_feature_select_strategy)
        )


def _grid(model):
    return IMAGE_SIZE // model.config.vision_config.patch_size[0]


def _rows_and_width(model):
    config = model.config
    side = int(_grid(model) * config.downsample_ratio)
    width = int(config.vision_config.hidden_size / (config.downsample_ratio ** 2))
    return side * side, width


class InternVlVisionEncoder(exportable_module.ExportableModuleBase):
    """The processor's normalisation, the vision tower without its class row, and the pixel
    shuffle."""

    def __init__(self, model, export_config):
        super().__init__(export_config)
        _check(model)
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 1, 1, 3), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 1, 1, 3), persistent=False)

    def forward(self, images):
        core = self.model.model
        pixels = ((images - self.mean) / self.std).permute(0, 3, 1, 2)
        hidden = core.vision_tower(pixel_values=pixels, return_dict=True).last_hidden_state
        hidden = hidden[:, 1:, :]
        grid = _grid(self.model)
        hidden = hidden.reshape(1, grid, grid, hidden.shape[-1])
        hidden = core.pixel_shuffle(hidden, scale_factor=core.config.downsample_ratio)
        return {"features": hidden.reshape(1, -1, hidden.shape[-1])}

    def get_sample_inputs(self, model_config, **kwargs):
        return {"vision_encoder": ({"images": torch.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3))}, {})}


class InternVlVisionAdapter(exportable_module.ExportableModuleBase):
    """The projector of the shuffled rows into the text tower's width."""

    def __init__(self, model, export_config, tokenizer):
        super().__init__(export_config)
        self.model = model

    def forward(self, soft_tokens):
        return {"mm_embedding": self.model.model.multi_modal_projector(soft_tokens)}

    def get_sample_inputs(self, model_config, **kwargs):
        rows, width = _rows_and_width(self.model)
        return {"vision_adapter": ({"soft_tokens": torch.zeros((1, rows, width))}, {})}


def _default_rope(text_config, longest):
    """The text config with its dynamic rope written as the default one it equals.

    transformers 5.27.1's dynamic rope starts from the default frequencies at the config's
    `max_position_embeddings` and recomputes them only for a sequence longer than that
    (`dynamic_frequency_update`, `modeling_rope_utils.py`); `torch.export` cannot trace that
    branch. Up to that length the two give the same tensors, so a bundle whose cache is no
    longer is the checkpoint's model; a longer one is refused."""
    rope = dict(text_config.rope_parameters or {})
    if rope.get("rope_type") != "dynamic":
        return text_config
    if longest > text_config.max_position_embeddings:
        raise ValueError(
            "the cache is %d positions; InternVL3's dynamic rope equals the default one only "
            "up to %d" % (longest, text_config.max_position_embeddings)
        )
    text_config.rope_parameters = {"rope_type": "default", "rope_theta": rope["rope_theta"]}
    return text_config


class LitetuneInternVlExtension(extension.ModelExtension):
    """InternVL3 as a fast_vlm bundle, and its text rows as a text bundle."""

    model_types = ("internvl",)

    def load_config(self, model_path, export_config, trust_remote_code=False):
        config = transformers.AutoConfig.from_pretrained(
            model_path, dtype=torch.float32, trust_remote_code=trust_remote_code
        )
        lengths = [export_config.cache_length, *(export_config.cache_lengths or [])]
        _default_rope(config.text_config, max(int(n) for n in lengths))
        return config

    def get_export_defaults(self, config_dict, task=None, target="cpu_gpu"):
        del config_dict, target
        if task != extension.ExportTask.TEXT_GENERATION:
            return None
        return extension.ExportDefaults(
            task=task,
            export_kwargs={"auto_model_override": "AutoModelForImageTextToText"},
        )

    def get_vision_exportables(self, model_config, export_config=None):
        del model_config, export_config
        return extension.VisionExportablesSpec(
            encoder_cls=InternVlVisionEncoder,
            adapter_cls=InternVlVisionAdapter,
            eoi_cls=None,
        )

    def get_llm_model_type_proto(self, model_config, export_config):
        del model_config
        if not export_config.export_vision_encoder:
            return None
        return llm_model_type_pb2.LlmModelType(
            fast_vlm=llm_model_type_pb2.FastVlm(
                image_tensor_height=IMAGE_SIZE, image_tensor_width=IMAGE_SIZE
            )
        )

    def build_llm_metadata(
        self, source_model_artifacts, export_config, exported_model_artifacts, llm_metadata
    ):
        # The checkpoint's prompt opens with the template's `<|im_start|>` and no start token
        # (its tokenizer adds none), and a session would push one ahead of it
        # (`ApplyPromptTemplates`); litert-community's bundle names none either.
        del source_model_artifacts, export_config, exported_model_artifacts
        llm_metadata.ClearField("start_token")
        return llm_metadata


extension.register_model_extension(override=True)(LitetuneInternVlExtension)
'''
