# Pictures for more than one model: the per-family picture spec

Until this change `litetune` trained, converted and verified pictures for one
checkpoint, `google/gemma-4-E2B-it`, and its constants sat at the top of
`src/litetune/llm_images.py`. This note describes how a second model,
`LiquidAI/LFM2.5-VL-450M`, was added without changing Gemma 4 E2B's path.

## The spec

`llm_images.PictureSpec` collects what a picture path needs to know about one
checkpoint:

- the soft tokens per picture and the patches per token;
- the placeholder and the two markers;
- the tensors the merge must leave alone;
- the bundle template, pinned by revision and sha256;
- the flags the exporter is given and the families refused by name;
- what the converted bundle must carry.

`PICTURE_SPECS` holds one entry per checkpoint. `GEMMA4_E2B` is built from the
module's existing constants, so every Gemma reading is the value it was before.

The spec is found by the id, or through the base named in a checkpoint's
`litetune.json`. It is never found by the family's patterns, because the
template, processor and budget belong to that checkpoint
(`picture_spec_for`). A record whose base names no spec is read against
Gemma 4 E2B's spec (`checkpoint_spec`), as every record was read before.

Two kinds of field are optional and empty for Gemma, which keeps its configs,
specs and reports byte-identical:

- `script`, which holds what the training and reference scripts do in place of
  Gemma's defaults. These are the processor settings, the size a picture is
  resized to, and the placeholder.
- `bundle_image_fields`, `encoder_rows` and `vision_extension`, which convert
  reads back or writes.

`ModelRules.auto_model` names the transformers class a family loads with. It
is set only for LFM2.5-VL. The training script, the float reference and the
decision reference read it, and fall back to `AutoModelForCausalLM`.

## LFM2.5-VL-450M

### Training

Training follows what the converted bundle does to a picture:

- The processor runs with `do_image_splitting=False`.
- Every picture is resized straight to 512 x 512, bilinear. LiteRT-LM's LFM2
  processor resizes this way for a bundle whose metadata sets
  `image_tensor_height` and `image_tensor_width`.
- Each picture becomes 256 `<image>` tokens.

The rows are rendered with the checkpoint's own `chat_template.jinja` at
`fc6221ca`. That template is pinned by sha256, and
`tests/fixtures/lfm2.5-vl-450m-fc6221c.chat_template.jinja` holds it.

LoRA uses LFM2's eight projection names and is scoped to `language_model`. The
merge must leave the vision tower, the projector and the token embeddings
unchanged, and their hashes are checked.

### Conversion

Conversion passes `--task=image_text_to_text --export_vision_encoder=True` and a
litert-torch extension, `src/litetune/lfm2_vl_export.py`. `convert` writes the
extension into the output directory and names it with `--extension_modules`.

The extension moves the projector's 2 x 2 unshuffle into the encoder. The
encoder then gives 256 rows of 3,072 values, and the adapter takes those 256
rows. This matters because LiteRT-LM v0.21.0 copies only as many encoder rows
as the adapter gives tokens (google-ai-edge/LiteRT-LM#3246). With the stock
export, the adapter sees part of the picture.

After the export, the repack reads the bundle back:

- the `lfm2` model type and its image fields;
- the two vision graphs' input and output shapes, read with the builder's own
  TFLite schema.

`convert` refuses a bundle whose encoder rows differ from its adapter's, or
from 256. It also refuses one whose image fields size a picture otherwise. The
int8 recipe is the family's default (`dynamic_wi8_afp32`).

### Text rows

The checkpoint's text rows are an LFM2 checkpoint's, typed `lfm2`. Their bundle
carries the checkpoint's own template, from its repository.

No tool path is recorded for them, for two reasons:

- The template writes a string argument between double quotes as it stands
  (`format_arg_value`). An argument that holds a quote then stops being the
  Python string LFM2's reader parses. This is the reason LFM2.5-230M's tool
  path is not claimed either.
- No call has been measured through this bundle.

So declarations are refused, as for any family with no tool channel.
Decisions on text rows take the same paths as the other LFM families. Their
reference loads through `auto_model`.

### What stays refused

- Rows with a picture and declarations, or a picture and a decision, are
  refused, as they are for Gemma 4 E2B.
- `convert onnx` refuses the family by name.
- GPTQ for an int4 recipe has not been taught the family. Its script loads
  with `AutoModelForCausalLM` (`int4_gptq.py`), and transformers 5.27.1 maps
  `lfm2_vl` to `AutoModelForImageTextToText` alone. No int4 recipe has been run
  on this checkpoint.
