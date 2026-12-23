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

They export through a second litert-torch module,
`lfm2_vl_export.TEXT_EXTENSION_SOURCE`, named by the rule
(`ModelRules.export_extension`). For text alone, litert-torch 0.11.1's `lfm2_vl`
extension names `AutoModelForImageTextToText` as the loader, and the exporter
looks the name up in `transformers.__dict__`. transformers' lazy module holds it
there only once it has been read, so without the module the export failed with
`KeyError: 'AutoModelForImageTextToText'`. The module reads it and does nothing
else.

No tool path is recorded for them (`_LFM2_VL_NO_TOOL_PATH_REASON`):

- The template closes a reply with `<|im_end|>` only where the reply has text.
  After a call alone it writes nothing, so `tune`'s check of what follows a call
  refuses it. With the tool path enabled in a private copy, `prepare` refused
  60 google/mobile-actions rows on that ground.
- It writes a string argument between double quotes as it stands
  (`format_arg_value`), which is why LFM2.5-230M's tool path is not claimed
  either.

The runtime itself reads this checkpoint's calls. Through LiteRT-LM 0.21.0's
tool path, the untuned checkpoint's int8 bundle rendered the seven declarations
with that template (`strftime_now` included) and returned calls on 17 of 20
prompts, the one expected call exactly on 10.

So declarations are refused, and the refusal names the reason.

Decisions on text rows take the same paths as the other LFM families. Their
reference loads through `auto_model`. A smoke ran on 2026-12-23: a banking77
`noul` question ("Is the customer asking about a bank card?"), 40 rows trained
on MPS, converted at int8 and at fp32, then verified on 20 held-out and 16
calibration rows on the CPU. The runtime scored an Engine per option, as for
every LFM bundle. It agreed with the reference on 0.95 of rows, the float twin
was within 1.65e-4 nats, and accuracy was 0.65 against the reference's 0.70.

### ONNX

`convert onnx` builds the checkpoint with onnxruntime-genai 0.20.0's builder
and `--extra_options exclude_embeds=true` (`onnx_convert.FAMILY_OPTIONS`). That
option routes `Lfm2VlForConditionalGeneration` to the builder's `LFM2VLModel`,
which writes `vision.onnx`, `embeddings.onnx` and `model.onnx`, and the
`vision` and `embedding` sections of `genai_config.json`. Without it the
builder writes the decoder alone. The int4 recipe's option joins it in one
`--extra_options` list, which is how the builder reads them. Other families'
command lines are unchanged.

The checkpoint's own processor files stay in the tuned checkpoint, which is
where the builder reads them. The folder's `processor_config.json` is
onnxruntime-extensions' form, which the builder writes in their place.

The builder writes the processor's resize with `smart_resize` 1, which keeps a
picture's aspect and snaps it to the patch grid. `tune` and the LiteRT bundle
resize straight to 512 x 512. So `convert` rewrites the step to `smart_resize`
0 at 512 x 512, and a recipe whose folder lacks a graph, the vision section or
that resize is not published (`onnx pictures <recipe>`). An 800 x 400 picture
took 242 image tokens as built and 256 after the rewrite. After the rewrite,
that picture as a PNG gave the trained processor's pixel values to 1.2e-7; as a
JPEG they differed by up to 0.125, since the two sides decode a JPEG with
different code.

`verify` sends a picture row's file through `og.Images.open` and the folder's
multimodal processor, and gives the generator the processor's ids. It refuses
a folder whose processor does not resize to 512 x 512 straight. It counts each
row's soft tokens from those ids and says so if any is not 256. The rendering
check renders the turn with its image part on both sides.

onnxruntime-genai's `clear_providers` clears the decoder's providers alone,
and the builder gives the vision and embedding models the decoder's. So a
WebGPU or CUDA folder failed the convert probe's CPU load. The probe and the
rendering check now load such a folder from a temporary twin whose
`genai_config.json` names no provider for any model. Every other folder loads
as before.

All ten folders of the four recipes were built and published. Measured on
2026-12-23 on the beans smoke checkpoint (40 training pictures), on 20 held-out
pictures:

| folder | backend | candidate | reference | same answer |
|---|---|---|---|---|
| `cpu-fp32` | CPU | 0.75 | 0.70 | 19 of 20 |
| `webgpu-fp32` | GPU (Apple M5 Pro) | 0.75 | 0.70 | 19 of 20 |
| `cpu-int8` | CPU | 0.75 | 0.70 | 19 of 20 |
| `cpu-int4` | CPU | 0.70 | 0.70 | 12 of 20 |

Each row got 256 soft tokens and 294 prompt ids, and the rendering check
compared 20 rows with no mismatch. At fp32 and int8 the row that differs is the
same row. Its JPEG decoded by PIL and sent as a PNG, the fp32 folder gave the
reference's answer, so the difference comes from the two sides' JPEG decoders.
The int4 folder is the builder's k_quant: seven of its eight changed answers
became `bean_rust`. The fp16 folders were built and not measured.

### What stays refused

- Rows with a picture and declarations, or a picture and a decision, are
  refused, as they are for Gemma 4 E2B.
- GPTQ for an int4 recipe has not been taught the family. Its script loads
  with `AutoModelForCausalLM` (`int4_gptq.py`), and transformers 5.27.1 maps
  `lfm2_vl` to `AutoModelForImageTextToText` alone. No int4 recipe has been run
  on this checkpoint.
