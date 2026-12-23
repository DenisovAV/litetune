# Pictures for more than one model: the per-family picture spec

Until this change `litetune` trained, converted and verified pictures for one
checkpoint, `google/gemma-4-E2B-it`, and its constants sat at the top of
`src/litetune/llm_images.py`. This note describes how a second model,
`LiquidAI/LFM2.5-VL-450M`, and a third, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`,
were added without changing Gemma 4 E2B's path.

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
- GPTQ for an int4 recipe loads the checkpoint with the rule's `auto_model`
  (`int4_gptq.py`), since transformers 5.27.1 maps `lfm2_vl` to
  `AutoModelForImageTextToText` alone. No int4 LiteRT recipe has been run on this
  checkpoint.

## SmolVLM2-500M

`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at `4cde9d20` is a Llama text decoder
behind a SigLIP vision tower (`SmolVLMForConditionalGeneration`). Its spec is
`llm_images.SMOLVLM2_500M`, and its rule loads it with `AutoModelForImageTextToText`.

### Training

- The processor runs with `do_image_splitting=False` and `do_resize=False`. Every
  picture is resized straight to 512 x 512 first, as LiteRT-LM v0.21.0's FastVLM
  processor resizes it for a bundle whose metadata sets `image_tensor_height` and
  `image_tensor_width` 512.
- Each picture becomes 64 `<image>` tokens: 1,024 patches of 16 x 16, merged 4 x 4.
- The rows are rendered with the template the bundle carries,
  `src/litetune/templates/smolvlm2-500m-fast-vlm.jinja`. It is the checkpoint's
  own, from `chat_template.json` at `4cde9d20`
  (`tests/fixtures/smolvlm2-500m-4cde9d2.chat_template.jinja`), with one edit: an
  image part is written
  `<fake_token_around_image><global-img><image_soft_token><fake_token_around_image>`,
  the processor's markers around `<image_soft_token>`, where the FastVLM processor
  puts a picture's soft tokens. For training, `<image_soft_token>` is replaced with
  `<image>`, so the processor gets the prompt the checkpoint's own template gives.
  A text turn renders as the checkpoint's own template renders it
  (`tests/test_smolvlm2.py`).
- LoRA covers the seven projections, scoped to `text_model`: the vision tower uses
  `q_proj`, `k_proj` and `v_proj` too. The vision tower, the connector and the token
  embeddings are frozen and checked unchanged after the merge.

litert-community's `SmolVLM2-500M.litertlm` carries a template of its own. That
template drops the newline after `<end_of_utterance>` and adds a space before the
text after a picture, so it renders a text turn otherwise than the checkpoint's own.
litetune does not use it.

### Conversion

litert-torch 0.11.1 has no extension for the `smolvlm` model type.
`src/litetune/fast_vlm_export.py` is litetune's, and `convert` names it with
`--extension_modules`, as for LFM2.5-VL:

- The encoder is the vision tower with the processor's normalisation in front and
  the connector's pixel shuffle behind it: `[1, 512, 512, 3]` in [0, 1] to
  `[1, 64, 12288]`.
- The adapter is the connector's projection, `[1, 64, 12288]` to `[1, 64, 960]`. The
  encoder thus gives as many rows as the adapter gives tokens
  (google-ai-edge/LiteRT-LM#3246).
- The bundle is typed `fast_vlm` at 512 x 512 and carries no start token. The
  template prints `<|im_start|>`, and LiteRT-LM v0.21.0 also sends the start
  token's text ahead of a session's first turn, so a bundle with both reads the
  prompt with two.

`convert` reads the bundle back for the `fast_vlm` type, its two image fields and
the rows of its two vision graphs, and refuses one that differs.

Text rows export through the same module, which names
`AutoModelForImageTextToText` for the exporter. Their bundle is a text bundle with
no vision graph.

Every bundle carries the limitation that its conversation check was skipped: the
template uses the filter `capitalize`, which litetune's renderer does not render as
LiteRT-LM's MiniJinja does.

### int4

`--recipe int4` runs GPTQ, which loads the checkpoint with the rule's `auto_model`.
Its calibration rows are the training rows' prompts and completions as text
(`int4_gptq.rows_of`): a picture row is read without its picture. The vision graphs
are quantized by the exporter. On the smoke checkpoint GPTQ ran on 40 rows and
rounded no layer to nearest.

### Text rows: tool calls and decisions

No tool path is recorded (`_SMOLVLM2_NO_TOOL_PATH_REASON`). Neither the
checkpoint's template nor the bundle's reads `tools`: given declarations, each
renders the prompt it renders without them, and neither writes a tool call or a
tool's response (`test_neither_template_reads_tools`).

A decision smoke ran on 2026-12-23: a banking77 `noul` question ("Is the customer
asking about a bank card?"), 40 rows trained on MPS, converted at int8 and at fp32,
then verified on 20 held-out and 16 calibration rows on the CPU. The runtime scored
by `rewind` in mode `plain`, picked by its self-check. The float twin was within
1.91e-4 nats of the reference.

- The fp32 bundle as the candidate agreed with the reference on every row (mean KL
  1.06e-10), and verify passed.
- The int8 bundle agreed on 0.70 of rows (mean KL 4.74e-2), and verify refused it
  at the 0.95 gate. Its accuracy equalled the reference's, 0.45, which is below the
  0.65 share of the majority answer: this smoke's tuned model is not a usable
  decider.

### ONNX: litetune's own layout

onnxruntime-genai 0.20.0's builder has no SmolVLM2 model. A SmolVLM2 folder is
built in litetune's own layout (`src/litetune/onnx_own_layout.py`) and typed
`lfm2_vl`, whose runtime takes a vision model, an embeddings model and a decoder:

- `vision.onnx` is the same encoder and connector, exported by `torch.onnx`'s dynamo
  exporter at opset 21, in fp32 in every folder. Its node metadata is cleared,
  since it holds the exporting machine's paths.
- `embeddings.onnx` puts the picture's rows in place of its image tokens, in the
  decoder's `inputs_embeds` type.
- `model.onnx` is the builder's decoder from the text tower saved as a Llama
  checkpoint, with `exclude_embeds=true`.
- `<global-img>` is renamed `<|image_start|>` and `<fake_token_around_image>`
  `<|image_end|>` in the folder's tokenizer, which is where the `lfm2_vl` runtime
  reads them.
- `chat_template.jinja` is the bundle's template with the image part written
  `<|image_end|><image>`. onnxruntime-genai 0.20.0's template engine has no
  `capitalize`, so the role names are written out.
- The processor resizes straight to 512 x 512 and normalises with mean and std 0.5,
  as `tune` trained.

Each graph is checked against the checkpoint before the folder is written: text
logits, the vision rows against `get_image_features`, and `vision.onnx` under
onnxruntime against the module it was exported from, each within 1e-5 of the largest
value. On the smoke checkpoint, on one random picture and one prompt, the largest
difference was 2e-6 of the largest value.

The rendering check's reference side renders the picture's part as the folder's
template writes it (`OwnLayout.reference_image_form`).

### Measured

On 2026-12-23 on the beans smoke checkpoint (40 training pictures, LoRA, 2 epochs on
MPS), on 20 held-out pictures, against the float reference's 0.65:

| file | backend | candidate | discordant rows |
|---|---|---|---|
| LiteRT fp32 | CPU | 0.65 | 0 |
| LiteRT fp16 | CPU | 0.65 | 0 |
| LiteRT int8 | CPU | 0.55 | 2 |
| LiteRT int8 | GPU (Apple M5 Pro) | 0.70 | 1 |
| LiteRT int4 | CPU | 0.35 | 6 |
| ONNX `cpu-fp32` | CPU | 0.65 | 0 |
| ONNX `webgpu-fp32` | WebGPU | 0.65 | 0 |
| ONNX `webgpu-fp16` | WebGPU | 0.60 | 1 |
| ONNX `cpu-int8` | CPU | 0.65 | 2 |
| ONNX `webgpu-int8` | WebGPU | 0.65 | 0 |
| ONNX `cpu-int4` | CPU | 0.40 | 7 |
| ONNX `webgpu-int4` | WebGPU | 0.40 | 7 |

A discordant row is one that only one side answers correctly. No cost resolves at
20 rows. On every run the rendering check found the same ids on both sides for all
20 rows, and the GPU runs observed the candidate's process working on the GPU. All
ten ONNX folders of the four recipes were built and published.
