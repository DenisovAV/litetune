# Pictures for more than one model: the per-family picture spec

`litetune` first trained, converted and verified pictures for one checkpoint,
`google/gemma-4-E2B-it`, with its constants at the top of
`src/litetune/llm_images.py`. This note describes how a second model,
`LiquidAI/LFM2.5-VL-450M`, a third, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, and a
fourth, `OpenGVLab/InternVL3-1B-hf`, were added without changing Gemma 4 E2B's path.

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
Gemma 4 E2B's spec (`checkpoint_spec`), as every record was read before. A
`litetune.json` that names no base at all is read against the spec whose exact
id `--base-model` gives, if it gives one; a record that then does not hold is
refused with a message that says the base is missing.

Two kinds of field are optional and empty for Gemma, which keeps its configs,
specs and reports byte-identical:

- `script`, which holds what the training and reference scripts do in place of
  Gemma's defaults. These are the processor settings, the size a picture is
  resized to, and the placeholder.
- `bundle_image_fields`, `encoder_rows` and `vision_extension`, which convert
  reads back or writes.

`ModelRules.auto_model` names the transformers class a family loads with. It
is set for LFM2.5-VL, SmolVLM2 and InternVL3. The training script, the float reference, the
decision reference and `convert`'s int4 GPTQ and int4-tuned steps (`int4_gptq.loader_fields`, from
the family `--base-model` names where it is given) read it, and fall back to `AutoModelForCausalLM`.

## LFM2.5-VL-450M

### Training

Training follows what the converted bundle does to a picture:

- The processor runs with `do_image_splitting=False`.
- Every picture is resized straight to 512 x 512, bilinear. LiteRT-LM's LFM2
  processor resizes this way for a bundle whose metadata sets
  `image_tensor_height` and `image_tensor_width`.
- Each picture becomes 256 `<image>` tokens.

The rows are rendered with the template every LFM2.5-VL-450M bundle carries,
`litert-lm-v0.20.0-lfm2-vl-litetune.jinja`, pinned by sha256 (`fbb9ec40...`):
LiteRT-LM v0.20.0's LFM2 template with the five edits of LFM2.5's packaged template
and one that reads a message's content as a string as well as a list of parts. Until
2026-12-24 they were rendered with the checkpoint's own `chat_template.jinja` at
`fc6221ca` (sha256 `309e586e...`,
`tests/fixtures/lfm2.5-vl-450m-fc6221c.chat_template.jinja`). Through transformers
the two give a row with a picture the same prompt and the same ending after its
answer (`tests/test_lfm_vl.py`), so the picture runs measured before stand. A
checkpoint whose record names the old digest is refused by `convert`; train it again.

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
carries the same packaged template as a picture bundle.

They export through a second litert-torch module,
`lfm2_vl_export.TEXT_EXTENSION_SOURCE`, named by the rule
(`ModelRules.export_extension`). For text alone, litert-torch 0.11.1's `lfm2_vl`
extension names `AutoModelForImageTextToText` as the loader, and the exporter
looks the name up in `transformers.__dict__`. transformers' lazy module holds it
there only once it has been read, so without the module the export failed with
`KeyError: 'AutoModelForImageTextToText'`. The module reads it and does nothing
else.

Tool calls take LFM2's tool path (`_LFM2_TOOL_PATH_REASON`) through that template.
The checkpoint's own template could not train one:

- It closes a reply with `<|im_end|>` only where the reply has text. After a call
  alone it writes nothing, so `tune`'s check of what follows a call refuses it.
  With the tool path enabled on it in a private copy, `prepare` refused 60
  google/mobile-actions rows on that ground.
- It writes a string argument between double quotes as it stands
  (`format_arg_value`), and with tools it opens the system turn with the date of
  the day it renders (`strftime_now`).

The packaged template ends a call with `<|im_end|>`, writes a string argument
quoted and escaped as LFM2.5-350M's own does, and writes the list of tools as
LFM2.5's own templates do, without the date. Without tools it renders every
single-turn case as the checkpoint's own does. A run with `--declarations` renders
its rows through it in `prepare` and `tune` (`ModelRules.declarations_train_template`),
and the checkpoint `tune` writes carries it as its own `chat_template.jinja`, so the
float reference, the rendering check and GPTQ render what was trained. A reference
that recorded no declarations, the base or a run on plain text, verified with them is
rendered through the packaged template too (`verify._bundle_chat_template`), the prompt
its bundle is sent; its own would add the day's date. For a checkpoint trained with
declarations `convert` refuses a metadata override, which would replace the template
the bundle carries. Rows
with a picture and declarations stay refused. The measurement is in
[MEASUREMENTS.md](../../MEASUREMENTS.md#lfm2-and-lfm25-through-the-runtimes-tool-path).

Decisions on text rows take the same paths as the other LFM families. Their
reference loads through `auto_model`. A smoke ran on 2026-12-23: a banking77
`noul` question ("Is the customer asking about a bank card?"), 40 rows trained
on MPS, converted at int8 and at fp32, then verified on 20 held-out and 16
calibration rows on the CPU. The runtime scored an Engine per option, as for
every LFM bundle. It agreed with the reference on 0.95 of rows, the float twin
was within 1.65e-4 nats, and accuracy was 0.65 against the reference's 0.70.
On emotion (16,000 training rows, 300 verified) the int8 bundle passed on the CPU, and the fp32
bundle agreed with the reference on every row; on the GPU `verify` refuses an LFM2 family's decision by design
([Every family on emotion](../../MEASUREMENTS.md#every-family-on-emotion)).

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
row's soft tokens from those ids and says so if any is not 256. It holds the
ids the processor writes around each picture to the reference tokenizer's ids
for the two markers and the soft token, not to the folder's own. The rendering
check renders the turn with its image part on both sides.

LiteRT-LM turns a picture upright by its EXIF Orientation before it resizes
it. `tune`, the int4 calibration and `verify`'s reference turn it the same way
when they decode it, reading the tag where LiteRT-LM reads it: a JPEG's EXIF
segment or a PNG's `eXIf` chunk. onnxruntime-genai 0.20.0 opens a picture's
pixels as stored, so `verify` hands it an upright copy of a picture that
carries an Orientation other than 1, and an app does the same before
`og.Images.open`.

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
- `convert litertlm` and `convert onnx` refuse a picture checkpoint whose kept
  bundle template, processor or tokenizer files are not the ones `tune`
  recorded, and one whose records disagree on whether it was trained on
  pictures: its `litetune.json`, the template kept beside it, and the
  `images` of the `train_config.json` and of the `tune.json` request beside it.
  A record beside it is ignored where it is provably another checkpoint's: its
  `model_dir` is still on this machine and is not this checkpoint, or it names
  another base than the checkpoint's `litetune.json`. A checkpoint that keeps
  no bundle template, records no `images`, and whose `litetune.json` or
  `--base-model` names a model `tune` does not train on pictures is converted
  without reading those records. The GPTQ step and `int4-tuned` refuse the same records, so its int4
  is not calibrated on text.

### int4 on LiteRT

GPTQ for an int4 recipe loads the checkpoint with the rule's `auto_model`
(`int4_gptq.loader_fields`), since transformers 5.27.1 maps `lfm2_vl` to
`AutoModelForImageTextToText` alone.
`--recipe int4` runs GPTQ on the training rows with their pictures: each row
rendered as `tune` trained it (`build_image_examples`, the bundle template kept
beside the checkpoint, the checkpoint's processor), and the language model given
`inputs_embeds` with the picture spliced in by the checkpoint's own vision tower and
projector, computed once in float (`int4_gptq.picture_rows`). Only the language
model's weights go on the grid; the vision encoder and projector are the exporter's.
The parent first holds the rows file to what `tune` holds a split to
(`llm_images.split_media`).

Measured on 2026-12-23 on a beans checkpoint (865 training pictures, LoRA, 2 epochs on
MPS; 300 held out): GPTQ on 256 of the training rows (76,528 tokens, 256 soft tokens a
picture), 1,161 s on the Mac's CPU, no layer rounded to nearest; the bundle check found
its 93 int4 weights to be the 93 GPTQ wrote.
On the 300 held-out pictures, exact text, against the float reference's 0.8267:

| bundle | bytes | backend | int4 | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|---|
| int4 | 340,084,928 | CPU | 0.8233 | +0.0033 ±0.0196, unresolved, 9 of 300 discordant | 0.9700 |
| int4 | 340,084,928 | GPU (Apple M5 Pro) | 0.8100 | +0.0167 ±0.0173, unresolved, 7 of 300 discordant | 0.9767 |

### int4-tuned

`--recipe int4-tuned`, on LiteRT and ONNX, tunes on the same kind of rows: each drawn
row rendered as for GPTQ, given to the language model as `inputs_embeds` with the picture
spliced in by the float model's own vision tower and projector, for the float teacher and
the int4 student alike. The KL is taken from the picture's last soft token to the row's
last but one (`int4_tune.picture_rows_for`). The vision tower stays on the CPU and is not
tuned. `convert onnx` runs this GPTQ step and the tuning in the `export-vision`
environment, whose processor dependencies the ONNX build environment lacks.

Measured on 2026-12-24 on the same checkpoint and the same 300 held-out pictures, against
the float reference's 0.8267. Tuning ran on MPS, 400 steps on 768 rows with 96 held back.
On LiteRT it tuned 93 weights' block scales and 45 norms, and the held-back KL went from
0.04904 to 0.00861. The bundle check found its 93 int4 weights to be the 93 the tuning
wrote. On ONNX it tuned 92 weights and 45 norms, KL 0.01315 to 0.00152. The writer filled
64 of 64 4-bit nodes in each of the three folders and read every value back exactly. The
ONNX rows are the held-out pictures re-encoded as PNG, as for the ONNX measurements above.

| file | bytes | backend | int4-tuned | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|---|
| LiteRT | 340,084,928 | CPU | 0.8333 | −0.0067 ±0.0226, unresolved, 12 of 300 discordant | 0.9600 |
| LiteRT | 340,084,928 | GPU (Apple M5 Pro) | 0.8267 | 0.0000 ±0.0185, unresolved, 8 of 300 discordant | 0.9733 |
| ONNX `cpu-int4-tuned` | 945,096,837 | CPU | 0.8333 | −0.0067 ±0.0131, unresolved, 4 of 300 discordant | 0.9867 |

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

`--recipe int4` runs GPTQ, which loads the checkpoint with the rule's `auto_model`,
on the training rows with their pictures, as for LFM2.5-VL ([int4 on
LiteRT](#int4-on-litert)). The vision graphs are quantized by the exporter. On the
smoke checkpoint GPTQ ran on 40 rows of 64 soft tokens a picture and rounded no layer
to nearest.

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

On emotion (16,000 training rows, 300 verified) the int8 bundle passed on the CPU and on the
GPU, and the fp32 bundle agreed with the reference on every row ([Every family on emotion](../../MEASUREMENTS.md#every-family-on-emotion)).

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
onnxruntime against the module it was exported from, each within 1e-4 of the largest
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
| LiteRT int4 | CPU | 0.55 | 10 |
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
ten ONNX folders of the four recipes were built and published. The LiteRT int4 row
is GPTQ on the rows with their pictures; calibrated on the rows' text, the same
checkpoint's int4 bundle scored 0.35 with 6 rows discordant.

## InternVL3-1B

`OpenGVLab/InternVL3-1B-hf` at `014c0583` is a Qwen2 text decoder behind an InternViT
vision tower (`InternVLForConditionalGeneration`, transformers-native). Its spec is
`llm_images.INTERNVL3_1B`, and its rule loads it with `AutoModelForImageTextToText`.

### Training

- The processor runs with `crop_to_patches=False` and `do_resize=False`. Every picture
  is resized straight to 448 x 448 first, as LiteRT-LM v0.21.0's FastVLM processor
  resizes it for a bundle whose metadata sets `image_tensor_height` and
  `image_tensor_width` 448.
- Each picture becomes `<img>`, 256 `<IMG_CONTEXT>` tokens and `</img>`: 1,024 patches
  of 14 x 14, merged 2 x 2 by the projector's pixel shuffle.
- The rows are rendered with the template the bundle carries,
  `src/litetune/templates/internvl3-1b-fast-vlm.jinja`. It is the checkpoint's own,
  from `chat_template.jinja` at `014c0583`
  (`tests/fixtures/internvl3-1b-hf-014c058.chat_template.jinja`), with one edit: an
  image part, `<IMG_CONTEXT>` and a newline there, is written
  `<img><image_soft_token></img>` and the newline. For training, the markers and
  `<image_soft_token>` are replaced with `<IMG_CONTEXT>`, so the processor gets the
  prompt the checkpoint's own template gives. A text turn renders as the
  checkpoint's own template renders it (`tests/test_internvl3.py`).
- LoRA covers the seven projections, scoped to `language_model`: the vision tower
  uses `q_proj`, `k_proj` and `v_proj` too, 72 modules beside the text decoder's 168.
  The vision tower, the projector and the token embeddings are frozen and checked
  unchanged after the merge.

### Conversion

litert-torch 0.11.1 has no extension for the `internvl` model type.
`src/litetune/fast_vlm_export.py` holds litetune's, as for SmolVLM2:

- The encoder is the vision tower with ImageNet's normalisation in front, its class
  row dropped, and the projector's pixel shuffle behind it: `[1, 448, 448, 3]` in
  [0, 1] to `[1, 256, 4096]`. These are the steps of transformers 5.27.1's
  `InternVLModel.get_image_features` at the checkpoint's `vision_feature_layer` -1
  and `vision_feature_select_strategy` "default", which the module checks.
- The adapter is the projector, `[1, 256, 4096]` to `[1, 256, 896]`, so the encoder
  gives as many rows as the adapter gives tokens (google-ai-edge/LiteRT-LM#3246).
- The bundle is typed `fast_vlm` at 448 x 448 and carries no start token, for the
  reason SmolVLM2's carries none.
- The text config's rope is `dynamic` with factor 2. transformers 5.27.1 recomputes
  its frequencies only for a sequence longer than `max_position_embeddings`, 32,768,
  in a branch `torch.export` cannot trace. Below that length it is the default rope:
  on the checkpoint the inverse frequencies and the outputs over 4,096 positions were
  equal. The extension writes the default rope into the config it exports, and
  refuses a cache longer than 32,768.

The template uses no filter litetune's renderer reads otherwise than LiteRT-LM's
MiniJinja, so the bundles carry no conversation-check limitation.

### int4

As for SmolVLM2: GPTQ loads the checkpoint with the rule's `auto_model` and
calibrates on the training rows with their pictures (256 soft tokens a picture); the
vision graphs are quantized by the exporter.

GPTQ takes the longest stack of layers in the checkpoint as the decoder's. InternViT's
stack is as long as the Qwen2 decoder's, 24, and comes first, so GPTQ put the vision
tower on the grid and left the decoder float. The export of those weights failed and
convert exported the recipe rounded to nearest, with that caveat. Between stacks of
the same length GPTQ now takes the one under transformers' `get_decoder()`
(`int4_gptq.decoder_layers`). On the smoke checkpoint it then ran on 40 rows, put
169 weights on the grid (the decoder's and `lm_head`) and rounded no layer to
nearest.

On a beans checkpoint (865 training pictures; 300 held out, float reference 0.8600),
`--recipe int4` cost +0.0200 ±0.0226 on the CPU and +0.0333 ±0.0244 on the GPU, the
latter resolved ([InternVL3-1B on beans pictures](../../MEASUREMENTS.md#internvl3-1b-on-beans-pictures)). `--recipe
int4-tuned` on the same checkpoint, measured on 2026-12-24, tuned 169 weights' block scales,
49 norms and the 72 q/k/v biases on MPS; the held-back KL went from 0.10559 to 0.01893. The
bundle check found its 169 int4 weights to be the 169 the tuning wrote. Each tuned norm and
bias was placed under its own key (no two of the checkpoint's 121 language-model norms and
biases hold equal values):

| bundle | bytes | backend | int4-tuned | cost of conversion (paired) | agreement with the reference |
|---|---|---|---|---|---|
| int4-tuned | 675,630,912 | CPU | 0.8533 | +0.0067 ±0.0185, unresolved, 8 of 300 discordant | 0.9733 |
| int4-tuned | 675,630,912 | GPU (Apple M5 Pro) | 0.8467 | +0.0133 ±0.0207, unresolved, 10 of 300 discordant | 0.9667 |

### Text rows: tool calls and decisions

No tool path is recorded (`_INTERNVL3_NO_TOOL_PATH_REASON`): neither the checkpoint's
template nor the bundle's reads `tools` (`test_neither_template_reads_tools`).

A decision smoke ran on 2026-12-23 on the question SmolVLM2's did: 40 rows trained
on MPS, converted at int8 and at fp32 as text bundles, then verified on 20 held-out
and 16 calibration rows on the CPU. The runtime scored by `rewind` in mode `plain`,
picked by its self-check. The float twin was within 1.07e-4 nats of the reference.
On the held-out rows the reference's accuracy was 0.70; 12 of the 20 are "yes".

- The fp32 bundle agreed with the reference on every row (mean KL 3.21e-10), and
  verify passed.
- The int8 bundle agreed on 0.90 of rows (mean KL 2.08e-2), and verify refused it at
  the 0.95 gate. Its accuracy was 0.60, 2 rows discordant, which 20 rows do not
  resolve.

On emotion (16,000 training rows, 300 verified) the int8 bundle passed on the CPU and on the
GPU, and the fp32 bundle agreed with the reference on every row ([Every family on emotion](../../MEASUREMENTS.md#every-family-on-emotion)).

### ONNX: the same layout at 448 x 448

onnxruntime-genai 0.20.0's builder has no InternVL model. The folder is built in
litetune's own layout and typed `lfm2_vl`, as SmolVLM2's is:

- `vision.onnx` is the encoder and projector above, in fp32 in every folder.
- `model.onnx` is the builder's decoder from the text tower saved as a
  `Qwen2ForCausalLM` checkpoint with the default rope, with `exclude_embeds=true`.
- `<img>` is renamed `<|image_start|>`, `</img>` `<|image_end|>` and `<IMG_CONTEXT>`
  `<image>` in the folder's tokenizer, so the `lfm2_vl` runtime's expansion of a
  picture is the checkpoint processor's.
- `chat_template.jinja` is the bundle's template with the image part written
  `<image>`.
- The processor resizes straight to 448 x 448 and normalises with ImageNet's mean and
  std, as `tune` trained.
- verify counts a picture's soft tokens by the folder's name for the placeholder,
  `<image>` (`verify._folder_image_token`).

The parts are checked as SmolVLM2's are. On the smoke checkpoint the vision rows were
0 of the largest value from transformers', `vision.onnx`'s 1.5e-5 from the module it
was exported from, and the text logits 4e-6. The tolerance was 1e-5 before
InternVL3; its 24 fp32 vision layers of 1,024 put onnxruntime's rows above that, so
it is 1e-4 for every family.

### Measured

On 2026-12-23 on a beans smoke checkpoint (40 training pictures, LoRA, 2 epochs on
MPS, 303 s; loss 1.39 to 0.20), on 20 held-out pictures, against the float reference's
0.60:

| file | bytes | backend | candidate | discordant rows |
|---|---|---|---|---|
| LiteRT fp32 | 2,839,777,088 | CPU | 0.55 | 1 |
| LiteRT fp16 | 1,580,715,840 | CPU | 0.55 | 1 |
| LiteRT int8 | 961,662,784 | CPU | 0.55 | 1 |
| LiteRT int8 | 961,662,784 | GPU (Apple M5 Pro) | 0.55 | 1 |
| LiteRT int4 | 675,630,912 | CPU | 0.60 | 0 |
| ONNX `cpu-fp32` | 3,767,397,594 | CPU | 0.55 | 1 |
| ONNX `webgpu-fp32` | 3,767,398,290 | WebGPU | 0.55 | 1 |
| ONNX `webgpu-fp16` | 2,503,808,051 | WebGPU | 0.55 | 1 |
| ONNX `cpu-int8` | 2,347,969,489 | CPU | 0.55 | 1 |
| ONNX `webgpu-int8` | 2,040,974,981 | WebGPU | 0.55 | 1 |
| ONNX `cpu-int4` | 2,178,917,995 | CPU | 0.55 | 1 |
| ONNX `webgpu-int4` | 1,871,923,458 | WebGPU | 0.55 | 1 |

The seven ONNX folders, int4 among them, generated the same ids on every row; the
LiteRT int4 bundle, GPTQ on the rows with their pictures, agreed with the reference
on every row. Calibrated on the rows' text, it scored 0.50 with 4 rows discordant and
agreed on 0.60 of rows. No cost resolves at 20 rows. On every run the rendering check found the same ids on both sides for all 20
rows, and the GPU runs observed the candidate's process working on the GPU. All ten
ONNX folders of the four recipes were built and published.
