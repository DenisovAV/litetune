# What verify checks, and what litetune checks for you

`verify` compares a converted model with its **float twin** — the same weights
before conversion, passed as `--reference` — on held-out rows. The rest of the site
calls it the float model; "twin" says that it is the converted model's own source
and not another checkpoint. The converted model
is a `.litertlm`, a folder `convert onnx` wrote, or a base with a LoRA file
(`--lora-file`) — or a Whisper's `.litertlm`, `.tflite` or ONNX folder, compared on word error rate
([Speech to text](tasks.md#speech-to-text-a-whisper)), or a robot policy's LiteRT or ONNX folder,
compared on its actions and on the tasks it completes in a simulator
([Robot actions](tasks.md#robot-actions-a-vla-policy)) — run on the CPU, on the GPU (`--backend gpu`), or on the NPU a file
was compiled for (`--backend npu`; a Whisper's graph runs on the CPU or the GPU). That is what makes
the difference between the two the conversion cost rather than a mixture of that
and whatever training did, and the verdict is the exit code
([Exit codes](reference.md#exit-codes)). Point it at a different checkpoint — an
untuned base, say — and pass `--reference-role untuned_base`, and both the
training gain and the conversion cost come back unavailable, because one number
cannot separate two effects. A `--max-conversion-cost` with that role is refused
before either model runs (exit 4): there is no cost for it to gate.

`convert litertlm` writes `source.json` beside each `.litertlm`: the file's sha256 and the
checkpoint it was converted from — a local folder by the digest of its files, a Hub id by
name. Before `verify` calls the difference in a language model's answers (`exact-text`,
`tool-call`, `json-schema`) a conversion cost it reads that record. A `--reference` that is
another checkpoint, or one it cannot show is the same (a Hub id against a local folder, a folder
retrained since), leaves the cost unavailable: the run is `unmeasured`, or `failed_harness`
under `--max-conversion-cost`. So does a `source.json` that cannot be read or describes another
file. A `.litertlm` with no `source.json` — from an earlier litetune, another tool, `--npu` or
`--lora-slots` — and an ONNX folder are measured as before, and the manifest records under
`limitations` that the reference was not shown to be their source. The finding is under
`reference.twin` in the manifest. With `--lora-file` the record is not read: it names what the
base was converted from, and the adapter's twin is the tuned checkpoint.

A Whisper's `convert.json` records the sha256 of the checkpoint's weights and `config.json`;
`verify` compares them with the reference's and, when they differ, measures no cost: the run is
`unmeasured`, or `failed_harness` under `--max-conversion-cost`. Without those digests on both
sides (a Hub id, or a folder from before the record) the manifest says under `limitations` that
the reference was not shown to be the file's source, and under `--max-conversion-cost` the run
is `failed_harness`.

A Whisper ONNX folder's files are compared with the sha256 its `convert onnx` recorded. A file
added beside them that loading the folder could read (a graph, external data, a config, a
tokenizer) fails the harness; hidden files such as Finder's `.DS_Store`, and reports (`.md`,
`.log`, `.csv`, a `.json` named as no config or tokenizer) are passed over. A folder whose record
holds no file digests is measured with that said under `limitations`, and is `failed_harness`
under `--max-conversion-cost`.

A decision model's verify reads the record too, and an embedding file's when one is there
(embedding converts write none: their convert.json ties the file to its checkpoint). On those
paths a record that shows another checkpoint, or cannot be read, refuses the run with
`failed_harness`, since they gate on agreement with the reference. Robot policies do not read
it.

The interval is Tango's score interval for a paired difference, and a gate reads its two ends.
Rows on which the two sides never disagreed bound the cost, they do not show it is zero: with
no disagreement the ends are ±z²/(n + z²), about ±3.84/n, so 73 agreeing rows read as 0.0000
within [−0.0500, +0.0500] and pass `--max-conversion-cost 0.05`, 72 do not, and none pass
`--max-conversion-cost 0`. Whether the interval holds zero is McNemar's test, so a gate at 0
and whether a difference is resolved read as they did under the earlier interval, except on one
to three rows that all favour the candidate, which passed a gate at 0 then and do not now. `--max-conversion-cost` takes a finite
number.

When the converted model scores worse than its float twin and the 95 % interval of
that difference excludes zero, the summary says so on the line under the status,
marked `⚠ conversion cost resolved: …`, with the metric, the value, the interval and
the number of rows (for a VLA policy, episodes) the two sides disagreed on; the
manifest carries the same text among its `limitations`. That holds on every path:
every scorer of a language model's answers (`exact-text`, `tool-call` and `json-schema`, a LoRA
file included), decisions, embeddings, Whisper's word error rate and VLA policies. It is a warning, not a verdict: it changes no status
and no exit code, and a resolved improvement is not warned about.

If you already have a `.litertlm` or an ONNX folder and the checkpoint it came from,
`verify` runs on its own; `--dump-rows rows.jsonl` lists the rows the converted model got wrong
([Which rows were wrong](#which-rows-were-wrong)). The float reference of a language model is
generated once: a complete reference run is kept under `LITETUNE_CACHE_DIR`, and a later
`verify` of another recipe with the same reference folder, rows, settings, environment, device
and host reuses it rather than generating it again
([Where litetune keeps things](reference.md#where-litetune-keeps-things)). Packaging the model with what
`verify` measured is `bundle`'s job:
[A tool-calling model, and the bundle step](formats.md#a-tool-calling-model-and-the-bundle-step).

## Rows with a video

For a checkpoint `tune` trained on rows with a video (SmolVLM2-500M, [Video](models.md#video)),
`verify` takes held-out rows with a video, each the frames and the text between them that
`prepare` wrote, and refuses them for a reference whose record says it was trained on no video
or by another recipe. Both sides get the frames as pictures of one user turn, as `tune` trained
them: the float reference through the checkpoint's own processor, 64 soft tokens a frame, with
the recipe's text between the frames; a `.litertlm` on LiteRT-LM as one image part a frame, the
PNG's bytes, with text parts between them, never a video part, and with `max_num_tokens` 8192,
the bundle's own, which LiteRT-LM on the GPU outside Apple platforms does not take from the bundle
([A `.litertlm` bundle](formats.md#a-litertlm-bundle-for-litert-lm-convert-litertlm)); an ONNX
folder on onnxruntime-genai as the images of one prompt, one placeholder a frame. `--backend npu`
refuses them: `convert litertlm --npu` compiles no vision encoder. Rows with a video are refused
for a reference with no video spec (Gemma 4, Qwen 3.5, a text model), whose split is read without
them, rather than scored as their text. A row whose turn on LiteRT-LM fills the engine's
`max_num_tokens` is that row's error, naming the tokens and the limit: LiteRT-LM ends a decode at
a full cache as at a stop token (`runtime/core/tasks.cc:155-157` at v0.21.0), and its Python
binding ends the stream on the engine's "Max number of tokens reached" without raising it
(`python/litert_lm/conversation.py:646-653`), so the answer would be cut where the reference's is
not.

That is the runtime's message shape, not what an application can send through flutter_edge_ai
today. flutter_edge_ai puts a message's images before or after its text and none between them
(`multimodal_order.dart:5-21`), and its `videoFrames` send LiteRT-LM a video item, which
LiteRT-LM 0.21.0 expands only for a Qwen4 bundle and refuses for SmolVLM2's `fast_vlm`. So a
video number from `verify` says what the converted model does with the turn it was trained on,
sent as the runtime takes it; an application gets it once it can send text between pictures.

## Which rows were wrong

The manifest carries scores, never your rows. Add `--dump-rows rows.jsonl` to
`verify` and it also writes every scored held-out row to that file, one JSON
object per line: `index` (0-based, counting the non-blank lines of `--data`;
the split format has no row id), `prompt`, `target`,
each side's answer and verdict under `candidate` and `reference` (`text`,
`correct`, and for `tool-call` the `call` it was read as and `name_correct`; on
the tool path both sides also list `calls` -- what the runtime returned for the
candidate, what litetune read from the reference's text -- and the candidate
says why the runtime gave no reply), `same_answer`, `same_verdict` and
`candidate_wrong`. For rows that give a schema, `target` is the JSON value,
each side also says whether its answer `conforms` to the schema, `same_answer`
compares the two answers as JSON values, and `constrained` holds the candidate's
reply under the schema. On the text and tool paths `correct` is the verdict the
scores were counted from. To see the converted model's misses:

```bash
jq -c 'select(.candidate_wrong)' rows.jsonl
```

A run that stops at the liveness checks (`failed_smoke`: empty answers, say) scores nothing,
and the file then holds the converted model's answer on every row it ran, unscored:
`candidate` has `text`, `empty` and `returncode`, and the reference's side is `null`. To see
the empty ones:

```bash
jq -c 'select(.candidate.empty)' rows.jsonl
```

The file stays local: the manifest records its path, sha256 and counts, and the
summary prints one line pointing at it. Before anything runs, `verify` refuses
a path that already exists (a dangling link included) or whose directory does
not. Whether the directory can be written is found out only at the end, when
the file is written there under a temporary name; it is then published by a
hard link, so it appears whole or not at all and never over another file. A
filesystem without hard links refuses that, and the run's verdict stands either
way, with the reason in the manifest and the summary.

A decision checkpoint writes every held-out row with `in_scope` and each side's
`top_option`, `top_probability`, `answer` (null where it abstains),
`top_correct` and `correct`. `top_correct` is what `accuracy` counts: the top
option is the target. `correct` is what the application does, which is not the
same counter: on an in-scope row the answer is the target, so an abstention is
not correct; on an out-of-scope row the answer is an abstention or the none
option, the rows the manifest counts as `out_of_scope_rejected` (with a fitted
abstain rule) or `out_of_scope_sent_to_none` (without one). `candidate` is null
on rows the runtime did not score (`--engine-rows`). An embedding
checkpoint (EmbeddingGemma 2, bge-small-en-v1.5) refuses the flag: its deciders return whether each row was answered
correctly, not the option it was answered with.

## What it knows that a shell script does not

Getting from a Hugging Face checkpoint to a model that works inside your app is
a long road — LoRA, merge, export to `.litertlm`, bundle metadata — and a
mistake at any step produces a file of the right size that loads without error
and is broken while every check stays green. litetune walks that road and knows
the traps on it.

Each of these was paid for once, by an artifact that looked fine and was not.

**Export flags keyed on model identity.** They are in no documentation, and
`config.json` does not contain enough to derive them:

| family | flags litetune adds |
|---|---|
| `functiongemma` | `--litert_lm_model_type_override=function_gemma`, `--jinja_chat_template_override=<litetune's own template>` |
| `gemma-3-text` (Gemma 3 270M and 1B) | `--litert_lm_model_type_override=gemma3` |
| `gemma-4-e2b` | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm` |
| `gemma-4-e4b` | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E4B-it-litert-lm` |
| `gemma-4-31b` | `--externalize_embedder`, `--jinja_chat_template_override=<LiteRT-LM's Gemma 4 template for 12B, 26B and 31B with two edits>` |
| `nemotron-3.5-bolt-e2b` (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`) | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm` |
| `nemotron-3.5-bolt-e4b` (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`) | `--externalize_embedder`, `--jinja_chat_template_override=litert-community/gemma-4-E4B-it-litert-lm` |
| `qwen-3` (Qwen3 0.6B, 1.7B and 8B) | `--jinja_chat_template_override=<LiteRT-LM's canonical chat template if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `qwen-2.5` (Qwen2.5 0.5B and 1.5B Instruct) | `--jinja_chat_template_override=<the checkpoint's own chat template behind litetune's text-parts block>` |
| `qwen-3.5` | `--litert_lm_model_type_override=generic_model`, `--jinja_chat_template_override=<LiteRT-LM's Qwen 3.5 template with four edits if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `minicpm5` (MiniCPM5 1B) | `--jinja_chat_template_override=<LiteRT-LM's MiniCPM5 template with one edit if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `granite-4.1` (granite-4.1 3B) | `--jinja_chat_template_override=<the checkpoint's own chat template behind litetune's text-parts block>` |
| `lfm2.5` (LFM2.5 230M, 350M, 1.2B Instruct, 1.2B Thinking and 1.2B JP) | `--jinja_chat_template_override=<LiteRT-LM's LFM2 template if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `lfm2` (LFM2 700M, 2.6B and 2.6B Exp, LFM2.5 1.2B JP-202606) | `--jinja_chat_template_override=<LiteRT-LM's LFM2 template with the list of tools between LFM2's markers if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `lfm2.5-2.6b` (LFM2.5 2.6B) | `--jinja_chat_template_override=<LiteRT-LM's LFM2 template with a generation prompt that opens a think block if it renders single turns as the checkpoint's own does, else the checkpoint's own behind litetune's text-parts block>` |
| `lfm2.5-vl` (LFM2.5-VL 450M) | `--jinja_chat_template_override=<LiteRT-LM's LFM2 template with litetune's edits for LFM2.5-VL-450M; for a checkpoint tuned on pictures, the same file as `tune` kept it>`, `--extension_modules=<litetune's litert-torch module>`; for a checkpoint tuned on pictures also `--task=image_text_to_text`, `--export_vision_encoder=True` |
| `smolvlm2` (SmolVLM2 500M) | `--jinja_chat_template_override=<the checkpoint's own template with its image part as LiteRT-LM's FastVLM processor reads it>`, `--extension_modules=<litetune's litert-torch module>`, `--cache_length=8192`; on pictures also `--task=image_text_to_text`, `--export_vision_encoder=True` |
| `internvl3` (InternVL3 1B) | `--jinja_chat_template_override=<the checkpoint's own template with its image part as LiteRT-LM's FastVLM processor reads it>`, `--extension_modules=<litetune's litert-torch module>`; on pictures also `--task=image_text_to_text`, `--export_vision_encoder=True` |

A checkpoint `tune` trained with tool declarations, of a family with the runtime's tool path,
is handed a different template: the one that renders the declarations as training did
(LiteRT-LM's Gemma 4 template with its edits, Bolt's edit of it, LiteRT-LM's Qwen 3 template,
its Qwen 2.5 template with one edit, its Qwen 3.5 template with litetune's edits, or the LFM
rule's own; [Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).
`convert litertlm` also writes what the exporter leaves out of some families' bundles: the
model type `lfm2` into every LFM bundle, and Qwen 3.5's `tool_call_config` and its
`<|im_end|>` stop token; for LFM2.5-VL, SmolVLM2 and InternVL3 it hands the exporter a module
of its own, which exports their vision encoder (a SmolVLM2 or InternVL3 bundle typed
`fast_vlm`, which the pinned litert-torch has no module for) and, for text rows, gives the exporter the class the checkpoint loads with,
`AutoModelForImageTextToText` ([What litetune puts into it](formats.md#a-litertlm-bundle-for-litert-lm-convert-litertlm)).

**A LoRA scope keyed on model identity.** On a multimodal Gemma 4 checkpoint the
vision and audio towers use the same projection names as the text layers, so
`--method lora` scoped by name alone reaches all three, and peft refuses the
tower ones rather than adapting them -- transformers wraps those in
`Gemma4ClippableLinear` and peft dispatches on a bare `nn.Linear` -- so such a
run stops before its first step. LFM2.5-VL, SmolVLM2 and InternVL3 have the opposite problem: their vision towers
reuse some of the text decoder's projection names, and a run scoped by name would
adapt the tower too. For the Gemma 4 families, LFM2.5-VL and InternVL3 litetune
restricts the run to modules under `language_model` (`text_model` on SmolVLM2) and
hands peft a regex rather than a name list, because peft matches a plain
`target_modules` list by name suffix and a suffix cannot say "only under this
container". `tune` reports it on the run, in plain output as well as
`--json`, and `convert litertlm --json` and every verify manifest carry it under
`model_rules.rules.lora_container` in convert's output and
`model_rules.lora_container` in a verify manifest, which nest it differently.
What
the projection set is worth was measured once: the seven names litetune uses
against the two peft's own Gemma 4 default would have chosen, 24 points apart
on banking77, in [MEASUREMENTS.md](../MEASUREMENTS.md). LFM2's and LFM2.5's layers
are not named as those seven are, so on them `--method lora` adapts the eight
linear projections they have instead, which `tune` says on the run.

Without the first, FunctionGemma exports as a generic model — its `config.json`
says `gemma3_text`, which the exporter does not recognise, so it falls through a
silent catch-all. The runtime then builds no tool-call channel at all. An app
that parses the response text sees nothing wrong; an app that passes tools
natively receives no calls. The export succeeds, the file is the right size,
every liveness check is green.

**A trained checkpoint is told what it came from.** `tune` writes
`litetune.json` beside the model, and `convert litertlm` reads it (`convert onnx` reads it
too, for the model it came from and its prompt mode). This is not
bookkeeping: the per-family export flags key on the model's *name*, a directory
has none, and `transformers` 5.x deletes `_name_or_path` from `config.json` on
save — so without it a checkpoint this tool produced would export with none of
the flags its family requires, successfully and silently. `config.json` cannot
stand in: FunctionGemma and Gemma 3 270M/1B all declare `model_type:
gemma3_text` and need different values. A checkpoint from elsewhere says so with
`--base-model` or `--train-metrics`; one that says nothing is refused rather than
guessed at, because guessing wrong ships a bundle with no tool-call channel that
passes every check. `verify` given such a checkpoint as `--reference` takes the identity
convert was given: the `--base-model` in `source.json` beside a `.litertlm` that names this
checkpoint as its source, or the identity in an ONNX folder's `convert.json`, whose size the
checkpoint's `config.json` must match as it did for convert. Either is taken only where
`config.json` allows it: a `gemma3_text` checkpoint is Gemma 3 or FunctionGemma, at the size its
shape is, and `convert litertlm` refuses any other `--base-model` for it. A `--base-model` that is
a local folder is compared by its own `config.json` (model type, hidden size and layer count,
where both give them), or, without one, by the name its `litetune.json` records; a folder's own
name is never read, and one with neither is not compared. Where `verify` cannot use the
identity convert recorded, the manifest says why in a limitation.

**The prompt template has to be one the device can execute.** FunctionGemma's
own template uses `macro` and `dictsort`; LiteRT-LM renders with MiniJinja,
which supports neither. A bundle carrying it exports cleanly, is the right size,
passes every liveness check, and still answers a plain text prompt — then
fails the native tool-call path, where LiteRT-LM routes the call through the
chat template, with `litert_lm_conversation_send_message_stream failed`, which
is the whole error the Python binding raises. The split is in the runtime, so
every consumer that hands it tools sees it, whatever it is written in. litetune
ships a template the runtime can run and passes it on export. Measured on the
same checkpoint: with the override the runtime answers
`[tool_call] set_alarm{hour:7}`; without it, `INTERNAL: Failed to apply
template`.

**From LiteRT-LM 0.18.0 a template is handed a list of parts.** The runtime gives
the bundle's template each message's content as `[{"type": "text", "text": ...}]`
where 0.17.1 gave it the string, and a template written for a string may print the
list, drop the user's text or fail: measured on 2026-10-08, a Qwen3 0.6B bundle
rendered `<|im_start|>user\n<|im_end|>` with no error and every send to a Qwen2.5
0.5B Instruct bundle failed. For a checkpoint either rule claims -- a name that
contains Qwen3-0.6B, Qwen3-1.7B or Qwen3-8B, Base included, or ends in
Qwen2.5-0.5B-Instruct or Qwen2.5-1.5B-Instruct, under any organisation, a local snapshot of either and what `tune` made from either, but not
a Hub repack named for its format, such as `-FP8`, `-GGUF` or `-bnb-4bit`, nor a
local checkpoint whose `config.json` has a `quantization_config`, nor
DeepSeek-R1-0528-Qwen3-8B, whose template is DeepSeek's -- `convert litertlm`
reads the checkpoint's own chat template the way the exporter reads it, through
`transformers.AutoTokenizer` in the export environment and, when the tokenizer has
none, the checkpoint's `chat_template.json`. It writes that template unchanged behind
a block that turns a list of text parts back into the string, to
`_litetune-chat-template-<digest>.jinja` in the output directory, hands that file to
every recipe, and reads each bundle's template back: a bundle that does not carry
that text is a failed recipe; the one difference let through is the exporter's own, which
writes `.get("key")` as `["key"]`, and the result says so. `convert litertlm` then tries to rename it to
`model.litertlm.refused`, so that nothing takes it for one that passed, and the result
names the path the bundle ends up at, which is the original one if the rename fails.
A bundle whose header cannot be read, or whose header or sections run past the end
of the file, fails the same way for every family. A tokenizer with several named
templates gets its `default` composed; the exporter left alone never selects
`default`: it unpacks the dict -- that is, its keys -- into three values
(`litert_lm_builder.py`), which raises unless there are exactly three templates
and otherwise takes their names for prompt parts. `convert litertlm` refuses, and exports
nothing, for a checkpoint with no template, one that is only whitespace, one with a
carriage return (the exporter reads the file in text mode, which would turn it into
a newline), and one the block is not for: before any export it renders single-turn
prompts -- with and without a system message, in one part and two, with
`enable_thinking` undefined, true and false, with no tools and with one -- as strings
through the template alone with transformers, as training did, and as parts through the
block with the export environment's Jinja2 configured as LiteRT-LM's MiniJinja, and each
pair must print the same; a template using what that renderer does not vouch for is not
checked, and nothing is exported. Neither renderer is LiteRT-LM; `verify`'s rendering
check is what checks the runtime. For Qwen3 0.6B, 1.7B and 8B the bundle carries LiteRT-LM v0.18.0's
own Qwen 3 template instead, because Qwen3's template breaks a LiteRT-LM conversation at
its second message -- when that template prints those prompts as the checkpoint's own does,
and either the `litetune.json` beside the checkpoint records that `tune` trained it
`runtime_rendered` without declarations, or there is no `litetune.json` at all and the
checkpoint's template is `Qwen/Qwen3-0.6B`'s own, byte for byte, as when the base model
is converted as published (a `litetune.json` that is there and cannot be read keeps the
checkpoint's own template). Every bundle's template, of any family, is checked
after export to hold a LiteRT-LM conversation past its first message in those contexts,
and a bundle that does not, or could not be checked, says so in `convert litertlm`'s report. A template you pass yourself with
`--flag=--jinja_chat_template_override=<file>` is used as given, with no block, so
from LiteRT-LM 0.18.0 on it has to read a list of parts itself, and `convert litertlm` says so in
a note. A metadata override (`--litert_lm_llm_metadata_override`) is refused for
these checkpoints, with your template or litetune's: the exporter puts it in place of
the metadata it builds, which is the only way a template reaches the bundle. A tool
response LiteRT-LM sends as a `tool_response` part stays a list, as on 0.17.1, and
neither Qwen3-0.6B's nor Qwen2.5-0.5B-Instruct's template reads it as text, so tool
use with a bundle carrying the checkpoint's own template is not covered. A checkpoint
`tune` trained with tool declarations is converted with LiteRT-LM's own Qwen 3 template,
or its Qwen 2.5 template with one edit, instead, which renders the declarations and a
call as the checkpoint's own template does
([Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime)).

**Exporter flags are read once, as the exporter reads them.** `litert-torch export_hf`
parses its command line with Fire, and `convert litertlm` parses every `--flag=` the same way
before deciding anything: `-` and `_` in a name are one, `--name` alone is True and
`--no<name>` alone is `<name>=False`, a value is the Python literal Fire makes of it
(`None`, `0`, `''`, a quoted string), and of a repeated name the last wins. The
exporter is then handed one argument per name, the one in effect, so what `convert litertlm`
reports is what the exporter acts on. Refused, each with what to pass instead: an
argument Fire would take as positional (no leading hyphen and letter), a bare `--`,
a value in the next argument (give it in the same one, `--flag=--name=value`), and
`--model`, `--output_dir` or `--quantization_recipe`, which `convert litertlm` passes from its
own `--model`, `--output-dir` and `--recipe`.

**A bundle of a checkpoint these two rules claim needs converting again**, unless it
was converted with a template of your own, when:

- litetune 0.3.0 or earlier converted it: it carries the checkpoint's template
  alone;
- litetune 0.4.0 converted it under a name 0.4.0 did not claim: 0.4.0 claimed only
  `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-0.6B-Base` and `Qwen/Qwen2.5-0.5B-Instruct` -- as
  Hub ids, local snapshots, paths ending in one of those names and what `tune` made
  from them -- so another organisation's copy, or a fine-tune under its own name,
  carries its template alone too;
- litetune 0.5.1 or earlier converted a Qwen3-1.7B or Qwen2.5-1.5B-Instruct
  checkpoint: no release up to 0.5.1 claimed those names;
- litetune 0.12.4 or earlier converted a Qwen3-8B checkpoint: no release up to
  0.12.4 claimed that name.

`verify` refuses a bundle of any of these kinds at its rendering check and names this as a
possible cause.

A bundle litetune 0.4.0 converted from a checkpoint it claimed carries the template
of `Qwen/Qwen3-0.6B` at `c1899de` or `Qwen/Qwen2.5-0.5B-Instruct` at `7ae5576` behind
the block, whatever the checkpoint's own was. For those two checkpoints and what
`tune` made from them that is their own template, and converting again gives the
same bundle but for Jinja comments (MEASUREMENTS.md, the 0.18.0 section).
Qwen3-0.6B-Base and its fine-tunes got Qwen3-0.6B's: rendered by transformers'
Jinja2 on 2026-10-12, Qwen3-0.6B-Base's template at `da87bfb` and Qwen3-0.6B's at
`c1899de` print the same prompt for one user turn and for a two-turn text
conversation, and differ only where a message carries a tool response, reasoning
content or content that is not a string. Other revisions of either repository were
not compared.

Any other family's template is not rewritten: `convert litertlm` says so in its note on a
checkpoint it has no rules for, and `verify`'s rendering check is what shows whether
it reads a list.

**The terminator comes from the chat template, not from `eos_token_id`.** They
are not always the same token, and a model trained to emit the wrong one never
closes its turn — on a device it emits call after call, and a consumer that
delimits the reply by the turn marker cannot find the end of one. Where the exporter
names the wrong stop token, `convert litertlm` adds the right one to the bundle and
`verify`'s float reference stops at it too: Qwen 3.5's `config.json` names
`<|endoftext|>` while its template ends every turn at `<|im_end|>`, and a bundle without
`<|im_end|>` ran on into further turns.

**The adapter is saved before the merge.** A merged checkpoint cannot be
un-merged, so the rank-16 delta is the only form you can re-apply to a different
base, inspect, or ship on its own.

**What `tune` writes for a language model.** The merged Hugging Face checkpoint goes to
`<output-dir>/model`: safetensors, the tokenizer, and a `litetune.json` naming the base model,
the revision it loaded (the commit a Hub id resolved to, or the one a Hugging Face cache snapshot
directory names) and the prompt mode. With the default merged delivery it is saved in the dtype it trained in
(bfloat16 unless `--dtype float32`, or on MPS, where the default is float32 but for a base held in 4 bits or one that fits only in bfloat16), and its
`config.json` carries `use_cache: false`, set for training and not reset. A LoRA run also keeps
the PEFT adapter in `<output-dir>/adapter`, and the run's record is `<output-dir>/metrics.json`.
With `--delivery adapter` the adapter also carries `litetune-adapter.json`, the record
`convert litertlm --for-base` reads, and a base given as a directory that names no revision is
refused.

**`tokenizer.model` is carried back.** `transformers` 5.x stopped writing it and
the tokenizer classes stopped exposing `vocab_file`, so the exporter's
SentencePiece branch never fires and the bundle silently gets an HF tokenizer
section — which through LiteRT-LM 0.20.0 lost FST-constrained decoding, SentencePiece-only
there (0.21.0 builds its tool-call grammar from either tokenizer). `tune`
copies the file back and records in `metrics.json` whether it managed to.

**`metrics.json` records which device trained the checkpoint.** `tune`
resolves the device once, before training starts, and writes it to `device` as
`"cuda"`, `"mps"` or `"cpu"` — the field is absent only in a `metrics.json`
written by a version of litetune that predates it, never a guessed value. It is
the durable answer to where a given checkpoint was trained. Beside it,
`device_probe` says who chose the device (the probe, or `LITETUNE_DEVICE`) and
what torch reported, `host` names the operating system, its version, the
machine and, on macOS, the chip, `dtype_source` says whether the dtype was
declared or the default for that device. `batch_size`, `micro_batch_size`,
`micro_batch_size_source` and `gradient_accumulation_steps` record the
effective optimiser batch and how its forwards were split. `mps_environment`
holds the three MPS variables as the training script read them. `mps_memory`,
`pad_to_multiple_of` and `mps_memory_sampled_max` are null off `mps`. On `mps`,
`mps_memory` records who set the limit, litetune's computed budget beside the
limits in force, the recommended working set, both watermark ratios and who
set them, the memory reading and swap use at the start;
`mps_memory_sampled_max` is the largest of torch's
`current_allocated_memory()` and `driver_allocated_memory()` over samples taken
after each forward pass, backward pass and optimiser step — the largest value
at those points, not a peak — and a script that did not see the variables
litetune sent is a limitation. The reference side records the same probe,
host and memory policy in the verify manifest's reference engine, with the
counters sampled after each generate call.

**Minimum `transformers` per family.** Gemma 4 and Qwen3.5 fail at tokenizer
load on every 4.x release, and Gemma 4 needs 5.5.0 for `AutoConfig` to recognise
the architecture. litetune refuses with the version rather than letting you find
out from an `AttributeError`.

**One environment per stage.** The training stack and the export toolchain pin
incompatible dependencies and cannot share an interpreter.
