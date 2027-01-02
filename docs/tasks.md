# What the model does

Besides [text in, text out](#text-in-text-out), three tasks get more from litetune: [structured output](#structured-output-json-by-a-schema), a JSON value a schema describes; a tool-calling model whose tools the runtime renders; and a decision
model that picks one of a fixed list of options — as its own `.litertlm`, abstention
included, or on an embedding model, EmbeddingGemma 2 or bge-small-en-v1.5, where abstaining is the app's
calibration and `verify` reports it ungated. Text, structured output and decisions, FunctionGemma's tool
calls and Gemma 4 E2B's pictures and audio clips can also ship as a [LoRA file on a
shared base](formats.md#lora-files-on-one-base). The last two sections are not chat models:
[speech to text](#speech-to-text-a-whisper), a Whisper that writes down what a clip says, and
[robot actions](#robot-actions-a-vla-policy), a SmolVLA, GR00T N1.7 or π0.5 policy that turns camera
images, the robot's state and an instruction into actions.

## How to tune: full, LoRA, QLoRA or a LoRA file

`tune` trains a language model in one of four ways. `--method` says which weights
train, and `--delivery` says what ships.

| | flags | what trains | what ships |
|---|---|---|---|
| Full fine-tune, the default | none, or `--method full` | every weight, at a learning rate of 1e-5 | the tuned checkpoint, which `convert` turns into a whole model |
| LoRA | `--method lora` | an adapter on the frozen base (rank 16, α 32, dropout 0.05, learning rate 2e-4) | the adapter merged into the base: a checkpoint like a full fine-tune's |
| LoRA on a 4-bit base (QLoRA) | `--method lora` on CUDA or a Mac's GPU; `--quantized-base auto`, the default, or `nf4` | the same adapter, its frozen base held in 4 bits (NF4) | the merged checkpoint, in bfloat16 |
| LoRA file | `--method lora --delivery adapter` | a LoRA adapter on the projections the base has slots for | the adapter alone, which `convert litertlm --for-base` writes as a LoRA file (`.lora.tflite`) for one shared base |

- **Full** refuses the flags that shape an adapter: `--lora-rank`, `--lora-alpha`,
  `--lora-dropout`, `--adapter-targets` and `--quantized-base`. It takes text rows
  only: rows with images or audio train with `--method lora`, merged, and `tune`
  refuses them under `--method full`.
- **QLoRA** is chosen for you on CUDA and on a Mac's GPU: with `auto`, `tune` holds the
  base in 4 bits only when its bfloat16 weights do not fit the GPU (on a Mac, the working
  set Metal recommends), because where both fit 4 bits scored lower. `nf4` asks for 4 bits
  on a base that fits, and `none` rules them out. It takes text rows,
  rows with a picture on CUDA only, not rows with an audio clip, and the merged delivery
  only. The conditions are under
  [A base too large for the GPU](reference.md#a-base-too-large-for-the-gpu-4-bits-qlora).
- **A LoRA file** needs `--method lora` and a base exported with
  `convert litertlm --lora-slots`. Which families take one, with which projections,
  and which tasks: [LoRA files on one base](formats.md#lora-files-on-one-base).

An embedding model, EmbeddingGemma 2 or bge-small-en-v1.5, is a full fine-tune with a measured
recipe of its own (2 epochs, learning rate 2e-5, batch 8, at most 128 tokens, seed 0; on an image
split batch 16, and 3 epochs with `--tasks`). `--epochs` (whole epochs), `--learning-rate`,
`--batch-size`, `--seed` and, on a text split, `--max-seq-length` set those values; it refuses
`--method`
([Decisions on an embedding model](#decisions-on-an-embedding-model-embeddinggemma-2-and-bge-small-en-v15)).
A robot policy trains through LeRobot: full, the default, or `--method lora`, merged
([Robot actions](#robot-actions-a-vla-policy)).

## Text in, text out

Any task shaped as prompt → completion works. What "correct" means is chosen by
your rows ([Data](data.md)): targets that are calls are scored `tool-call`, where
the operation name and every argument value must match; targets that are strings
are scored `exact-text`, where there is one right string; rows that give a schema
are scored `json-schema`. `verify` names the scorer it chose and why. A file that
mixes calls and strings is refused, and so is a `--scorer` the rows contradict,
before anything runs. Everything after scoring — the paired comparison, the
intervals, whether a difference resolves, the exit code — reads only whether
each example was right, so it does not know or care which task you brought.
The README's classifier, scored `exact-text`, is such a task
([From your data to a shippable bundle](../README.md#from-your-data-to-a-shippable-bundle)).

## Structured output: JSON by a schema

A row that gives a `schema` — a JSON Schema — and a `target` that schema accepts
is structured output: extracting fields from text into one JSON object, say.

```json
{"prompt": "Return the intent and the slots of this request as JSON.\nRequest: wake me up at five am", "schema": {"type": "object", "properties": {"intent": {"type": "string", "enum": ["alarm_set", "alarm_query"]}, "time": {"type": "array", "items": {"type": "string"}}}, "required": ["intent"], "additionalProperties": false}, "target": {"intent": "alarm_set", "time": ["five am"]}}
```

No flag names the task; the `schema` field does, on every row — an object
`target` with a `name` has always been a tool call, and an extracted record may
well have a field called `name`. Every row gives the same schema: a split is one
contract, and `prepare` refuses rows that give two. The prompt is yours, as
for any text task: litetune does not put the schema into it.

- **`prepare`** takes the keywords of flutter_edge_ai's
  `ResponseFormat.jsonSchema`: `type`, `properties`, `required`,
  `additionalProperties: false`, `items`, `enum`, `const`,
  `minItems`/`maxItems`, `minLength`/`maxLength`, `minimum`/`maximum` and the
  annotations `title`, `description` and `examples`, and, litetune's own
  addition, `$schema` and `$comment`. It refuses every other keyword by name —
  `$ref`, `anyOf`, `oneOf`, `allOf`, `pattern` and `format` among them — and a
  target the schema rejects. It refuses schema rows with pictures or audio
  clips, beside `--declarations`, and read as decisions (labels, or
  `--questions`); `tune` refuses the same three. It writes the
  completion from the target: one JSON value, no space after a comma or a colon,
  keys in the order the schema's `properties` lists them, so every row is spelled one way.
  LiteRT-LM's constraint cannot write those spaces on a ByteLevel tokenizer, nor
  a space inside an `enum`, a `const` or a property name, which
  compact JSON does not change
  ([In your app](apps.md#structured-output)); a split 0.13.3 or earlier wrote,
  with spaces, is refused by `tune`, and `verify` still reads one. `prepare.json`
  and the checkpoint's `litetune.json` record the spelling, `convert litertlm`
  copies it into `source.json` beside the file, and the bundle's contract states
  the one the model was trained on, or that it is not on record. A small model may need more
  rows to learn compact JSON: on an 8-field address task, Gemma 3 270M trained on
  500 rows got 83, 120 and 108 of 200 held-out rows right over three seeds,
  against 149, 134 and 139 with spaces; on 2,000 rows, one run each, 197 against
  195 ([#236](https://github.com/DenisovAV/litetune/pull/236)). `tune` records the
  schema's digest beside the checkpoint, and `verify` refuses held-out rows that
  give another schema.
  `ResponseFormat.jsonSchema` takes them in a narrower form:
  one name as a `type`, given at the root, up to 32 nested subschemas, and integers below
  2^53. Where litetune can spell a row's schema that way, `bundle` writes it beside the schema
  (`app_schema`, below). For any other, such as one with the `type` list `["string", "null"]`
  or a root with no `type`, `prepare` and `tune` say before training which key it is, where,
  and what the package takes there, and train on the schema as it is.
- **`verify`** scores the rows with `json-schema`, chosen by the rows; a text
  `--scorer` is refused for them. An answer is the generation with its turn markers off, and it has
  to be one JSON value: a code fence or a sentence around it is not one.
  `exact_match` — the same value once keys are sorted and `1.0` reads as `1` —
  is what the paired comparison and the gates read; `schema_valid`,
  `field_accuracy` (how many of the targets' top-level fields came back with the
  same value) and `fields` (the same, field by field) are reported beside it.
- **Constrained, too.** LiteRT-LM can hold a reply to a schema (its llguidance
  provider): an application opens the conversation with that provider and sends
  the schema with each message ([In your app](apps.md#structured-output)). `verify` measures
  the `.litertlm` candidate a second time that way, in `runtime_rendered`, and
  records it under `structured_output.constrained` with its own paired
  comparison against the same reference and against the unconstrained run.
  Each reply is sent the way the unconstrained run sends it, but for a cap on
  output tokens: held to a schema, a reply can run on inside a value until the
  runtime's own limit. The cap is taken from the data so that no valid reply
  meets it: four times the longest target answer or reference reply in UTF-8
  bytes (no token of such text is shorter than a byte), plus 16, and at least
  the reference's decode limit; the manifest records it. A reply that is not a JSON value the schema accepts (empty,
  not JSON, unterminated or cut at the cap, or a value the schema rejects) is recorded as
  observed: scored as wrong, counted in `schema_valid` and `not_accepted`, and
  the first one quoted. LiteRT-LM 0.20 reports no finish reason; 0.21.0 ends a
  stream with a message that carries one (`conversation.py:44-67`), which `verify`
  does not read, so a reply cut short is not told apart from one the constraint
  did not hold. Such replies, and conforming replies that fail a liveness check
  (a leaked special token, a degenerate repetition), fail the check
  `constrained run held the schema`; a run that does not complete, including
  one that exits non-zero or is killed after writing every reply, leaves it
  `could_not_check`, with the reason. Neither decides the status. A reply can
  hold the schema and lose its values — all `null`, where the fields are
  nullable — so one thing about the constrained run is gated, with no flag: a
  loss of exact match against the unconstrained run (`constraint_effect`) that an
  exact McNemar test puts below p=0.05, two-sided, fails the check `no significant
  loss under the constraint`, quoting the first reply that went from right to
  wrong. With no reply gained, that takes six lost, at any split size; a smaller
  loss passes. The check needs at least six rows that are right unconstrained: with fewer it
  cannot fail. The run then ends `failed_gate`, in place of `passed`,
  `inconclusive` or `unmeasured`: the loss is between two runs of the same model,
  and stands whatever the reference showed. `failed_harness` stays
  `failed_harness`, with the failed check beside it. The unconstrained measurement,
  its attribution and its gate stand beside it. The constrained run is LiteRT-LM's only: an ONNX folder, an
  NPU file and a `prerendered` split are scored `json-schema` unconstrained,
  and the manifest records the constrained run as not applicable, with why.
- **`bundle`** and `bundle --lora-file` write the schema, its digest, the scorer
  and what the constrained run measured into `structured_output` in the
  contract (or the LoRA file's `generation`), and refuse `--declarations`. `schema` is the
  text the model was trained and measured with. Where flutter_edge_ai's
  `ResponseFormat.jsonSchema` takes it in another form, without `$schema` and `$comment` for
  one, the contract and the LoRA file have that form too, as `app_schema`: pass it there.
  A LoRA file's metadata holds 1 MiB. Where a second copy of a long schema does not fit, the
  file carries `schema` alone, and the report of `bundle --lora-file` says so.

## Tool calling through the runtime

The tool-calling example in
[What you ship](formats.md#a-tool-calling-model-and-the-bundle-step), with every
step and `bundle`, renders the declarations into every prompt itself. The
other way is to let the runtime do it: bare prompts, and the declarations passed
as a file to `create_conversation(tools=...)`. Then they are an input to every
stage, not only to `bundle`:

```bash
litetune prepare --data raw.jsonl --output-dir data --context-length 1024 \
                 --tokenizer google/functiongemma-270m-it \
                 --base-model google/functiongemma-270m-it --declarations tools.json

litetune tune --model google/functiongemma-270m-it --data data/train.jsonl \
              --output-dir tuned --method lora \
              --prompt-mode runtime_rendered --declarations tools.json

# convert as in step 3, then:
litetune verify --model artifacts/<recipe>/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --declarations tools.json --json > manifest.json
```

`tools.json` is a list of OpenAI function objects, the shape `bundle` takes.

These models have this path: FunctionGemma; Gemma 4 E2B, E4B and 31B; NVIDIA's Nemotron 3.5 Bolt E2B and
E4B, post-trained from them; LFM2.5-350M,
-1.2B-Instruct and -1.2B-Thinking and LFM2-700M, -2.6B and -2.6B-Exp; LFM2.5-VL-450M, on
text rows; Qwen3 0.6B,
1.7B and 8B and Qwen2.5 0.5B and 1.5B Instruct; and Qwen3.5-0.8B, -2B, -4B, -9B, -27B
and -35B-A3B
(`google/gemma-4-E2B-it`, `LiquidAI/LFM2.5-350M`, `Qwen/Qwen3-0.6B` or
`Qwen/Qwen3.5-0.8B` in the commands above, the rest
unchanged). LFM2.5-VL-450M's own chat template writes nothing after a call alone, so
its rows with `--declarations` are rendered in `prepare` and `tune` through the template
every LFM2.5-VL-450M bundle carries, LiteRT-LM's LFM2 template with litetune's edits, and
the tuned checkpoint carries it as its own; rows with a picture and declarations are
refused. Every other model records no call format and refuses call targets on
it, the other LFM checkpoints among them: LFM2.5-230M's own chat template writes a
call otherwise than LFM2.5-350M's, and LFM2.5-1.2B-JP's and -1.2B-JP-202606's write
none. Gemma 3 270M and 1B have none either: their own chat template, the same bytes
for both, renders no tool declarations, drops an assistant turn's calls and refuses a
tool turn, so the refusal names FunctionGemma, which is Gemma 3 270M trained for calls,
and the families above.
Gemma 4's
runtime renders the declarations through the bundle's chat template and reads a
call between `<|tool_call>` and `<tool_call|>`, with the parser FunctionGemma's
calls go through. Its usual bundle template, litert-community's, puts two more
newlines ahead of the declarations than the checkpoint's own template, the one
`tune` renders the training prompt with; so a Gemma 4 E2B or E4B checkpoint trained with
`--declarations` is converted with LiteRT-LM's own Gemma 4 E2B/E4B template
instead, with two edits: it writes the start token first, and nothing between a
system message and the first declaration, where LiteRT-LM's file writes a newline.
That template renders the declarations, with or without a system message, and a
call as the checkpoint's does, but for a null value in a conversation's history,
which it writes `none` where the checkpoint's writes `null`, and
`convert` refuses a `--jinja_chat_template_override` of yours for it. Such a
model ships merged: `--delivery adapter` with `--declarations` is refused on
Gemma 4, because the shared base a LoRA file runs on carries the usual template.
E4B's chat template is E2B's byte for byte; only E2B has been measured
([MEASUREMENTS.md](../MEASUREMENTS.md#gemma-4-e2b-through-the-runtimes-tool-path)).
Gemma 4 31B's bundle always carries a template with these two edits, with or without
`--declarations`, and its tool path has not been measured.
Bolt runs on Gemma 4's runtime path and writes its calls the same way, but its own chat
template writes an assistant's text before its tool calls, where LiteRT-LM's writes it
after, and writes nothing between a system message and the first declaration, where
LiteRT-LM's writes a newline. So a Bolt checkpoint trained with `--declarations` is
converted with LiteRT-LM's Gemma 4 template edited for those two turns, which renders
the declarations, a call, a tool's response and the turns after it as Bolt's own does,
but for a null value in a conversation's history, which it writes `none` where Bolt's
writes `null`; the rest is as for Gemma 4. Bolt E4B's chat template is E2B's byte for byte; E2B was measured at
fp32, int8 and int4, and E4B at int8
([MEASUREMENTS.md](../MEASUREMENTS.md#nemotron-35-bolt-e2b-through-the-runtimes-tool-path)).
Gemma 4's repository ships no `tokenizer.model`, so its bundle carries a Hugging Face
tokenizer. Through LiteRT-LM 0.20.0 the default build (the PyPI wheel `verify` runs)
built its tool-call grammar from a SentencePiece one only, so `verify` reported the
grammar-on mode as not measured. From 0.21.0 the Gemma 4 reader builds the grammar
through LLGuidance from whichever tokenizer the bundle carries
(`gemma4_data_processor.cc:115-151` at v0.21.0), and `verify` runs that mode too.

LFM2 and LFM2.5's runtime renders the declarations through the bundle's chat
template too, and reads the calls of a reply as a Python list between
`<|tool_call_start|>` and `<|tool_call_end|>` — but only in a bundle typed `lfm2`,
so `convert litertlm` checks every LFM bundle's type after the export and refuses
one that is typed otherwise. A checkpoint trained with
`--declarations` is converted with the template its family's other bundles carry,
which renders the declarations as the checkpoint's own does, and ships merged, as
Gemma 4's does. LFM2.5-1.2B-Instruct and -1.2B-Thinking, and LFM2-2.6B and -2.6B-Exp,
ship LFM2.5-350M's and LFM2-700M's chat template byte for byte and have not been run on
this path themselves. LiteRT-LM's LFM2 reader has no grammar: with constrained decoding
on, 0.21.0 logs a warning and decodes without one (`lfm2_data_processor.cc:52-55`), where
0.20 refused the conversation, so `verify` reports the grammar-on mode as not measured,
and an app on 0.21.0 that turns it on gets decoding without a grammar. LFM2.5-2.6B, whose prompt opens a think block, is typed `lfm2`
but records no call format. LFM2.5-350M and LFM2-700M are measured
([MEASUREMENTS.md](../MEASUREMENTS.md#lfm2-and-lfm25-through-the-runtimes-tool-path)).

Qwen's runtime (a bundle typed `qwen3` or `qwen2p5`, which the exporter writes
from the checkpoint's own config) renders the declarations through the bundle's
chat template, each tool as JSON between `<tools>` and `</tools>`, and reads a
call as a JSON object between `<tool_call>` and `</tool_call>`. A Qwen
checkpoint trained with `--declarations` is converted with LiteRT-LM's own Qwen 3
template, or for Qwen2.5 LiteRT-LM's Qwen 2.5 template with one edit that writes
the checkpoint's default system message; each renders the declarations, a call
and a tool response as the checkpoint's own template does, where the composed
template such a checkpoint would otherwise get renders a tool response empty
(Qwen3) or as the list of parts the runtime hands it (Qwen2.5). As for Gemma 4,
`convert` refuses a `--jinja_chat_template_override` of yours for it, and such a
model ships merged. LiteRT-LM has no tool-call grammar for Qwen: with
constrained decoding on it decodes as with it off, so `verify` reports the
grammar-on mode as not measured and says why. Qwen3 1.7B and Qwen2.5 1.5B ship the smaller sizes' chat
templates byte for byte; only Qwen3 0.6B and Qwen2.5 0.5B have been measured
([MEASUREMENTS.md](../MEASUREMENTS.md#qwen3-and-qwen25-through-the-runtimes-tool-path)).

Qwen 3.5's bundles are typed `generic_model`, and LiteRT-LM's
generic reader reads a reply's calls only where the bundle's metadata carries a
`tool_call_config`: the call fences, `<tool_call>` and `</tool_call>`, and two
regexes that read `<function=NAME>` and each `<parameter=KEY>` inside it. The
exporter litetune pins writes none, so `convert litertlm` writes LiteRT-LM's own
config into every bundle's metadata after the export, checks the bytes it wrote, and
refuses a bundle without it. It also adds `<|im_end|>` to the bundle's
stop tokens: the checkpoint ships no `generation_config.json`, so the exporter names
only `<|endoftext|>`, and without `<|im_end|>` the runtime runs on past the end of a
turn into further turns, reading calls from them; `verify`'s float reference stops at
`<|im_end|>` too. The runtime reads that config from LiteRT-LM 0.19.0
on; an older runtime hands every call back as text. A value comes back as the text
the model wrote, trimmed of whitespace at both ends, where its property is declared
`string`, and read as JSON otherwise. The runtime has no grammar for this reader: with constrained decoding on
it decodes without one, so `verify` reports the grammar-on mode as not measured. A
checkpoint trained with `--declarations` is converted with the template its family's
other bundles carry — LiteRT-LM's own Qwen 3.5 template with litetune's edits —
which renders the declarations, a tool response turn and the next prompt as the
checkpoint's own does, and ships merged. A call of a conversation's history it writes
otherwise than the checkpoint's own template: a boolean as `true` where the
checkpoint's writes `True`, without the empty think block and one newline after text where the checkpoint's
writes two. Qwen3.5-2B ships
the 0.8B's chat template byte for byte and has not been run on this path itself.

Qwen3.5-0.8B is measured
([MEASUREMENTS.md](../MEASUREMENTS.md#qwen35-through-the-runtimes-tool-path)).

**The order of its keys is settled for you.** FunctionGemma's runtime prints a
declaration's keys in the order it is given; FunctionGemma's own chat template
sorts them with `dictsort`, which ignores case, and so do both Gemma 4 templates. So litetune sorts every mapping in the file the
same way when it reads it, and the training prompt and the runtime then render
the same tokens — the rendering check compares them on every `verify`. The
templates of Qwen and Qwen 3.5 and their runtime print each declaration
in the order it is given, so for these litetune keeps the file as written: the training prompt is the
file, and the declarations your application sends have to be that file, in that
order.

It refuses what the two still render differently, and what a call could not
carry back:

- any schema key the template does not print — among them `nullable`,
  `default`, `format`, `minimum`, `additionalProperties`, a function-level
  `strict`, and `enum` on anything but a string;
- a tool or property with no `description`;
- a property named `description`, `type`, `properties`, `required` or
  `nullable`, and two properties equal but for case;
- an empty collection, and an object property with no properties;
- a type written other than as one of the seven JSON Schema names, in lowercase
  or in capitals;
- a tool or argument name the runtime's call parser cannot read
  (`[a-zA-Z_][a-zA-Z0-9_.-]*`, and not `call`, `true`, `false`, `null` or an
  exponent like `e5` or `e-3`, which its lexer reads as other tokens; for LFM,
  `[a-zA-Z_][a-zA-Z0-9_]*` and not `True`, `False` or `None`);
- a key given twice in one object, a tool declared twice, and text that is not
  valid Unicode;
- a description, an enum value or a property name holding `<escape>`, a
  declaration marker or a turn marker, which would end the declaration it is
  written in — for Gemma 4, `<|"|>`, `<|tool>`, `<tool|>`, `<|turn>` or `<turn|>`;
  for LFM, `<|im_start|>`, `<|im_end|>`, `<|tool_list_start|>` or `<|tool_list_end|>`;
  for Qwen 3.5, `<|im_start|>`, `<|im_end|>` or `</tools>`.

These rules were measured on FunctionGemma's two renderers and are applied
unchanged to Gemma 4's, LFM's and Qwen 3.5's, whose renderers are templates; Gemma 4's
print some of what FunctionGemma's do not, `nullable` among them.

For Qwen3 and Qwen2.5 these are replaced by: a key given twice, a tool declared twice or text
that is not valid Unicode; a name its templates cannot write in a call (empty, or
holding a quote, a backslash, a character below U+0020, `</tool_call>` or one of
the special tokens below); a string or key holding `</tools>`, `<|im_start|>`,
`<|im_end|>` or `<|endoftext|>`; and NaN or infinity. The rest are FunctionGemma's renderers'
disagreements, which Qwen's do not have.

Some are capability you give up — `nullable`, the reserved names, `enum` on a
number, and OpenAI's strict mode; the rest you fix by writing the file
differently. Whatever you remove, remove from what your application sends too:
the runtime renders what it is given. `google/mobile-actions` meets one of them
itself — its tools with no arguments carry `"properties": {}`. The disagreement
is Google's:
[LiteRT-LM#3638](https://github.com/google-ai-edge/LiteRT-LM/issues/3638).

**A call is trained the way the runtime reads one**: inside
`<start_function_call>` and `<end_function_call>`, strings between `<escape>`
markers, numbers, booleans and null bare, and the arguments in the same order as
the declarations — `call:set_alarm{hour:7,label:<escape>wake<escape>}`; for
Gemma 4 `<|tool_call>call:set_alarm{hour:7,label:<|"|>wake<|"|>}<tool_call|>`,
ended by `<|tool_response>`, where its own template ends a call turn; for LFM
`<|tool_call_start|>[set_alarm(hour=7, label="wake")]<|tool_call_end|>`, `True`,
`False` and `None` as Python writes them, a string holding a double quote between
single quotes, ended by `<|im_end|>`; for Qwen
`<tool_call>\n{"name": "set_alarm", "arguments": {"hour": 7, "label": "wake"}}\n</tool_call>`,
the arguments in the order the row gives them, ended by `<|im_end|>`; for Qwen 3.5
`<tool_call>`, `<function=set_alarm>`, `<parameter=hour>`, `7`,
`</parameter>`, `<parameter=label>`, `wake`, `</parameter>`, `</function>`,
`</tool_call>`, one to a line, the arguments sorted by name ignoring case, a string as written, a list or an object as JSON, a
boolean as `true` or `false`, ended by `<|im_end|>`. Only what
the runtime reads back is trained: a string holding an escape, the end-of-call
marker or one of the family's stop tokens (FunctionGemma's `<end_of_turn>`,
`<start_function_response>`, `<eos>`; Gemma 4's `<turn|>`, `<|tool_response>`,
`<eos>`; LFM's and Qwen 3.5's `<|im_end|>`; Qwen's `<|im_end|>`,
`<|endoftext|>`, and its `<|im_start|>`), for LFM a backslash (its parser hands an
escape back as written), both kinds of quote, a list or dict argument (supply the row's
`completion`) and an integer outside 64 bits, for Qwen 3.5
`</parameter>`, `</function>`, a string that begins or ends in whitespace (the
runtime trims it) and a null (no spelling reads back as one where the templates write
it), NaN or infinity, an integer a double
cannot hold exactly and a name outside its grammar are refused with the row
named, and so is a target whose arguments contradict its declaration.
The order is not cosmetic for FunctionGemma: with constrained decoding on, the runtime enforces
the declared property order, and an argument out of it is dropped from the
call. So a `runtime_rendered` bundle ships its declarations in the order the
model learned, and its contract's `declarations_sha256` names that list.

**Who serves it this way** — LiteRT-LM's Python and Kotlin APIs and
`flutter_edge_ai` (formerly flutter_gemma) — is under
[Serving a tool-calling model](apps.md#serving-a-tool-calling-model).

**`verify` picks the path from the model, not from a flag.** With declarations
and a family whose runtime renders them, it asks the runtime for a structured
call instead of reading text, twice: with constrained decoding off — the
runtime's default, and what the reference is compared with — and on, which is
what an application that enables it gets. How far the two differ, and which way,
is reported. Where the family's runtime builds no grammar for its calls (LFM's, Qwen's
and Qwen 3.5's, and before LiteRT-LM 0.21.0 Gemma 4's and Bolt's on a Hugging Face
tokenizer, above), the second mode is reported as not measured, with why. A prompt the runtime gives no reply to is scored as a wrong answer
and counted apart by reason: its call parser rejecting what the model wrote, or
a prompt reaching the bundle's token limit. Any other reason, on any prompt,
leaves that mode unmeasured — with the grammar off the run ends as a harness
failure, with it on the mode is reported as not measured and the grammar-off
number stands — and anything else going wrong ends the run. The reference's
text is read the way the runtime reads a reply, only between the call markers,
and a reply with more than one call is a wrong answer on both sides.

**What it refuses.** Call targets (an object target with a `name`, in a row
with no `schema`) in `runtime_rendered` without
`--declarations`: their descriptions and types are your application's contract
and cannot be read off the targets. `--declarations` for a `runtime_rendered`
split of a family whose runtime litetune does not record as rendering them. A
call target for a family whose call format litetune does not record:
supply each row's `completion` instead. In `tune`, a row with a target and no
completion — run `prepare`, which writes it — and a call row whose completion
the runtime would not read as exactly its target's call, with the target's
types, and nothing after it: no call markers, as in a split prepared by 0.1.6
or earlier, a number written as a string, text after the call, or a stop token
inside a string. Drop such a completion so `prepare` renders it. A call to a
tool the declarations do not offer, and a call in a row whose target is text.
Marked calls in `runtime_rendered` for a local checkpoint whose `config.json`
says `gemma3_text`, which is FunctionGemma and Gemma 3 alike: say which it is in
its `litetune.json`. `verify` without `--declarations`
for a `runtime_rendered` checkpoint that recorded some, and rows whose targets
are strings on the tool path. In `prerendered` the declarations file's bytes are
the record, so the file `tune` read has to reach `verify` and `bundle`
unchanged. `prepare` without `--base-model` still renders FunctionGemma's
format, and the report says that it assumed it.

**As an ONNX folder.** `convert onnx` takes the same checkpoint of every model listed above that it converts,
with a template that renders the declarations as the
checkpoint's own does, and `verify --declarations` scores the folder on its calls. The app
passes the declarations to onnxruntime-genai and reads the calls out of the reply's text
([the ONNX section](formats.md#an-onnx-folder-for-onnxruntime-genai-convert-onnx)).

## Decisions: a model that chooses among options

A decision model answers a question about a text with one of a fixed list of
options: which emotion, which support issue, yes or no. It is an ordinary
`.litertlm`. litetune trains it, measures it by scoring every option's
log-probability through the runtime, and writes the question, the options, the
calibration and how the options were scored into the `.litertlm` itself. Nothing
ships beside it. An app makes its decider from a file scored by `rewind` with
flutter_edge_ai's `InferenceModel.createDecider` (2.9.6, experimental), which scores
the options the same way. With a `fresh_engine` file, such as Qwen 3.5's or LFM2's, it
runs the call `bundle` prints, and the model writes the option's id.

Rows carry the text and the option it should get; `questions.json` names the
question and the options, in the order the prompt lists them:

```json
{"prompt": "i finally got the job and cannot stop smiling", "label": "joy"}
```

```json
{"type": "choice", "question": "Which emotion does the text express?",
 "options": [{"id": "sadness"}, {"id": "joy"}, {"id": "anger", "description": "cross or annoyed"}],
 "none_option": "none_of_these"}
```

A row whose `label` is `null` is outside every option and is trained as the
`none_option`. `type` is `choice`, `noul` (options `no`, `yes`) or `score`
(levels lowest first, given as their text). Then:

```bash
litetune prepare --data rows.jsonl --questions questions.json --output-dir data \
                 --context-length 2048 --base-model google/gemma-3-270m-it \
                 --tokenizer google/gemma-3-270m-it

litetune tune --model google/gemma-3-270m-it --data data/train.jsonl \
              --decision data/decision.json --output-dir tuned --method lora \
              --epochs 2 --prompt-mode runtime_rendered --max-seq-length 2048

litetune convert litertlm --model tuned/model --train-metrics tuned/metrics.json \
                 --output-dir artifacts --recipe dynamic_wi8_afp32 --recipe none

litetune verify --model artifacts/dynamic_wi8_afp32/<name>.litertlm \
                --reference tuned/model --data data/heldout.jsonl \
                --calibration data/calibration.jsonl \
                --float-twin artifacts/none/<name>.litertlm --json > manifest.json

litetune bundle --output-dir bundle --model artifacts/dynamic_wi8_afp32/<name>.litertlm \
                --verify-manifest manifest.json --train-metrics tuned/metrics.json \
                --base-model google/gemma-3-270m-it --base-model-revision <sha>
```

What each stage does differently for a decision:

- **prepare** renders every row into the prompt `createDecider` sends — the
  text, the question, one option per line, "Answer with the id of one option."
  — with the option id as the completion. It sets a tenth of the rows aside as
  `calibration.jsonl` and writes `decision.json`. It refuses a label outside the
  options and refuses to write a split in which some option has no training row,
  or whose calibration rows verify cannot fit on: none at all (two supplied
  groups leave none), none in scope, or, for `choice` without out-of-scope
  calibration rows, too few in scope to certify a threshold (the message names
  the `--calibration-size` that can, or says to add rows where none can).
  The prompt is pinned by golden strings that litetune's renderer tests against
  (`tests/fixtures/decision-contract-v1.json`). The control text a state, the
  question or an option may not hold is listed, in order, in
  `tests/fixtures/decision-control-text-v1.json`. `prepare`, `tune`, `verify`,
  `convert` and `bundle` each refuse a decision that holds one, and a state that
  holds one among the rows that stage reads: `tune` and `verify` read the
  split's rows, and `convert` the rows it compares or calibrates on. Rewrite
  that state, question or option, then `prepare` and `tune` again.
- **tune** checks every row against `decision.json` and records the decision
  beside the checkpoint, where the later stages read it.
- **convert litertlm** names `--prefill_lengths=128`, the exporter's own default, so a
  decision bundle keeps the signature it was measured with. Up to 0.8.2 it
  added an 8-token signature because litetune's mode `once` re-prefilled one
  token on LiteRT-LM 0.18.0; on 0.19, with the #3561 fix, mode `plain` needs no
  re-prefill. With a `prefill_8` signature an Intel Arc B390 under Direct3D 12
  answered wrong
  ([MEASUREMENTS.md](../MEASUREMENTS.md#why-the-decision-failed-on-intel-arc),
  google-ai-edge/LiteRT-LM#4460). A decision bundle converted by litetune 0.8.2
  or earlier carries that signature; converting it again drops it. Whether a
  decision without it agrees with the CPU on an Arc GPU was not measured.
- **verify** scores every option on every calibration and held-out row with the
  float checkpoint, sixteen rows of a similar length at a time (the most
  padded batch is checked row by row first, and falls back to one row at a
  time if it differs), fits a temperature and, for `choice`, the threshold below
  which an answer abstains, then scores 200 held-out rows, spread through the
  split, through the runtime and compares. It refuses a runtime that scored
  another prompt than the reference, a runtime whose answers agree with the
  reference's on fewer than 95 % of rows, a float twin whose per-token scores
  differ by more than 1e-3 nats, a threshold that answers no in-scope row, and
  calibration rows the checkpoint was trained on (the training file its
  `tune.json` names, compared row by row, prompts with their whitespace
  collapsed as `prepare` keys a split). Held-out rows it was trained on are
  counted among the limitations, not refused. When the training file cannot be
  read, or no longer has the digest `tune` recorded in `train_config.json`
  (`prepare` wrote it again since), neither is checked, and the limitations
  say so.
  Without out-of-scope calibration rows, the threshold must keep the error on
  answered rows within 5 % with 95 % confidence: the temperature is fitted on
  30 % of the in-scope calibration rows, and the threshold is certified on the
  rest by a fixed-sequence test (Learn then Test, arXiv 2110.01052) that starts
  at the threshold answering half of those that can answer (top option not the
  `none_option`) and moves down while the exact binomial bound stays within
  5 %. When it passes the least confident of them, every row answers unless
  its top option is the `none_option`: the threshold is 0, whose test on those
  rows is the one just passed. Rows in which every target wins with room to
  spare give no temperature (their NLL falls to the bottom of the grid, and
  keeps falling below it); rows whose NLL is lowest there because a target
  ties or loses narrowly give none the grid can show either. In both cases,
  under either rule and for `noul` and `score`, the temperature is then 1, the
  scores' own scale, and the limitations say which case it was.
  Where nothing can be
  certified, verify fails with "no certifiable threshold", and bundle refuses
  the manifest, as it refuses one verified before thresholds were certified;
  more calibration rows (`prepare --calibration-size`) narrow the bound. The
  held-out rows then check that they do not clearly contradict it. An option
  the reference never answers rightly on the held-out rows (as the decider
  would: its top option, not abstaining), or that no held-out row has as its
  target, is named among the limitations. The rule it
  replaces, the lowest threshold whose calibration rows erred at most 5 %, sat
  on the budget's edge
  ([MEASUREMENTS.md](../MEASUREMENTS.md#the-abstain-threshold-certified)).
  A self-check still distinguishes the old #3561 behavior: on LiteRT-LM 0.19.1,
  0.20.0 and 0.21.0 it says `not dropped` and selects mode `plain`; on 0.18.0 it says `dropped`
  and selects the compatibility mode `once`.
- **bundle** writes the decision and its calibration into the `.litertlm` as a
  `litetune.decision` section when verify passed or was inconclusive. With any
  other status, when verify reached the calibration, it bundles the file
  without the section, taking out one an earlier bundle left, and carries that
  status: a failed gate exits 1, a verify that could not check exits 4. A
  manifest from a verify that stopped before the calibration carries no
  section, and one whose error-budget threshold was not certified, or was
  verified before thresholds were certified, has none it may ship: bundle
  refuses both whatever their status, bundling nothing (exit 4). With the
  section, `bundle` prints the call for the file. For one scored by `rewind`, as
  Gemma 3's is, the app makes its decider from it:

  ```dart
  // ignore_for_file: experimental_member_use
  final decider = await model.createDecider(
    question: 'Which emotion does the text express?',
    options: [
      DeciderOption('sadness'),
      DeciderOption('joy'),
      DeciderOption('anger', description: 'cross or annoyed'),
    ],
    calibration: const InferenceDeciderCalibration.fromModel(),
  );
  final answer = await decider.choose(
    DeciderInput(EmbeddingInput.text('i finally got the job and cannot stop smiling')),
  );
  print(answer.choice);
  ```

The app passes the trained question and every trained option with its
description, in any order; the prompt lists them in the trained order. The
temperature, the threshold and the `none_option` come from the section, through
`InferenceDeciderCalibration.fromModel()`, so the `none_option` may be left out.
`createDecider` for a `.litertlm` is experimental in flutter_edge_ai 2.9.6: with
`flutter_edge_ai_litertlm` it scores natively, on the CPU and the GPU, a file whose
section's `method` is `rewind`
([Decision models and prompt modes](apps.md#decision-models-and-prompt-modes)). Load the
model with `PreferredBackend.cpu` for the calibration as it was fitted. For a
`fresh_engine` file, use the call `bundle` prints: it sends the same prompt and the model
writes the option's id. That reply carries no probability, so the abstain threshold is not
applied.

What has and has not been measured:

- Decisions are trained and measured on several tasks on
  `google/gemma-3-270m-it`, and on one task, emotion with six options, on
  `gemma-3-1b-it`, `functiongemma-270m-it`, `gemma-4-E2B-it`, Qwen3 0.6B and
  1.7B, Qwen2.5 0.5B and 1.5B Instruct, `MiniCPM5-1B`, `granite-4.1-3b`,
  `Qwen3.5-0.8B` and `LFM2.5-350M`.
  Each passed `verify` but `gemma-3-1b-it`, whose abstain rule was wrong on
  more held-out rows than its budget allowed
  ([MEASUREMENTS.md](../MEASUREMENTS.md#every-family-on-emotion)); those runs
  used the threshold rule the certified one replaced. `LFM2.5-350M` was measured
  later, with the certified rule, its options scored on an Engine each
  ([MEASUREMENTS.md](../MEASUREMENTS.md#liquidai-lfm25)). The three picture models
  `LFM2.5-VL-450M`, `SmolVLM2-500M-Video-Instruct` and `InternVL3-1B-hf` were measured on the
  same task later still, on text rows and with the certified rule, and passed `verify`,
  `LFM2.5-VL-450M`'s on the CPU only, where `verify` takes every LFM2 family's decision
  ([MEASUREMENTS.md](../MEASUREMENTS.md#every-family-on-emotion)). `LFM2.5-1.2B-Thinking`
  was run too, on 500 calibration rows: its runtime agreed with the reference, no
  abstain threshold was certified, and `verify` ended `failed_gate`
  ([MEASUREMENTS.md](../MEASUREMENTS.md#more-liquidai-checkpoints-lfm25-230m-lfm2-700m-and-lfm25-26b)). Another model
  of a family litetune has a rule for is accepted with a limitation saying
  which of its family's models were measured; for every family but Gemma 3
  text `verify` also needs `--float-twin`, which checks the runtime's scoring
  method on the checkpoint. A model with no family rule is refused. `choice`
  questions have been measured on several tasks, `noul` on two and `score` on
  one. As `noul`,
  SST-2's eight-bit bundle answered as the reference did on 0.9767 of 300 rows
  and passed verify's 0.95 gate. Irony's, trained for two epochs, did so on
  0.9367 and was refused; trained for four or six, it passed at 0.9667 and
  0.9500, and its reference's accuracy did not change by a resolved amount. As
  `score`, SST-5's five levels passed at 0.9567
  ([MEASUREMENTS.md](../MEASUREMENTS.md#decisions-a-model-that-chooses-among-options)).
- It needs training on the task: the untuned model, and a model trained on
  other tasks, chose far worse.
- `verify` measures scoring on the CPU backend. With `--backend gpu` it asks
  for the GPU, and calls the scores measured there only when the platform's
  reading shows every run on it (how each platform is read, and what Linux
  needs: [Limitations](limitations.md#limitations)). On macOS LiteRT-LM's package gives a few rows
  wrong scores, at different rows in each run, so on every platform every row
  is scored twice, the rows that differ five more times, and the scores most
  of the readings gave are kept (a family that scores each option on an
  Engine of its own is refused on the GPU). One emotion bundle has been run so
  on each platform: it passed on a Mac and on an NVIDIA L4 under Linux, where
  the two runs agreed on all 300 rows, and failed the harness on an Intel Arc
  B390 under Windows, where they differed on 111 rows and the third run
  settled none ([MEASUREMENTS.md](../MEASUREMENTS.md#the-gpu-on-windows-and-linux)); on a Mac
  SmolVLM2-500M's and InternVL3-1B's emotion bundles passed on the GPU too
  ([MEASUREMENTS.md](../MEASUREMENTS.md#every-family-on-emotion)). On that
  integrated GPU and on an Arc 140V, both under Direct3D 12, LiteRT-LM's GPU path
  gave other answers than its CPU path on 40 prompts, in plain generation too, on
  litert-lm 0.18.0 on both and 0.19.0 on the B390
  ([MEASUREMENTS.md](../MEASUREMENTS.md#why-the-decision-failed-on-intel-arc)). It is measured against
  the float reference on LiteRT-LM 0.18.0, on one unreleased nightly with the #3561
  fix, and in mode `plain` on 0.19.1, 0.20.0 and 0.21.0 only (MEASUREMENTS.md, "On LiteRT-LM
  0.19.1", "On LiteRT-LM 0.20.0" and "On LiteRT-LM 0.21.0"). On a Mac CPU with SME2 it scores on one thread
  ([Which runtime each version measures on](reference.md#which-runtime-each-version-measures-on)). On another runtime, `verify` needs `--float-twin` to say more than
  "could not check". One phone, a Galaxy S24, scored three bundles on its CPU
  and GPU with a port of verify's runtime scoring: SST-5's agreed with the
  reference on 0.9433 of the rows on both, under the 0.95 floor. Every row
  where its CPU chose otherwise, and 14 of the 17 on its GPU, was one where the
  reference's best two levels were under 0.2 nats apart
  ([MEASUREMENTS.md](../MEASUREMENTS.md#the-three-passing-bundles-on-a-phone)).
- A decision costs one scoring pass per option, so the cost grows with the
  option count. On CLINC150 (150 intents), a
  frozen embedding model with a linear head was more accurate (0.954 against
  0.903); with 55 options the difference was not resolved.
- Without out-of-scope rows (`label: null`) in the calibration split, the
  threshold caps the error on answered rows and does not reject out-of-scope
  inputs reliably.
- One question per model. The order the app lists the options in is not
  used, and another order than the trained one is not measured. Without
  `--questions` the prompt asks a generic question, which is not measured.

### Decisions on an embedding model: EmbeddingGemma 2 and bge-small-en-v1.5

The other decider flutter_edge_ai has, `EmbeddingModel.createDecider`, embeds
the input and answers with the option whose examples' centroid is nearest; any
embedding model can serve it. litetune fine-tunes
EmbeddingGemma 2 for it, and the file it writes is what the app loads
([EmbeddingGemma 2: an embedding model](models.md#embeddinggemma-2-an-embedding-model)).
It fine-tunes `BAAI/bge-small-en-v1.5` the same way and exports it as a `.litertlm` or an
ONNX folder
([bge-small-en-v1.5](models.md#bge-small-en-v15-an-embedding-model-exported-from-the-checkpoint));
the measurements below are EmbeddingGemma 2's, and bge-small-en-v1.5's are in
[MEASUREMENTS.md](../MEASUREMENTS.md#bge-small-en-v15-a-decider-fine-tuned-and-exported).

In the app:

```dart
// ignore_for_file: experimental_member_use
final decider = await embedder.createDecider(
  options: [
    DeciderOption('card_lost', examples: [
      EmbeddingInput.text('I think I left my card in the shop'),
      EmbeddingInput.text('my card is gone and I need to block it'),
    ]),
    DeciderOption('refund', examples: [
      EmbeddingInput.text('I want my money back for this order'),
      EmbeddingInput.text('please refund the duplicate charge'),
    ]),
  ],
  embedderId: 'banking-v1',
);
```

`embedder` is the `EmbeddingModel` loaded from the file (flutter_edge_ai's
README, "Pick one of N options"). The examples are the app's own; verify
measured ten per option. The default calibration, `crossFit`, needs at least
two inputs per option and abstains below a threshold it fits on them. verify
gates on every request answered, which is
`calibration: const EmbeddingDeciderCalibration.none()`, and reports the
`crossFit` abstention beside it, ungated, for options without a description.

Every EmbeddingGemma 2 int4 file is the same size, and every file is named `model.litertlm` (bge-small-en-v1.5's
ONNX graph `model.onnx`), so two
fine-tunes are told apart only by their bytes: give the decider an
`embedderId` that changes with the file, the same one to `loadDecider` for a
saved decider, and rename the file before shipping more than one.

What has and has not been measured
([MEASUREMENTS.md](../MEASUREMENTS.md#embeddinggemma-2-a-decider-fine-tuned-and-grafted-into-googles-file)):

- litetune's own stages, end to end on banking77 (77 options), passed
  `verify` with both files: a conversion cost of -0.0002 (int8) and +0.0037
  (int4) on the 10-shot centroid decider, the int4 cost resolved in three of
  five draws and under 0.01 in all of them. On CLINC150 (150 options), run
  from the published 0.7.0, both passed too: -0.0001 (int8) and +0.0026
  (int4). On banking77 and CLINC150 with the
  decider's prefix, an earlier measurement gave int4 costs of 0.0027 and
  0.0017 and int8 0.0002; on emotion (six options), behind a classification
  prefix, both files' centroid of every training row was within 0.0005 of the
  fine-tune's.
- The fine-tune helps where the decider has few examples: at ten per option
  the files beat Google's by +0.014 (int4) and +0.018 (int8) in litetune's
  run, and the float32 fine-tune beat it by +0.030 to +0.054 at five or ten
  per option in the earlier measurement. A linear layer fitted on every training row did not help:
  Google's file scored 0.9534 against the fine-tune's 0.9389 in litetune's
  run.
- The app's default calibration, `crossFit`, abstains below a threshold it
  fits on the examples. verify fits it the same way and reports it, ungated:
  at ten per option the fine-tuned files answered 0.9068–0.9094 of the
  requests on banking77 and 0.9061–0.9082 on CLINC150, and were right on
  0.9660–0.9702 and 0.9942–0.9948 of those, where Google's file answered
  0.9558 and 0.9581 and was right on 0.9268 and 0.9594. The rows verify
  scores are all in scope.
- With a fine-tuned file, `crossFit` with keep 0.98 answered 0.9541
  (banking77) and 0.9470 (CLINC150) and refused 0.9500 of CLINC150's
  out-of-scope requests, against 0.9062 for Google's file at the default;
  `fromLabelled` fitted on in-scope requests refused 0.0988 of them, and
  `minSimilarity` 0.875 answered 0.8389 of banking77. Measured at ten per option, out-of-scope on CLINC150
  only; see [MEASUREMENTS.md](../MEASUREMENTS.md).
- Option descriptions, which the app adds to an option's centroid, were not
  used in training and are not measured.
- Measured on LiteRT-LM 0.18.0 from PyPI: on an x86 host's CPU, and with
  `verify --backend gpu` on a Mac's GPU, which passed the same gate (0.9311
  against the reference's 0.9312) with vectors further from the reference
  (cosine 0.9969 against 0.99928 on the CPU); see *The CPU and the GPU on a
  Mac* in MEASUREMENTS.md. The beans image file has also run `verify --backend
  gpu` on Windows (an Intel Arc B390) and on Linux (an NVIDIA L4), see *The GPU
  on Windows and Linux*; a text file has not been measured on a GPU there. The app's own runtime build, a phone's CPU
  through the app, Google's NPU files and the web are not measured here (an NPU
  file `convert litertlm --npu` wrote is, in [NPU targets](formats.md#embeddinggemma-2-on-npus)). Training was measured on the CPU only.
- On a 32-vCPU Intel Xeon, at four threads, verify took 47 minutes (int8) and
  35 (int4) on 11,775 rows with `--with-base`, Google's file embedded beside
  the candidate; the previous litetune, embedding one after the other on the
  same machine, took 76 and 62.

## Speech to text: a Whisper

A speech-to-text model writes down what a clip says. litetune takes OpenAI's Whisper tiny, base
and small (`openai/whisper-tiny`, `openai/whisper-base`, `openai/whisper-small`, each at a
pinned commit) through the same four commands, with no flag of its own: each stage recognises a
Whisper, or a split of speech rows, by what it is given. It tunes and measures with the decoding
[`flutter_edge_ai_speech`](https://pub.dev/packages/flutter_edge_ai_speech)'s Whisper profile uses: a 30-second window, at most 128
tokens, greedy, the transcript's language named in the prompt.

```bash
# 1. Split speech rows: {"audio": "clip.wav", "completion": "what it says", "language": "sw"}.
#    Every clip is a 16 kHz mono 16-bit PCM WAV of at most 30 s; "language" is optional and
#    "group" keeps rows of one recording or speaker on one side.
litetune prepare --data rows.jsonl --base-model openai/whisper-tiny --output-dir split

# 2. Fine-tune: LoRA on the encoder and the decoder, merged into a plain Whisper checkpoint.
#    Chooses CUDA, then MPS on a Mac, then the CPU.
litetune tune --model openai/whisper-tiny --data split/split.json --output-dir tuned

# 3. Convert: the .litertlm the app is given (a LiteRT graph with encode and decode, and the
#    tokenizer) at fp32, fp16, int8 and int4, int4 trained on the split's training clips on a
#    CUDA GPU or a Mac's GPU when there is one (LITETUNE_DEVICE=cpu: the CPU),
#    or with `convert onnx` onnxruntime-genai folders for the CPU, CUDA and WebGPU.
litetune convert litertlm --model tuned --output-dir conv
#    or ONNX:  litetune convert onnx --model tuned --output-dir onnx

# 4. Compare the file with the tuned checkpoint: word error rate on the held-out clips.
litetune verify --model conv/int8 --reference tuned --data split/split.json
#    an ONNX folder the same way:  litetune verify --model onnx/cpu-int8 --reference tuned \
#                                  --data split/split.json
```

Before you start:

- **The clips.** `prepare` copies each clip into the split and refuses, naming the row, a file
  that is not a 16 kHz mono 16-bit PCM WAV, one shorter than 161 samples or longer than 30 s, and
  a row with a `"prompt"` (Whisper takes none). Convert other audio with ffmpeg first:
  `ffmpeg -i in.mp3 -ar 16000 -ac 1 -c:a pcm_s16le out.wav`.
- **The transcripts.** The app decodes at most 128 tokens, the four prompt tokens and the end
  token included. `tune` counts each training transcript with the checkpoint's tokenizer and
  refuses the run, naming every row that does not fit; shorten or split those clips.
- **The language.** A row's `"language"` is a Whisper language code. Rows without one are
  trained with the language the base checkpoint detects on them (the most common answer). The
  tuned checkpoint's language, recorded in `tuned/litetune.json`, is the most common one over
  all training rows; `verify` decodes every held-out row with it, a row in another language
  too, as an app given the checkpoint would. A checkpoint `tune` did not make (the Hub's own
  `openai/whisper-*`, with no `litetune.json`) is decoded in each row's own language, a row
  without one in English, litetune's default.
- **What `tune` does by default.** LoRA rank 32, alpha 64, dropout 0.05, on every attention and
  MLP projection of the encoder and the decoder, learning rate 1e-3, batch 16, 5 epochs, seed 0;
  `--method full` trains every weight at 1e-5. `--lora-rank`, `--lora-alpha`, `--lora-dropout`,
  `--learning-rate`, `--batch-size`, `--epochs` and `--seed` set those values. The loss is taken on the transcript and the end token, the
  prompt being what the app writes. `--batch-size` lowers the memory a run needs, and so does
  `--micro-batch-size`, which keeps the batch: each pass of that many clips counts by its share of
  the batch's transcript tokens, so a step's gradient is the whole batch's. `--dtype float32` is
  the dtype it trains in; `--max-seq-length` is refused, because the 128 tokens the app decodes
  bound a transcript.
- **What `tune` writes.** `tuned/model/` is a plain Hugging Face Whisper checkpoint (weights,
  config, tokenizer, feature extractor), read back and compared tensor by tensor before it is
  moved into place; `tuned/litetune.json` records the run and `tuned/tune.json` is the report.
  `convert` and `verify` take `tuned` itself.

`convert litertlm` writes one folder per precision, `conv/<precision>/`, each a `model.litertlm`
(the graph, its speech-to-text metadata and the tokenizer) beside the checkpoint's tokenizer and
processor files, what the app is given
([A Whisper](formats.md#a-whisper-convert-litertlm-convert-tflite-and-convert-onnx)). `convert tflite` writes
the same folders with the graph alone, a bare `model.tflite`, for an app that loads it with
LiteRT's CompiledModel. `convert onnx` writes `onnx/<provider>-<precision>/` for `cpu`, `cuda`
and `webgpu`.

`verify` decodes the held-out clips on both sides with the app's policy and scores corpus word
error rate (WER) after one language-neutral normalisation (NFKC, case folded, punctuation and
symbols replaced with spaces), character error rate beside it. The conversion cost is the file's WER minus
the tuned checkpoint's, with a 95 % interval over clips, and a cost whose interval lies above
zero is printed under the status. `--with-base` also decodes the checkpoint `tune` started from,
so the report says what tuning gained. A LiteRT file runs on `--backend cpu` or `gpu` with no
CPU fallback; an ONNX folder runs on the provider it was built for.

What was measured, on FLEURS Swahili with litetune 0.13.3's files (each LiteRT graph a bare
`model.tflite`, fp16 with an int8 embedding table, int4 by GPTQ): tuning took word error rate on
485 held-out clips from 1.0973 to 0.3720 (tiny), 1.1454 to 0.3099 (base) and 0.8066 to 0.2298
(small). The fp32 LiteRT files wrote the tuned checkpoint's tokens on every clip; no fp16 or int8
file lost more word error rate than noise on the CPU except base's LiteRT fp16 file, +0.0021;
the GPTQ int4 files lost more than noise on the CPU and on CUDA
([MEASUREMENTS.md](../MEASUREMENTS.md#speech-to-text-whisper-on-fleurs-swahili)). Untuned, on
FLEURS in eight languages, no fp32, fp16 or int8 `.litertlm` or ONNX CPU folder lost more than
noise over the eight together
([MEASUREMENTS.md](../MEASUREMENTS.md#whisper-tiny-base-and-small-on-fleurs-in-eight-languages)).
Its conditions are under [Whisper](limitations.md#whisper).

## Robot actions: a VLA policy

A vision-language-action policy turns camera images, the robot's state and a language
instruction into a chunk of actions. litetune takes LeRobot's SmolVLA (`lerobot/smolvla_base`,
or a policy fine-tuned from it such as `lerobot/smolvla_libero`), LeRobot's GR00T N1.7
(a local policy directory such as `nvidia/gr00t17-lerobot-libero_spatial-640`) and LeRobot's π0.5
(a local policy directory such as `lerobot/pi05_libero_finetuned_v044`) through the same
four commands, with no flag of its own: each stage recognises a VLA input, and which policy it
is, by what it is given.

```bash
# 1. Split a LeRobot dataset (a directory, or a Hub id) by episode, per task, seeded.
#    The split pins the dataset's commit and the digests of its metadata.
litetune prepare --data lerobot/libero --output-dir split

# 2. Fine-tune with LeRobot's own lerobot-train: full (LeRobot's default for the policy:
#    the action expert and the state projection) or LoRA, merged into a plain policy.
#    20,000 steps unless --epochs says otherwise. Chooses CUDA, then MPS on a Mac, then CPU.
litetune tune --model lerobot/smolvla_base --data split/split.json --output-dir tuned \
              --method lora

# 3. Convert: one LiteRT file per recipe (fp32, fp16, int8, int4), or with `convert onnx` one
#    ONNX graph per recipe. SmolVLA's int4 is computed on frames of the training episodes: tuned
#    on a GPU where there is one, and every linear layer is four bits either way. With
#    `--npu QCS8275`, a SmolVLA policy is compiled in float16 for that robot board's
#    NPU.
litetune convert litertlm --model tuned --output-dir conv --recipe fp32 --recipe int8
#    or ONNX:  litetune convert onnx --model tuned --output-dir onnx --recipe fp32 --recipe int8

# 4. Compare with the float policy: actions offline on held-out episodes, then task
#    success in LIBERO's simulator, paired episode by episode (Linux x86-64; on a Mac with
#    Docker, a smoke run of one episode per suite and side in a container).
litetune verify --model conv/int8 --reference tuned --data split/split.json
#    an ONNX folder the same way:  litetune verify --model onnx/int8 --reference tuned \
#                                  --data split/split.json
```

Before you start:

- **Python and system packages.** The robot-policy stages install on Python 3.12 to 3.14, but
  LIBERO's simulator and `convert litertlm --npu QCS8275` stop at 3.13 (run on 3.12;
  [Python versions](reference.md#python-versions)), and on Linux they need `ffmpeg`; LIBERO's simulator also needs `libegl1`, `libgl1`,
  `libosmesa6` and `libglib2.0-0` ([Install](../README.md#install)).
- **The dataset.** `prepare` reads LeRobot dataset format v3.0, the one LeRobot 0.7.1 reads;
  convert an older one with LeRobot's `convert_dataset_v21_to_v30` first. litetune reads each
  episode's task instructions from its frames' `task_index` and `meta/tasks.parquet`. The
  dataset must list an `action` feature and at least one camera (a feature of dtype `image` or
  `video`), or `prepare` fails (exit 1) and writes no split (a `split.json` an earlier
  `prepare` wrote into that folder is left in place and named in `prepare.json` under
  `files_from_an_earlier_run`); `tune` fails (exit 1) before
  training on a state or action wider than the base policy's `max_state_dim` or
  `max_action_dim` in its `config.json`. The policy must list at least
  one camera (a `VISUAL` input feature) in its `config.json`, or `convert` refuses it.
- **The split folder.** `prepare` writes only into a new or empty `--output-dir`, or one it
  recorded in `.litetune-prepare-run`, never through a link below it. A folder an earlier
  litetune prepared is refused: name a new one.
- **Where to start.** `tune` has run from `lerobot/smolvla_libero` and from
  `lerobot/smolvla_base`, each on LeRobot's LIBERO dataset
  ([A SmolVLA tuned by litetune](../MEASUREMENTS.md#a-smolvla-tuned-by-litetune-from-lerobotsmolvla_base)). It passes LeRobot no camera rename
  map and lets LeRobot take the input features, cameras included, from your dataset, as
  LeRobot's PEFT example does. With `HF_HUB_OFFLINE=1` set, or when the
  Hub does not answer, a Hub id's base is read from the snapshot huggingface_hub's cache holds
  and LeRobot trains from that snapshot's folder; `litetune.json` records the Hub id as
  `base_model`, the snapshot's commit as `base_revision` and where it came from as
  `base_revision_source`. The dataset is fetched as on any run.
- **How long `tune` runs.** A SmolVLA policy by default for 20,000 steps at batch 64;
  `--epochs` sets the steps instead, as `ceil(epochs × training frames / batch)`. The run stops at `--timeout-s`, 86,400
  seconds (24 h) by default. It chooses CUDA, then MPS, then the CPU.
- **The recipe flags.** `--learning-rate`, `--batch-size`, `--seed`, and with `--method lora`
  `--lora-rank` and `--lora-alpha`, set LeRobot's values. `--micro-batch-size`, a divisor of the
  batch, splits it: LeRobot accumulates the gradient over batch ÷ micro-batch passes, and litetune
  counts LeRobot's steps, its warmup and its decay in micro-batches, so each update sees a batch
  of frames on the same schedule. `--dtype float32` or `--dtype bfloat16` sets a GR00T or
  π0.5 policy's dtype; SmolVLA's modeling reads none. `--max-seq-length` and `--lora-dropout` are
  refused with the reason: LeRobot 0.7.1 trains SmolVLA and π0.5 at the tokenizer width saved
  with the base and GR00T has no token limit, and its LoRA settings have no dropout. A LoRA run
  in bfloat16 is merged in float32.
- **What `tune` writes.** `tuned/policy/` is a plain LeRobot policy directory (`config.json`,
  `model.safetensors` and the pre- and post-processor files), loaded back with
  `SmolVLAPolicy.from_pretrained` before `tune` finishes; `tuned/litetune.json` records the run
  and `tuned/tune.json` is the report. `convert` and `verify` take `tuned` itself.
- **What `convert` takes.** A directory `tune` wrote, or a LeRobot policy directory: a Hub id is
  not taken, and a policy file that is a symbolic link is refused, except in a snapshot in this
  machine's Hugging Face cache (`<cache>/models--<org>--<name>/snapshots/<commit>`), whose files
  link into that repo's blobs, which `convert` takes as `tune` does
  ([A VLA policy](formats.md#a-vla-policy-convert-litertlm-and-convert-onnx)).

`verify` scores a policy's export by `action`, which it chooses itself for a policy, and measures two things. Offline, the held-out episodes' frames go through
the policy's own preprocessor and then through both sides with the same noise, and it reports
mean and max |Δ| of the actions, per dimension, in normalised and in robot units, with an
interval over episodes; this has no threshold. In closed loop, on a LIBERO split, it runs
LeRobot's LIBERO protocol — four suites × 10 tasks × 10 episodes per side (for a LIBERO dataset
that is not LeRobot's own, such as a local conversion of IPEC-COMMUNITY's, the suites its tasks
come from), from the same initial
states and seeds, with the cameras rendered at the size the policy's `config.json` declares and
fed to the policy's cameras by name (LIBERO's agent view to `image` or `camera1`, its wrist to
`image2`, `wrist_image` or `camera2`; a policy whose camera names say neither is could not check,
exit 4, and never fed in the order it lists them), and
each episode's noise drawn from a generator seeded by its suite, task and seed, the same on both
sides — and pairs the episodes. The task-success difference is the conversion cost
`--max-conversion-cost` gates, and a resolved cost is printed under the status
([What verify checks](verify.md#what-verify-checks-and-what-litetune-checks-for-you)). Where the
closed loop cannot run (not Linux x86-64, or a dataset that is not LIBERO), and where it runs as
the smoke run in a container on a Mac, the run ends `unmeasured`, never `passed`, and exits 3
(`failed_harness` with `--max-conversion-cost`). On your own LeRobot dataset that is always the
outcome: the offline |Δ| is the result, and it has no threshold.

The float side of the closed loop is the slow half, and it is the same for every recipe: litetune
keeps a complete one in its cache and reuses it, also from another machine
([Where litetune keeps things](reference.md#where-litetune-keeps-things)). What was measured, on
`lerobot/smolvla_libero`: [A robot policy: SmolVLA in LIBERO](../MEASUREMENTS.md#a-robot-policy-smolvla-in-libero).
Its conditions — what int4 costs this policy, and what runs where — are under
[SmolVLA](limitations.md#smolvla).

A GR00T N1.7 policy goes the same way with three differences. `convert litertlm` writes four
graphs per recipe (`embed`, `vision`, `llm`, `head`) and `verify` chains them in place of
GR00T's action call, both sides loading the policy from its own weights in float32; `convert
onnx` writes five (`embed`, `vision`, `llm`, `head_prefix`, `head_step`); and `tune` uses GR00T's own defaults (batch 32, 10,000 steps unless
`--epochs` says otherwise), with LoRA on the action head's attention. Its runs need Linux
x86-64 for the closed loop as SmolVLA's do, and the policy's tokenizer,
`nvidia/Cosmos-Reason2-2B`, is fetched from the Hub, in the closed loop at one commit both sides
use and the reference key records. What was measured, on
`nvidia/gr00t17-lerobot-libero_spatial-640`:
[A robot policy: GR00T N1.7 in LIBERO](../MEASUREMENTS.md#a-robot-policy-gr00t-n17-in-libero);
its conditions are under [GR00T N1.7](limitations.md#gr00t-n17).

A π0.5 policy goes the GR00T way: `convert litertlm` writes four graphs per recipe (`embed`,
`vision`, `prefix`, `head`) and `convert onnx` four (`embed`, `vision`, `prefix`, `step`), and
`verify` chains them in place of the policy's `sample_actions`, both sides loading the policy
from its own weights in float32. The closed loop asks for 10 of each chunk's 50 actions, as
LeRobot's LIBERO evaluation of π0.5 does. `tune` uses LeRobot's π0.5 LIBERO recipe (batch 64,
30,000 steps) with PI05Config's schedule (learning rate 2.5e-5 after 1,000 warmup steps,
decaying to 2.5e-6 over the whole run rather than over the checkpoint's own decay steps), with LoRA on LeRobot's own targets for π0.5:
the action expert's query and value projections and the action and time projections, rank 16.
The policy's tokenizer, `google/paligemma-3b-pt-224`, is gated on the Hub. What was measured,
on `lerobot/pi05_libero_finetuned_v044`:
[A robot policy: π0.5 in LIBERO](../MEASUREMENTS.md#a-robot-policy-π05-in-libero); its conditions
are under [π0.5](limitations.md#π05).
