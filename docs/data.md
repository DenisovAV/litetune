# Your data

One JSON object per line. Scoring rows need a `prompt` and a `target`; training
rows add the `completion` text the model should produce, or let `prepare` derive
it from the target. A row that gives both is refused when they disagree: a string
target must equal its completion once whitespace is collapsed, and a call's
completion must name its tool (with `--base-model` of a family whose call format
litetune records, it must read as exactly that call). A row that gives a `schema`
gives no completion of its own: `prepare` always writes it from the target.

**The shape of the row is how you declare the task.** An object target with a
`name` is a tool call:

```json
{"prompt": "<start_of_turn>developer\nYou are a model that can do function calling with the following functions\n<start_function_declaration>declaration:set_alarm{description:<escape>Sets an alarm<escape>,parameters:{properties:{hour:{description:<escape>Hour of the alarm<escape>,type:<escape>STRING<escape>}},required:[<escape>hour<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\n<end_of_turn>\n<start_of_turn>user\nset an alarm for 7\n<end_of_turn>\n<start_of_turn>model\n", "target": {"name": "set_alarm", "args": {"hour": "7"}}}
```

A bare string is the answer itself:

```json
{"prompt": "classify the sentiment: it was fine", "target": "neutral"}
```

These two shapes rather than a target plus a `--target-kind`, because those two could
disagree and a shape cannot disagree with itself. `verify` reads the shape and
chooses the scorer: `tool-call` for calls, `exact-text` for strings. A file of
both shapes is two tasks: `prepare` refuses it, naming how many rows are calls
and how many strings, as `verify` would; and `verify` refuses a `--scorer` that
contradicts the rows.

A row that also gives a `schema` is the third shape: its `target` is a JSON
value that schema accepts, and `verify` picks its scorer from the rows —
[Structured output](tasks.md#structured-output-json-by-a-schema). The `schema`
field is reserved for that: a dataset whose rows carry a `schema` that is not a
JSON Schema (a table definition for text-to-SQL, say) is refused, and the
refusal says to rename the field.

**The prompt is exactly what your application will send the model.** An
application that renders the tool declarations and every turn marker into the
prompt itself sends a prompt the runtime must not template again, and `tune`
trains it `prerendered`. The sentiment row is bare text for a runtime that
applies the model's own chat template, so it trains `runtime_rendered` — as does
a tool call whose declarations the runtime renders, in
[Tool calling through the runtime](tasks.md#tool-calling-through-the-runtime). `tune`
tells the two apart by the control tokens in the prompts, and refuses a file
in which any prompt differs from the rest, naming the first row of each kind,
unless you declare a mode with `--prompt-mode` and add `--force-prompt-mode`; `prepare`, which has no such
flag, refuses it too.

`prepare` splits one raw file into `train.jsonl` and `heldout.jsonl`, in an
`--output-dir` that is new, empty, or one an earlier `prepare` wrote: it records every
file it writes there, with its sha256, in `.litetune-prepare-run`, and replaces or
removes only a file it recorded whose bytes are unchanged. A folder without that record,
or a file in the way that is not one of its own (edited since, a link, a folder), is
refused, naming the paths, and so is a folder holding the `--data` file under a name it
writes. Files it did not write, inside `images/` too, are left alone. A run writes its
files beside the folder's first and then moves them into place; when a run writes no
split, or the move fails part way, its `prepare.json` says which files are its own;
each file's sha256 is recorded before it moves, so a run stopped part way can run again
in the same folder. This guards against mistakes and unrelated files; it does not guard the folder against another process writing into it while `prepare` runs, or against a manifest forged by someone who can write the folder. It refuses
malformed JSON, rows with no `prompt` or one that is not text, a key given twice
in one row, and, with `--base-model`, a row whose `image` that model is not one litetune
reads pictures for, or whose `audio` it is not one litetune trains on audio for: trained as
their text alone, such rows would teach answers to inputs the model never sees. Text rows need `--context-length`. Given `--tokenizer`, or `--base-model`
alone, whose tokenizer it then uses (another `--tokenizer` beside `--base-model` is
refused), it measures every text row as the sequence `tune` trains: the prompt through
the tokenizer's chat template, the completion and the ending `tune` appends. A row
with a picture or an audio clip is measured as its text plus the most the picture or
clip becomes. A row
too long for the sequence limit fails before you rent a GPU rather than after;
without a tokenizer the split is written and `prepare` exits 4, could not check (1
when another check failed).
With `--base-model` it also runs `tune`'s own checks of the calls and the tool
channel, so a split `tune` would refuse is refused here. It also profiles every
tool call's arguments, to warn, in the report's limitations, when exact match may
not tell models apart.
That check does not apply where every row's target is a string or a schema's JSON
value: the report lists it as skipped, which says nothing else about the split, and
a split that passes the rest ends `passed`. Calls with no arguments pass it. Where
only some rows carry a `target`, it ends could not check: `verify` scores labelled
rows alone.

`convert onnx` takes only a checkpoint trained on bare prompts (`runtime_rendered`): a
prompt that already carries the model's turn markers trains `prerendered`, and that
checkpoint is refused at `convert onnx`, after training.

The held-out rows — a fifth of the file by default, `--heldout-fraction` or
`--heldout-size` to change it — are never trained on. Scoring a model on rows it was fitted to
measures memorisation rather than whether it answers new inputs. The split is
derived from the file's content hash, so re-running `prepare` puts the same rows
on the same side. Rows that repeat a prompt, whitespace collapsed as the exact-text
scorer compares text, stay on one side, under any `group` they name; the report
counts them under `duplicates`. A prompt trained toward two different answers, as
completions or targets, is kept, its rows on one side like any repeated prompt; the report
lists each such prompt under `duplicates.conflicts`, by line, with every answer and how many
rows give it, and the summary counts them. Training teaches the model toward every answer,
and a held-out prompt given different answers caps every model's score on it; the limitation
says how many held-out rows that is. EmbeddingGemma 2's image rows are the exception: one
picture under two labels is refused, naming both lines.

Rows with a video are the [picture rows'](models.md#pictures) shape with a clip in place of the picture, for
`--base-model HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (and `tune --model` of it):
`{"prompt": "What color is the cube?", "completion": "red", "video": "clips/0001.mp4"}`, the
path read as an `image` is, absolute or relative to the JSONL file. `prepare` decodes each
distinct clip once, in the `video-frames` environment (`train-vision` plus `torchcodec==0.17.0`,
which loads the FFmpeg already installed on the machine,
[Stage environments](reference.md#stage-environments)): the frames are the ones the
checkpoint's own video processor samples at its pinned revision (about one a second, at most 64),
and the text between them is the one its processor writes (each frame's time, the frame count and
the clip's length). It proves, per clip, that those frames given as pictures with that text
between them give the input ids of the checkpoint's own video path, and refuses the clip when
they do not. The split holds no copy of the clip: `video/<sha256>.json` is the clip's
manifest — its sha256, the decoder's versions, the sampled indices, the text parts and the proof —
and `video/frames/<sha256>.png` its frames, lossless at the size they were decoded, shared by
every row and clip that gives the same frame; a row names its manifest and the manifest's
sha256. Only MP4, MOV, Matroska, WebM and AVI files are decoded, each checked to be a
well-formed container of that kind: FFmpeg reads a playlist, a list of files or a stream
description by opening what it names, so such a file given as a video would read other files
into frames. Refused, naming the row: a `video` that is a list (several clips in one turn), a
row with both an `image` and a `video`, a file that mixes rows with and without a video, a
target that is a tool call, rows read as decisions or given `--declarations`, rows with a video
for a model litetune does not train on video (for Qwen 3.5 with why,
[Video](models.md#video)), and a row longer with its video than the 8192 tokens a SmolVLM2
bundle holds. CLEVRER's descriptive questions (`ghomasHudson/clevrer` on the Hugging Face Hub,
config `descriptive`) are the rows litetune's video measurement uses
([MEASUREMENTS.md](../MEASUREMENTS.md#smolvlm2-500m-on-video-clevrer)).

Speech rows for a Whisper are JSONL with a clip in place of a prompt:
`{"audio": "clips/0001.wav", "completion": "what the clip says"}`, with an optional
`"language"` (a Whisper language code such as `"sw"`) and an optional `"group"`. A clip is a
16 kHz mono 16-bit PCM WAV of at most 30 seconds, its path absolute or relative to the JSONL
file; `prepare --base-model openai/whisper-tiny` (or base, or small) checks each clip, copies it
into the split as `audio/<sha256>.wav` and refuses, naming the line, a clip it cannot read, a
row with a `"prompt"`, and keys it does not know. Rows of one `group` — one recording, one
speaker — stay on one side; without one, each clip is its own group
([Speech to text](tasks.md#speech-to-text-a-whisper)).

A robot policy's data is not JSONL: `prepare --data` takes a LeRobot dataset, a directory
holding `meta/info.json` or a Hub id such as `lerobot/libero`, and writes `split.json`. An
`org/name` that is no path here is read as the Hub id, a folder `org` beside it included (a
LeRobot home under the working directory is one). Beside such a folder, `prepare` says before
the download that it reads the Hub's dataset, and `prepare.json`'s `limitations` names the id,
its revision and the folder, as `convert`'s calibration detail does; when the Hub does not give
that dataset, the reason names the folder, for a local path with a typo in it. The split is by episode, per task, seeded: the same fifth by default, an episode on one side only,
the dataset's commit and the digests of its metadata recorded so that `tune` and `verify` can
refuse a dataset that changed. The dataset must be LeRobot format v3.0, the one LeRobot 0.7.1
reads; convert an older one with LeRobot's `convert_dataset_v21_to_v30` first. A dataset with no
`action` feature or no camera fails `prepare`, as no policy `tune` trains can learn from it.
`prepare` writes into a new or empty `--output-dir`, or one an earlier `prepare` marked with
`.litetune-prepare-run`, and replaces there only the files that list records, never through a
link. The JSONL flags (`--tokenizer`, `--context-length` and the rest)
are refused on that path ([Robot actions](tasks.md#robot-actions-a-vla-policy)).
