# Your data

One JSON object per line. Scoring rows need a `prompt` and a `target`; training
rows add the `completion` text the model should produce, or let `prepare` derive
it from the target. A row that gives a `schema` gives no completion of its own:
`prepare` always writes it from the target.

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
that mixes them unless you declare which one it is.

`prepare` splits one raw file into `train.jsonl` and `heldout.jsonl`; it refuses
malformed JSON and rows with no `prompt`. Text rows need `--context-length`. Given
`--tokenizer` it also reports the token-length distribution, so a row too long
for the sequence limit fails before you rent a GPU rather than after; without
`--tokenizer` the split is written and `prepare` exits 4, could not check. It also
profiles every tool call's arguments, to warn when exact match cannot measure them.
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
on the same side.

A robot policy's data is not JSONL: `prepare --data` takes a LeRobot dataset, a directory
holding `meta/info.json` or a Hub id such as `lerobot/libero`, and writes `split.json`. The
split is by episode, per task, seeded: the same fifth by default, an episode on one side only,
the dataset's commit and the digests of its metadata recorded so that `tune` and `verify` can
refuse a dataset that changed. The dataset must be LeRobot format v3.0, the one LeRobot 0.7.0
reads; convert an older one with LeRobot's `convert_dataset_v21_to_v30` first. The JSONL flags (`--tokenizer`, `--context-length` and the rest)
are refused on that path ([Robot actions](tasks.md#robot-actions-a-vla-policy)).
