/// The Python programs that run a robot policy's converted graphs, one per
/// policy and format, put together from the parts the policies share. A policy
/// is a graph with its own processors, so its program prepares the frames, the
/// state and the instruction itself.
library;

import 'measured_cards.dart';
import 'run_examples.dart';

/// [slug]'s setup and program in [format], loading from [folder].
(RunBlock, RunBlock) robotPython(
  String slug,
  ModelFormat format,
  String folder,
) {
  final litert = format == ModelFormat.litert;
  final runtime = litert ? 'ai-edge-litert' : 'onnxruntime';
  final (start, rest) = switch (slug) {
    'smolvla' => (
      litert
          ? 'model = CompiledModel.from_file(f"{folder}/model.tflite")\n\n\n'
          : 'session = ort.InferenceSession(f"{folder}/model.onnx", '
                'providers=["CPUExecutionProvider"])\n\n\n',
      [_smolvlaInputs, litert ? _smolvlaLiteRt : _smolvlaOnnx],
    ),
    'pi05' => (
      '\n${litert ? _pi05RunLiteRt : _pi05RunOnnx}',
      [
        _pi05Inputs,
        litert ? _pi05EmbedLiteRt : _pi05EmbedOnnx,
        _pi05Prefix,
        litert ? _pi05HeadLiteRt : _pi05HeadOnnx,
      ],
    ),
    _ => throw StateError('$slug has no program'),
  };
  return (
    (
      syntax: 'bash',
      code:
          'pip install $runtime==${kRunPackages[runtime]} '
          'transformers safetensors av pyarrow huggingface_hub'
          '${slug == 'pi05' ? _paligemmaTerms : ''}',
    ),
    (
      syntax: 'python',
      code: [
        litert ? _importsLiteRt : _importsOnnx,
        'folder = "$folder"\n',
        start,
        _observation,
        ...rest,
      ].join().trim(),
    ),
  );
}

const _importsLiteRt = r'''
import av
import numpy as np
import pyarrow.parquet as pq
from ai_edge_litert.compiled_model import CompiledModel
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoTokenizer

''';

const _importsOnnx = r'''
import av
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoTokenizer

''';

/// π0.5 reads its prompt with PaliGemma's tokenizer, a gated repository.
const _paligemmaTerms =
    '\n# Accept the terms at https://huggingface.co/google/paligemma-3b-pt-224, then:'
    '\nhf auth login';

/// One LIBERO observation, and the resize both policies prepare a frame with.
const _observation = r'''
# One observation: the first frame of the first episode of lerobot/libero.
# On a robot these are its two camera frames ([height, width, 3] uint8 RGB),
# its 8-value state and your instruction.
def libero(path):
    return hf_hub_download("lerobot/libero", path, repo_type="dataset")


def first_frame(camera):
    with av.open(libero(f"videos/observation.images.{camera}/chunk-000/file-000.mp4")) as video:
        return next(video.decode(video=0)).to_ndarray(format="rgb24")


row = pq.read_table(libero("data/chunk-000/file-000.parquet")).slice(0, 1).to_pylist()[0]
tasks = pq.read_table(libero("meta/tasks.parquet")).to_pylist()
task = next(t["__index_level_0__"] for t in tasks if t["task_index"] == row["task_index"])
frames = [first_frame("image"), first_frame("image2")]
state = np.asarray(row["observation.state"], np.float32)


def resize(x, height, width):  # bilinear, as torch's F.interpolate(align_corners=False)
    def taps(n, m):
        p = np.clip((np.arange(m) + 0.5) * n / m - 0.5, 0, n - 1)
        i = p.astype(int)
        return i, np.minimum(i + 1, n - 1), (p - i).astype(np.float32)

    (i, i1, a), (j, j1, b) = taps(x.shape[0], height), taps(x.shape[1], width)
    a, b = a[:, None, None], b[None, :, None]
    top = x[i][:, j] * (1 - b) + x[i][:, j1] * b
    bottom = x[i1][:, j] * (1 - b) + x[i1][:, j1] * b
    return top * (1 - a) + bottom * a


''';

/// SmolVLA's frame, state, instruction and noise.
const _smolvlaInputs = r'''
def camera(frame, size=512):  # -> [1, 3, 512, 512] float32 in [-1, 1], padded on the left and top
    x = np.asarray(frame, np.float32) / 255
    ratio = max(x.shape[0], x.shape[1]) / size
    x = resize(x, int(x.shape[0] / ratio), int(x.shape[1] / ratio))
    out = np.zeros((size, size, 3), np.float32)
    out[size - x.shape[0]:, size - x.shape[1]:] = x
    return (out * 2 - 1).transpose(2, 0, 1)[None]


pre = load_file(f"{folder}/policy_preprocessor_step_5_normalizer_processor.safetensors")
post = load_file(f"{folder}/policy_postprocessor_step_0_unnormalizer_processor.safetensors")
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
tokens = tokenizer(task + "\n", max_length=48, padding="max_length", truncation=True,
                   return_tensors="np")
normalised = (state - pre["observation.state.mean"]) / (pre["observation.state.std"] + 1e-8)
noise = np.random.default_rng(0).standard_normal((1, 50, 32), dtype=np.float32)

''';

/// π0.5's frame, and its instruction with the state in it.
const _pi05Inputs = r'''
def camera(frame, size=224):  # -> [1, 3, 224, 224] float32 in [-1, 1], padded evenly on both sides
    x = np.asarray(frame, np.float32) / 255
    ratio = max(x.shape[0], x.shape[1]) / size
    x = resize(x, int(x.shape[0] / ratio), int(x.shape[1] / ratio))
    top, left = (size - x.shape[0]) // 2, (size - x.shape[1]) // 2
    out = np.zeros((size, size, 3), np.float32)
    out[top:top + x.shape[0], left:left + x.shape[1]] = x
    return (out * 2 - 1).transpose(2, 0, 1)[None]


pre = load_file(f"{folder}/policy_preprocessor_step_2_normalizer_processor.safetensors")
post = load_file(f"{folder}/policy_postprocessor_step_0_unnormalizer_processor.safetensors")
normalised = (state - pre["observation.state.mean"]) / (pre["observation.state.std"] + 1e-8)
bins = np.digitize(normalised, np.linspace(-1, 1, 257)[:-1]) - 1  # the state as 256 bins
text = task.strip().replace("_", " ").replace("\n", " ")
prompt = f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: "
tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224", padding_side="right")
tokens = tokenizer(prompt, max_length=200, padding="max_length", truncation=True,
                   return_tensors="np")
prompt_mask = tokens["attention_mask"].astype(np.float32)
noise = np.random.default_rng(0).standard_normal((1, 50, 32), dtype=np.float32)

''';

/// π0.5's prefix: the image and prompt embeddings, and their mask.
const _pi05Prefix = r'''
# Two cameras' 256 image tokens each, the empty third camera's zeros, then the 200 prompt tokens.
embs = np.concatenate(image_embs + [np.zeros((1, 256, 2048), np.float32), lang], axis=1)
pad = np.concatenate([np.ones((1, 512)), np.zeros((1, 256)), prompt_mask], axis=1).astype(np.float32)
positions = (np.cumsum(pad, axis=1) - 1).astype(np.float32)
offset = np.array([pad.sum()], np.float32)

''';

const _smolvlaLiteRt = r'''
feeds = [camera(frames[0]), camera(frames[1]), np.ones((1, 2), bool),
         tokens["input_ids"].astype(np.int32), tokens["attention_mask"].astype(bool),
         np.pad(normalised, (0, 24))[None].astype(np.float32), noise]

S = "serving_default"
inputs = {f"args_{i}": model.create_input_buffer_by_name(S, f"args_{i}") for i in range(7)}
outputs = {"output_0": model.create_output_buffer_by_name(S, "output_0")}
for i, value in enumerate(feeds):
    inputs[f"args_{i}"].write(np.ascontiguousarray(value))
model.run_by_name(S, inputs, outputs)
out = outputs["output_0"].read(50 * 32, np.float32).reshape(50, 32)
actions = out[:, :7] * post["action.std"] + post["action.mean"]

print(task)
print(actions.shape)  # (50, 7): the next 50 actions, 7 values each
print(actions[0])
''';

const _smolvlaOnnx = r'''
feeds = {"image0": camera(frames[0]), "image1": camera(frames[1]),
         "image_mask": np.ones((1, 2), bool),
         "lang_tokens": tokens["input_ids"].astype(np.int64),
         "lang_mask": tokens["attention_mask"].astype(bool),
         "state": np.pad(normalised, (0, 24))[None].astype(np.float32), "noise": noise}
(out,) = session.run(None, feeds)
actions = out[0, :, :7] * post["action.std"] + post["action.mean"]

print(task)
print(actions.shape)  # (50, 7): the next 50 actions, 7 values each
print(actions[0])
''';

const _pi05RunLiteRt = r'''
def load(name):
    return CompiledModel.from_file(f"{folder}/{name}.tflite")


def run(model, *values):  # inputs args_0, args_1, ... in order; returns the outputs in order
    S = "serving_default"
    inputs = {f"args_{i}": model.create_input_buffer_by_name(S, f"args_{i}")
              for i in range(len(values))}
    for i, value in enumerate(values):
        inputs[f"args_{i}"].write(np.ascontiguousarray(value))
    details = model.get_output_tensor_details(S)
    outputs = {name: model.create_output_buffer_by_name(S, name) for name in details}
    model.run_by_name(S, inputs, outputs)
    return [outputs[name].read(int(np.prod(details[name]["shape"])), np.float32)
            .reshape(details[name]["shape"]) for name in sorted(details)]


''';

const _pi05RunOnnx = r'''
def load(name):
    return ort.InferenceSession(f"{folder}/{name}.onnx", providers=["CPUExecutionProvider"])


''';

const _pi05EmbedLiteRt = r'''
embed, vision, prefix, head = (load(name) for name in ("embed", "vision", "prefix", "head"))
image_embs = [run(vision, camera(frame))[0] for frame in frames]
(lang,) = run(embed, tokens["input_ids"].astype(np.int32))

''';

const _pi05EmbedOnnx = r'''
embed, vision, prefix, step = (load(name) for name in ("embed", "vision", "prefix", "step"))
image_embs = [vision.run(None, {"image": camera(frame)})[0] for frame in frames]
(lang,) = embed.run(None, {"input_ids": tokens["input_ids"].astype(np.int64)})

''';

const _pi05HeadLiteRt = r'''
keys, values = run(prefix, embs, pad, positions)
(out,) = run(head, keys, values, pad, offset, noise)
actions = out[0, :, :7] * post["action.std"] + post["action.mean"]

print(task)
print(actions.shape)  # (50, 7): the next 50 actions, 7 values each
print(actions[0])
''';

const _pi05HeadOnnx = r'''
keys, values = prefix.run(None, {"prefix_embs": embs, "pad_mask": pad, "position_ids": positions})
x, steps = noise, 10
dt = -1.0 / steps
for k in range(steps):  # flow matching from t = 1 to 0, Euler steps
    time = np.array([1.0 + k * dt], np.float32)
    (v,) = step.run(None, {"x": x, "time": time, "keys": keys, "values": values,
                           "pad_mask": pad, "offset": offset})
    x = (x + np.float32(dt) * v).astype(np.float32)
actions = x[0, :, :7] * post["action.std"] + post["action.mean"]

print(task)
print(actions.shape)  # (50, 7): the next 50 actions, 7 values each
print(actions[0])
''';
