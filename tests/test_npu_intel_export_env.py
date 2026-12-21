# ruff: noqa: E501 -- the two scripts below build and read a model; their lines are kept whole.
"""The Intel convert's local scripts, run for real in the embed-export environment
(`envs.EMBED_EXPORT`) on a small synthetic .litertlm: the cut with its external weights
inlined, the RMSNorm rewrite and inlining (checked by LiteRT's interpreter against
x * rsqrt(mean(x^2) + 256 eps) * w), and the pack read back. Skipped where that environment
has not been provisioned on this machine (it is found at import, before the suite isolates
the environment directory).

CI runs it in a job of its own, `intel-pack-on-the-builder`, which provisions the environment.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from litetune import envs, npu_intel

_ENV = envs.EMBED_EXPORT.path
_PYTHON = _ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

pytestmark = pytest.mark.skipif(
    not _PYTHON.is_file(), reason=f"the embed-export environment is not provisioned at {_ENV}"
)

# A text encoder of one signature, encoder_1x3: one odml.rms_norm composite over x with its
# weight w in the file's TFLiteWeights, as the graft's encoder holds its weights.
_BUILD = r"""
import sys, numpy as np, flatbuffers
from ai_edge_litert import schema_py_generated as s
from litert_lm_builder import litertlm_builder as lb
from litert_lm_builder.runtime.proto import embedding_metadata_pb2

def tensor(name, shape, dtype=s.TensorType.FLOAT32, buffer=0):
    t = s.TensorT(); t.name = name.encode(); t.shape = np.array(shape, dtype=np.int32); t.type = dtype; t.buffer = buffer
    return t

def op(code, ins, outs, opts=None, opts_type=0):
    o = s.OperatorT(); o.opcodeIndex = code; o.inputs = np.array(ins, dtype=np.int32); o.outputs = np.array(outs, dtype=np.int32)
    if opts is not None: o.builtinOptionsType, o.builtinOptions = opts_type, opts
    return o

def code(b):
    c = s.OperatorCodeT(); c.builtinCode = b; c.deprecatedBuiltinCode = min(b, 127); c.version = 1; return c

B = s.BuiltinOperator
m = s.ModelT(); m.version = 3
m.operatorCodes = [code(B.MUL), code(B.MEAN), code(B.ADD), code(B.RSQRT), code(B.STABLEHLO_COMPOSITE)]
def buf(arr=None):
    b = s.BufferT()
    if arr is not None: b.data = np.frombuffer(np.asarray(arr).tobytes(), dtype=np.uint8).copy()
    m.buffers.append(b); return len(m.buffers) - 1
m.buffers = []
buf()  # 0: empty
axis = buf(np.array([-1], dtype=np.int32)); eps = buf(np.array(1e-6, dtype=np.float32))
w = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32)
# decomposition subgraph 1: x, w -> y
d = s.SubGraphT(); d.name = b"odml.rms_norm_0"
d.tensors = [tensor("x", [1, 3, 4]), tensor("w", [4]), tensor("sq", [1, 3, 4]), tensor("axis", [1], s.TensorType.INT32, axis),
             tensor("mean", [1, 3, 1]), tensor("eps", [], buffer=eps), tensor("add", [1, 3, 1]), tensor("r", [1, 3, 1]),
             tensor("xr", [1, 3, 4]), tensor("y", [1, 3, 4])]
mo = s.MulOptionsT(); me = s.ReducerOptionsT(); me.keepDims = True; ad = s.AddOptionsT()
d.operators = [op(0, [0, 0], [2], mo, s.BuiltinOptions.MulOptions), op(1, [2, 3], [4], me, s.BuiltinOptions.ReducerOptions),
               op(2, [4, 5], [6], ad, s.BuiltinOptions.AddOptions), op(3, [6], [7]), op(0, [0, 7], [8], mo, s.BuiltinOptions.MulOptions),
               op(0, [8, 1], [9], mo, s.BuiltinOptions.MulOptions)]
d.inputs = np.array([0, 1], dtype=np.int32); d.outputs = np.array([9], dtype=np.int32)
# entry subgraph 0: x, w(external) -> composite -> y
g = s.SubGraphT(); g.name = b"main"
wt = tensor("w_ext", [4]); wt.buffer = 0; wt.externalBuffer = 1
g.tensors = [tensor("x", [1, 3, 4]), wt, tensor("y", [1, 3, 4])]
co = s.StableHLOCompositeOptionsT(); co.name = b"odml.rms_norm"; co.decompositionSubgraphIndex = 1
c = op(4, [0, 1], [2]); c.builtinOptions2Type = s.BuiltinOptions2.StableHLOCompositeOptions; c.builtinOptions2 = co
g.operators = [c]; g.inputs = np.array([0], dtype=np.int32); g.outputs = np.array([2], dtype=np.int32)
m.subgraphs = [g, d]
grp = s.ExternalBufferGroupT(); grp.name = b"tflite_weights"; m.externalBufferGroups = [grp]
eb = s.ExternalBufferT(); eb.id = 1; eb.group = 0; eb.offset = 0; eb.length = 16; m.externalBuffers = [eb]
sig = s.SignatureDefT(); sig.signatureKey = b"encoder_1x3"; sig.subgraphIndex = 0
ti = s.TensorMapT(); ti.name = b"x"; ti.tensorIndex = 0; to = s.TensorMapT(); to.name = b"y"; to.tensorIndex = 2
sig.inputs = [ti]; sig.outputs = [to]; m.signatureDefs = [sig]
b = flatbuffers.Builder(1024); b.Finish(m.Pack(b), file_identifier=b"TFL3")
out = sys.argv[1]
open(out + ".enc.tflite", "wb").write(b.Output()); open(out + ".enc.weights", "wb").write(w.tobytes())
meta = embedding_metadata_pb2.EmbeddingMetadata(min_runtime_version=sys.argv[2])
open(out + ".meta.pb", "wb").write(meta.SerializeToString()); open(out + ".tok.spm", "wb").write(b"tok")
bl = lb.LitertLmFileBuilder()
bl.add_embedding_metadata(out + ".meta.pb"); bl.add_sentencepiece_tokenizer(out + ".tok.spm")
bl.add_tflite_model(out + ".enc.tflite", "embedder")
bl.add_tflite_model(out + ".enc.tflite", "text_encoder")
bl.add_tflite_weights(out + ".enc.weights", "embedder")
bl.add_tflite_weights(out + ".enc.weights", "text_encoder")
# The picture side of a graft, for the pack with vision: the adapter with its weights, and end_of_vision.
bl.add_tflite_model(out + ".enc.tflite", "vision_adapter", backend_constraint="cpu"); bl.add_tflite_model(out + ".enc.tflite", "end_of_vision")
bl.add_tflite_weights(out + ".enc.weights", "vision_adapter")
if sys.argv[3] == "as-asked":
    # A file of a builder before 0.20.0: its metadata is what the caller gave.
    bl._with_external_weights_min_runtime_version = lambda sections: sections
with open(out, "wb") as f: bl.build(f, weights_in_model_graph=True)
print("ok")
"""

_CHECK = r"""
import json, sys
import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter

path = sys.argv[1]
m = s.ModelT.InitFromPackedBuf(bytearray(open(path, "rb").read()), 0)
codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in m.operatorCodes]
entry = m.subgraphs[m.signatureDefs[0].subgraphIndex]
composites = sum(codes[o.opcodeIndex] == s.BuiltinOperator.STABLEHLO_COMPOSITE for o in entry.operators)
runner = Interpreter(model_path=path).get_signature_runner("encoder_1x3")
# Small enough that eps and 256 eps give different norms: only the rewrite matches.
x = (np.arange(12, dtype=np.float32).reshape(1, 3, 4) + 1) * 2e-3
y = runner(x=x)["y"]
w = np.array([0.5, 1, 2, 4], np.float32)
ref = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6 * 256) * w
print(json.dumps({"composites": int(composites), "external": bool(m.externalBuffers),
                  "err": float(np.abs(y - ref).max())}))
"""


def _run(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    path = cwd / "script.py"
    path.write_text(script, encoding="utf-8")
    return subprocess.run(
        [str(_PYTHON), str(path), *args], cwd=cwd, capture_output=True, text=True, timeout=300
    )


_READ = r"""
import json, sys
from litert_lm_builder import litertlm_header_schema_py_generated as hs
from litert_lm_builder.runtime.proto import embedding_metadata_pb2

data = open(sys.argv[1], "rb").read()
objs = hs.LiteRTLMMetaData.GetRootAs(data[32:int.from_bytes(data[24:32], "little")], 0).SectionMetadata()
out = []
for i in range(objs.ObjectsLength()):
    o = objs.Objects(i)
    items = {}
    for j in range(o.ItemsLength()):
        v = hs.StringValue(); v.Init(o.Items(j).Value().Bytes, o.Items(j).Value().Pos)
        items[o.Items(j).Key().decode()] = v.Value().decode()
    out.append([o.DataType(), items.get("model_type"), items.get("backend_constraint")])
first = objs.Objects(0)
meta = embedding_metadata_pb2.EmbeddingMetadata.FromString(data[first.BeginOffset():first.EndOffset()])
T = hs.AnySectionDataType
print(json.dumps({"min_runtime_version": meta.min_runtime_version,
                  "sections": [m for t, m, _ in out if t == T.TFLiteModel],
                  "constraints": {m: c for _, m, c in out if c},
                  "weights": [m for t, m, _ in out if t == T.TFLiteWeights]}))
"""


@pytest.mark.parametrize("vision", [False, True], ids=["text", "text and vision"])
@pytest.mark.parametrize(
    ("named", "written", "read"),
    [
        ("", "stamped", "0.19.0"),
        # Metadata a builder before 0.20.0 left as it was: the pack raises it, and says ok.
        ("", "as-asked", "0.19.0"),
        ("0.9.0", "as-asked", "0.19.0"),
        ("0.19", "as-asked", "0.19"),
        ("0.20.0", "stamped", "0.20.0"),
    ],
)
def test_the_pack_reads_back_whatever_builder_wrote_the_base(
    named, written, read, vision, tmp_path
):
    source, out = tmp_path / "s.litertlm", tmp_path / "p.litertlm"
    built = _run(_BUILD, str(source), named, written, cwd=tmp_path)
    assert built.returncode == 0, built.stderr
    encoder = str(source) + ".enc.tflite"
    spec = {
        "base": str(source),
        "text": encoder,
        "vision": encoder if vision else None,
        "out": str(out),
        "answer": str(tmp_path / "pack.out"),
    }
    (tmp_path / "pack.json").write_text(json.dumps(spec))
    _run(npu_intel._PACK_SCRIPT, str(tmp_path / "pack.json"), cwd=tmp_path)
    answer = json.loads((tmp_path / "pack.out").read_text())
    assert answer["ok"], answer["reason"]
    back = _run(_READ, str(out), cwd=tmp_path)
    assert back.returncode == 0, back.stderr
    models, weights = ["embedder", "text_encoder"], ["embedder"]
    if vision:
        models += ["vision_encoder", "vision_adapter", "end_of_vision"]
        weights += ["vision_adapter"]
    assert json.loads(back.stdout.strip().splitlines()[-1]) == {
        "min_runtime_version": read,
        "sections": [f"tf_lite_{m}" for m in models],
        "weights": [f"tf_lite_{m}" for m in weights],
        # Google's text-vision file marks its adapter this way.
        "constraints": {"tf_lite_vision_adapter": "cpu"} if vision else {},
    }


def test_cut_rewrite_and_pack_on_a_synthetic_file(tmp_path):
    source = tmp_path / "s.litertlm"
    built = _run(_BUILD, str(source), "", "stamped", cwd=tmp_path)
    assert built.returncode == 0, built.stderr
    cut_spec = tmp_path / "cut.json"
    cut_spec.write_text(
        json.dumps(
            {
                "source": str(source),
                "parts": [
                    {
                        "name": "text_encoder",
                        "model_type": "tf_lite_text_encoder",
                        "keep": ["encoder_1x3"],
                    }
                ],
                "scale": npu_intel.RMS_NORM_SCALE,
                "work": str(tmp_path),
                "answer": str(tmp_path / "cut.out"),
            }
        )
    )
    done = _run(npu_intel._CUT_SCRIPT, str(cut_spec), cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    cut = json.loads((tmp_path / "cut.out").read_text())["parts"]["text_encoder"]
    assert cut["rms_norm"] == {"rewritten": 1, "skipped": 0, "inlined": 1, "scale": 0.0625}
    assert cut["weights_bytes"] == 16
    assert cut["io"]["encoder_1x3"]["inputs"] == [["x", [1, 3, 4], 0]]
    checked = _run(_CHECK, cut["path"], cwd=tmp_path)
    assert checked.returncode == 0, checked.stderr
    facts = json.loads(checked.stdout.strip().splitlines()[-1])
    # No composite left in the signature, the weights inline, and the rewritten norm is
    # x/16 squared: eps weighs 256 times as much.
    assert facts["composites"] == 0 and facts["external"] is False
    assert facts["err"] < 1e-4
    pack_spec = tmp_path / "pack.json"
    pack_spec.write_text(
        json.dumps(
            {
                "base": str(source),
                "text": cut["path"],
                "vision": None,
                "out": str(tmp_path / "p.litertlm"),
                "answer": str(tmp_path / "pack.out"),
            }
        )
    )
    packed = _run(npu_intel._PACK_SCRIPT, str(pack_spec), cwd=tmp_path)
    assert packed.returncode == 0, packed.stderr
    answer = json.loads((tmp_path / "pack.out").read_text())
    assert answer["ok"] and answer["sections"] == 5
