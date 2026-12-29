"""The parts script's vision attention (`onnx_own_layout.multi_head_attention`) in the real
`envs.ONNX_EXPORT`, on small random SigLIP and InternViT towers; skipped unless asked.
`test_onnx_own_layout.py` runs the parent's side against fakes. This one provisions the
environment (which needs the network the first time), fetches no checkpoint, and exports each
tower with eager attention and with the parts script's, then runs both graphs on onnxruntime's
CPU provider at picture counts neither was exported on:

    LITETUNE_ONNX_EXPORT_REAL=1 pytest tests/test_onnx_vision_attention_real.py
"""

from __future__ import annotations

import json
import os

import pytest

from litetune import envs
from litetune.onnx_own_layout import PARTS_SOURCE

# Run in the environment after the parts script's own source: its `multi_head_attention`,
# `MHA_IMPLEMENTATION` and `attention_held`, as `vision_parts` calls them.
DRIVER = r"""

def tower(family):
    import torch

    torch.manual_seed(0)
    if family == "siglip":
        from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer

        cfg = SmolVLMVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                  num_attention_heads=4, image_size=64, patch_size=16)
        cfg._attn_implementation = "eager"
        model = SmolVLMVisionTransformer(cfg).eval()

        # As smolvlm2_parts' wrapper calls the tower: its encoder, with no mask.
        def run(x):
            e = model.embeddings.patch_embedding(x).flatten(2).transpose(1, 2)
            e = e + model.embeddings.position_embedding(torch.arange(e.shape[1]))[None]
            return model.post_layernorm(model.encoder(inputs_embeds=e).last_hidden_state)
    else:
        from transformers.models.internvl.configuration_internvl import InternVLVisionConfig
        from transformers.models.internvl.modeling_internvl import InternVLVisionModel

        cfg = InternVLVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, image_size=[64, 64],
                                   patch_size=[16, 16], use_qk_norm=True)
        cfg._attn_implementation = "eager"
        model = InternVLVisionModel(cfg).eval()

        def run(x):
            return model(pixel_values=x).last_hidden_state
    return cfg, run


def check(family, out):
    import numpy as np
    import onnx
    import onnxruntime
    import torch

    cfg, run = tower(family)
    example = torch.rand(2, 3, 64, 64) * 2 - 1
    answer = {}
    for impl in ("eager", MHA_IMPLEMENTATION):
        table = multi_head_attention() if impl == MHA_IMPLEMENTATION else None
        cfg._attn_implementation = impl

        class Wrapper(torch.nn.Module):
            def forward(self, x):
                return run(x)

        path = os.path.join(out, "%s-%s.onnx" % (family, impl))
        torch.onnx.export(Wrapper(), (example,), path, input_names=["x"],
                          dynamic_shapes=({0: torch.export.Dim("n", max=64)},), dynamo=True,
                          opset_version=21, external_data=False,
                          custom_translation_table=table)
        graph = onnx.load(path)
        try:
            nodes = attention_held(graph)
        except ValueError as exc:
            nodes = str(exc)
        axis = graph.graph.input[0].type.tensor_type.shape.dim[0]
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        gaps = {}
        for n in (3, 5):
            x = torch.rand(n, 3, 64, 64) * 2 - 1
            cfg._attn_implementation = "eager"
            with torch.no_grad():
                reference = run(x).numpy()
            got = session.run(None, {"x": x.numpy()})[0]
            gaps[n] = float(np.abs(got - reference).max() / np.abs(reference).max())
        answer[impl] = {"nodes": nodes, "axis": axis.dim_param, "gaps": gaps}
    return answer


if __name__ == "__main__":
    out = sys.argv[1]
    print(json.dumps({family: check(family, out) for family in ("siglip", "internvit")}))
"""


@pytest.mark.skipif(
    not os.environ.get("LITETUNE_ONNX_EXPORT_REAL"),
    reason="LITETUNE_ONNX_EXPORT_REAL is not set; this provisions onnx-export",
)
def test_the_vision_attention_is_multi_head_attention_and_holds_to_eager(tmp_path):
    envs.ONNX_EXPORT.provision()
    script = tmp_path / "attention.py"
    script.write_text(PARTS_SOURCE.split('\nif __name__ == "__main__":')[0] + DRIVER, "utf-8")
    proc = envs.ONNX_EXPORT.run(["python", str(script), str(tmp_path)], timeout=1800)
    assert proc.returncode == 0, proc.stderr[-4000:]
    answer = json.loads(proc.stdout.strip().splitlines()[-1])
    for family, two in answer.items():
        eager, fused = two["eager"], two["litetune_mha"]
        # Eager, torch.onnx writes a Softmax a layer, which `attention_held` refuses.
        assert "Softmax" in str(eager["nodes"]), (family, eager)
        # Switched, a MultiHeadAttention a layer, and the picture axis stays the run's.
        assert fused["nodes"] == 2, (family, fused)
        assert fused["axis"] and eager["axis"], (family, two)
        for n, gap in fused["gaps"].items():
            assert gap <= 1e-4, (family, n, gap)
