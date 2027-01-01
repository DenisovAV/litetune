"""Script source shared by the scripts that run an ONNX graph on onnxruntime's GPU providers:
the WebGPU plugin provider's devices (onnxruntime-ep-webgpu, registered at run time), and which
provider ran each kernel, read from onnxruntime's profile. `embedding_verify`'s ONNX engine and
`vla_pi05_verify`'s candidate each include `ORT_GPU_SOURCE`."""

from __future__ import annotations

from typing import Final

ORT_GPU_SOURCE: Final = r'''

def webgpu_devices(ort):
    """The WebGPU plugin provider's devices, its library registered once per process:
    onnxruntime refuses a library registered already."""
    import onnxruntime_ep_webgpu

    name = onnxruntime_ep_webgpu.get_ep_name()
    if not any(d.ep_name == name for d in ort.get_ep_devices()):
        ort.register_execution_provider_library(name, onnxruntime_ep_webgpu.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == name]
    if not devices:
        raise RuntimeError(f"onnxruntime lists no device for {name}")
    return devices


def placement_of(events):
    """Per provider, the operators onnxruntime's profiler saw it run, counted: its "Node" events
    whose name ends in "_kernel_time", by their `provider` and `op_name`."""
    by = {}
    for event in events:
        args = event.get("args") or {}
        if event.get("cat") != "Node" or not str(event.get("name", "")).endswith("_kernel_time"):
            continue
        ops = by.setdefault(str(args.get("provider")), {})
        op = str(args.get("op_name"))
        ops[op] = ops.get(op, 0) + 1
    return {k: dict(sorted(v.items())) for k, v in sorted(by.items())}

'''

__all__ = ["ORT_GPU_SOURCE"]
