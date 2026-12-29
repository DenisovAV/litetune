"""`ORT_GPU_SOURCE`'s WebGPU device lookup, run against a fake onnxruntime and plugin."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from litetune.ort_gpu import ORT_GPU_SOURCE

WEBGPU = "WebGpuExecutionProvider"


def _space(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    plugin = types.ModuleType("onnxruntime_ep_webgpu")
    plugin.get_ep_name = lambda: WEBGPU  # type: ignore[attr-defined]
    plugin.get_library_path = lambda: "lib.dylib"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    space: dict[str, Any] = {"__name__": "not_main"}
    exec(ORT_GPU_SOURCE, space)
    return space


def _ort(listed: list[Any], added: list[Any]) -> types.SimpleNamespace:
    """A fake onnxruntime listing `listed`, and `added` too once the library is registered."""
    devices = list(listed)

    def register(name: str, path: str) -> None:
        devices.extend(added)

    return types.SimpleNamespace(
        get_ep_devices=lambda: list(devices), register_execution_provider_library=register
    )


def test_only_the_webgpu_providers_devices_are_returned(monkeypatch):
    cpu = types.SimpleNamespace(ep_name="CPUExecutionProvider")
    gpu = types.SimpleNamespace(ep_name=WEBGPU)
    space = _space(monkeypatch)
    assert space["webgpu_devices"](_ort([cpu], [gpu])) == [gpu]


def test_a_webgpu_provider_without_a_device_is_an_error_not_an_empty_list(monkeypatch):
    cpu = types.SimpleNamespace(ep_name="CPUExecutionProvider")
    space = _space(monkeypatch)
    with pytest.raises(RuntimeError, match=f"no device for {WEBGPU}"):
        space["webgpu_devices"](_ort([cpu], []))


def test_placement_counts_node_kernels_alone(monkeypatch):
    space = _space(monkeypatch)

    def event(cat: str, name: str, op: str) -> dict[str, Any]:
        return {"cat": cat, "name": name, "args": {"op_name": op, "provider": WEBGPU}}

    events = [
        event("Node", "a_kernel_time", "MatMul"),
        event("Node", "b_kernel_time", "MatMul"),
        event("Session", "c_kernel_time", "Add"),
        event("Node", "d_fence_before", "Shape"),
    ]
    assert space["placement_of"](events) == {WEBGPU: {"MatMul": 2}}
