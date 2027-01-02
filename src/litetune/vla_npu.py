"""`convert litertlm --npu QCS8275` for a VLA policy: SmolVLA's `sample_actions` compiled ahead of
time for the NPU of a Qualcomm robot board, in float16.

Two steps:

  1. `vla_litert`'s own export of the policy, recipe `fp32`, into a private folder: the graph,
     its interface and its parity against torch;
  2. a script in `envs.NPU_VLA` that changes three things in that graph, checks the changed graph
     against the unchanged one on the CPU, and compiles it with LiteRT's `apply_plugin_main` and
     the Qualcomm compiler plugin, which computes float32 graphs in float16 on this NPU.

The three changes, each one an arithmetic identity in float32 up to rounding:

- **Norms.** RMSNorm and LayerNorm square their input, and a square past 65504 is infinite in
  float16. `rsqrt(mean(x^2) + eps)` equals `s * rsqrt(mean((s*x)^2) + s^2*eps)`, so a norm whose
  squares pass `SQUARE_LIMIT` on the probe inputs reads `s*x`, `s` a power of two that brings the
  largest probe value to at most `sqrt(SQUARE_LIMIT)` = 128. float16 overflows at 256, so real
  inputs may be up to twice the probes'. On lerobot/smolvla_libero (2026-12-21) the seeded random
  probes and six LIBERO frames picked the same norms, and the frames' largest values were at most
  1.67 times the probes'.
- **Attention mask fill.** A constant past float16's range (-3.4e38) becomes `MASK_FILL`.
- **Square projections of a flattened sequence.** A FULLY_CONNECTED without a bias, from [n, d] to
  [n, d] after a RESHAPE, becomes the BATCH_MATMUL it is: Qualcomm's graph preparation failed on
  the action expert's key projections ("mismatched scale and bias dimensions: bias dim 320 scale
  dim 64", QAIRT 2.52).

What the compiled file must be, or nothing is published: one DISPATCH_OP holding the whole graph,
stamped for the SoC, its inputs and outputs those of the graph it was compiled from.

On an Arduino VENTUNO Q (QCS8275) on 2026-12-21, a file of lerobot/smolvla_libero with these three
changes, made by hand, ran whole on the NPU in 0.22 s per call (lora_project
measurements/2026-12-21-smolvla-boards).

float16 only: int4 weights with float activations stay on the CPU, and the int4 file with int16
activations that did run on that board was not faster. GR00T N1.7 and π0.5 are four graphs each
and are refused.

Linux x86-64, as every Qualcomm compile here (`embedding_npu.host_problem`); elsewhere, where a
local Docker runs, the export and rewrite run on this host and the compile in a Linux x86-64
container (`container`). The board needs
ai-edge-litert 2.4.1 with the QAIRT 2.52 runtime the file was compiled with.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from litetune import container, envs, vla_litert
from litetune.checks import Check, CheckSet, Outcome
from litetune.embedding_npu import STAMP_BYTES, host_problem
from litetune.events import EventStream
from litetune.exits import read_returncode
from litetune.onnx_convert import (
    FolderDigest,
    folder_digests,
    local_paths,
    rename_no_replace,
    shareable_name,
)
from litetune.owned import output_root
from litetune.vla_convert import resolve_policy
from litetune.vla_dataset import CONVERT_RECORD_NAME, DIRECTION, VlaError

logger = logging.getLogger(__name__)
_add = vla_litert._add

SCHEMA: Final = "litetune.convert.vla-npu/1"
STAGE: Final = "convert-litertlm-vla-npu"
# The SoCs whose NPU has run a SmolVLA graph with this module's changes, made by hand
# (a VENTUNO Q, 2026-12-21).
NPU_SOCS: Final[tuple[str, ...]] = ("QCS8275",)
PRECISION: Final = "fp16"
SOURCE_RECIPE: Final = "fp32"
MODEL_FILE: Final = vla_litert.MODEL_FILE
SCRIPT_NAME: Final = "vla_npu_compile.py"
# The largest square a norm may compute on the probes before it is rescaled, and the largest it
# computes after: a quarter of float16's range.
SQUARE_LIMIT: Final = 16384.0
MASK_FILL: Final = -3e4
PROBE_INPUTS: Final = 3
PROBE_SEED: Final = 0
# How far the changed graph's actions may be from the unchanged one's, both in float32 on the CPU:
# the changes are identities up to rounding. A fault in one of them is orders of magnitude above.
CHANGE_TOLERANCE: Final = 1e-3
# A bound, not a measurement: under emulation the compile took 20 minutes.
DEFAULT_TIMEOUT_S: Final = vla_litert.DEFAULT_TIMEOUT_S

REQUEST_CHECK: Final = "vla npu request"
ENV_CHECK: Final = "vla npu environment"
EXPORT_CHECK: Final = "vla npu float graph"
CHANGE_CHECK: Final = "vla npu float16 rewrite {soc}"
COMPILE_CHECK: Final = "vla npu compile {soc}"
PUBLISH_CHECK: Final = "vla npu publish {soc}"

NOT_RUN: Final = (
    "the compiled file has not run: litetune compiles it and does not run it on the board, and a "
    "CPU or a GPU cannot run it"
)
RANDOM_RANGES: Final = (
    "which norms are rescaled for float16, and by how much, was read on seeded random inputs, not "
    "on the robot's observations; an input whose values pass twice the largest probe value "
    "may overflow"
)
NEEDS: Final = (
    "the board needs ai-edge-litert 2.4.1 and the QAIRT 2.52 runtime libraries for its Hexagon "
    "(docs/formats.md)"
)


class VlaNpuError(VlaError):
    """The request cannot be run as given."""


def request_problem(
    socs: Sequence[str], recipes: Sequence[str], groot: bool, pi05: bool = False
) -> str | None:
    """Why `--npu` with these SoCs and recipes is refused for this policy, or None."""
    if not socs:
        return "--npu names no SoC"
    unknown = [s for s in socs if s not in NPU_SOCS]
    if unknown:
        return f"--npu {', '.join(unknown)}: a VLA policy is compiled for {', '.join(NPU_SOCS)}"
    if len(set(socs)) != len(socs):
        return f"--npu names a SoC twice: {', '.join(socs)}"
    if groot:
        return "--npu compiles a SmolVLA policy; this is a GR00T N1.7 one. Convert it without --npu"
    if pi05:
        return "--npu compiles a SmolVLA policy; this is a π0.5 one. Convert it without --npu"
    other = [r for r in recipes if r.strip() != PRECISION]
    if other:
        return (
            f"--recipe {', '.join(other)}: --npu compiles a VLA policy in {PRECISION}, which this "
            f"NPU computes in; leave --recipe out or give {PRECISION}"
        )
    return None


@dataclass(frozen=True)
class VlaNpuRequest:
    model: str
    output_dir: Path
    socs: tuple[str, ...]
    recipes: tuple[str, ...] = ()
    timeout_s: int = DEFAULT_TIMEOUT_S
    auto_provision: bool = True
    groot: bool = False
    pi05: bool = False
    env: envs.StageEnv = envs.NPU_VLA
    # Where this host cannot compile: the rewrites run here in `host_env`, the compile in `env`
    # in a Linux x86-64 container (`container.plan`, unless a plan is handed in).
    host_env: envs.StageEnv = envs.NPU_VLA_HOST
    compile_plan: container.Plan | None = None
    docker: container.Docker | None = None

    def __post_init__(self) -> None:
        problem = request_problem(self.socs, self.recipes, self.groot, self.pi05)
        if problem:
            raise VlaNpuError(problem)
        if self.timeout_s <= 0:
            raise VlaNpuError(f"--timeout-s must be positive, not {self.timeout_s}")
        object.__setattr__(self, "output_dir", output_root(self.output_dir))

    def dir_for(self, soc: str) -> Path:
        return self.output_dir / f"npu-{soc}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "output_dir": str(self.output_dir),
            "npu": list(self.socs),
            "precision": PRECISION,
            "timeout_s": self.timeout_s,
            "environment": {"name": self.env.name, "identity": self.env.identity},
        }


@dataclass
class VlaNpuResult:
    request: VlaNpuRequest
    checks: CheckSet = field(default_factory=lambda: CheckSet(name="convert:litertlm:vla-npu"))
    source: vla_litert.VlaLitertExportResult | None = None
    published: dict[str, Path] = field(default_factory=dict)
    files: dict[str, FolderDigest] = field(default_factory=dict)
    compiled: dict[str, dict[str, Any]] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=lambda: [NOT_RUN, RANDOM_RANGES, NEEDS])
    # Where the compile ran when this host could not: the container's plan.
    plan: container.Plan | None = None

    @property
    def outcome(self) -> Outcome:
        return self.checks.outcome

    def environment(self) -> dict[str, Any]:
        """The environments the folder was made in, and the container the compile ran in."""
        request = self.request
        if self.plan is None:
            return {"name": request.env.name, "identity": request.env.identity}
        return {
            "name": request.host_env.name,
            "identity": request.host_env.identity,
            "compile": {"name": request.env.name, "identity": self.plan.identity},
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "direction": DIRECTION,
            "format": vla_litert.FORMAT,
            "verified": False,
            "outcome": self.outcome.value,
            "request": self.request.as_dict(),
            "checks": self.checks.as_dict(),
            "environment": self.environment(),
            "container": self.plan.record() if self.plan is not None else None,
            "float_export": self.source.as_dict() if self.source is not None else None,
            "npu": {
                soc: {
                    **got,
                    "folder": str(self.published[soc]) if soc in self.published else None,
                    "shipped_bytes": self.files[soc].total_bytes if soc in self.files else None,
                }
                for soc, got in self.compiled.items()
            },
            "limitations": list(self.limitations),
            "seconds": dict(self.seconds),
        }


def run_vla_npu(
    request: VlaNpuRequest,
    events: EventStream | None = None,
    host: tuple[str, str] | None = None,
) -> VlaNpuResult:
    """Export, rewrite, compile and publish one folder per SoC. Every failure is a check in the
    result. The host and the compiler's environment are checked before the export, which is the
    longer half."""
    events = events or EventStream(echo_json=False)
    events.stage_started(STAGE, model=request.model, npu=list(request.socs))
    result = VlaNpuResult(request=request)

    def stop(check: Check) -> VlaNpuResult:
        _add(result.checks, events, check)
        events.stage_finished(result.outcome.value)
        return result

    problem = host_problem(*host) if host is not None else host_problem()
    if problem:
        planned = request.compile_plan or container.plan(
            request.env, arch="amd64", nopi=True, docker=request.docker
        )
        if isinstance(planned, str):
            return stop(
                Check.unchecked(
                    REQUEST_CHECK,
                    f"{problem}. On a Mac where a local Docker runs, litetune compiles in a "
                    f"Linux x86-64 container instead; here {planned}",
                )
            )
        result.plan = planned
        planned.build = request.auto_provision
    # Before the environment, whose first use downloads the SDK; the export asks again.
    _, refused = resolve_policy(Path(request.model), vla_litert.COMMAND, vla_litert.RESERVED)
    if refused:
        return stop(Check.unchecked(REQUEST_CHECK, refused))
    for soc in request.socs:
        target = request.dir_for(soc)
        if target.exists() or target.is_symlink():
            return stop(
                Check.unchecked(
                    REQUEST_CHECK,
                    f"{target} already exists; nothing is written over it. Use another "
                    "--output-dir",
                )
            )
    _add(
        result.checks,
        events,
        Check.passed(
            REQUEST_CHECK, f"{shareable_name(request.model)} for {', '.join(request.socs)}"
        ),
    )
    env = request.env if result.plan is None else request.host_env
    try:
        if request.auto_provision:
            env.provision(events=events)
    except Exception as exc:  # noqa: BLE001 -- a provisioning failure is a check, not a crash
        logger.exception("provisioning %s failed", env.name)
        return stop(Check.unchecked(ENV_CHECK, f"{env.name}: {type(exc).__name__}: {exc}"))
    if not env.ready:
        return stop(Check.unchecked(ENV_CHECK, f"environment {env.name!r} {env.unready_detail}"))
    if result.plan is not None:
        # Before the export, the longer half: the compile's container, its environment and
        # whether it needs the PI-mutex workaround.
        plan = result.plan
        try:
            plan.provision(events=events)
            plan.gate_pi_mutexes()
        except container.ContainerError as exc:
            return stop(Check.unchecked(ENV_CHECK, str(exc)))
        events.note(
            f"the compile runs in {request.env.name} in a {plan.platform} container"
            + (" under emulation, slower than on a Linux x86-64 machine" if plan.emulated else "")
            + (f"; workaround {', '.join(plan.workarounds)}" if plan.workarounds else "")
        )
        _add(
            result.checks,
            events,
            Check.passed(
                ENV_CHECK,
                f"{env.name} ({env.identity}) ready here; {request.env.name} ({plan.identity}) "
                f"ready in {plan.image} ({plan.platform}"
                + (", emulated)" if plan.emulated else ")"),
            ),
        )
    else:
        _add(result.checks, events, Check.passed(ENV_CHECK, f"{env.name} ({env.identity}) ready"))

    staging = request.output_dir / f".vla-npu.partial-{os.getpid()}"
    try:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        staging.mkdir()
    except OSError as exc:
        return stop(Check.unchecked(REQUEST_CHECK, f"the output folder could not be used: {exc}"))
    if result.plan is not None:
        # Before the export: the compile writes here from its container.
        try:
            result.plan.mounts([], [os.path.abspath(staging)])
        except container.ContainerError as exc:
            with contextlib.suppress(OSError):
                staging.rmdir()
            return stop(Check.unchecked(REQUEST_CHECK, str(exc)))
    try:
        started = time.monotonic()
        exported = vla_litert.run_vla_litert_export(
            vla_litert.VlaLitertExportRequest(
                model=request.model,
                output_dir=staging / "float",
                recipes=(SOURCE_RECIPE,),
                timeout_s=request.timeout_s,
                auto_provision=request.auto_provision,
            ),
            events=events,
        )
        result.source = exported
        events.resume_stage(STAGE)  # the export's own stage_finished cleared it
        result.seconds["float_export"] = round(time.monotonic() - started, 3)
        folder = exported.exports[0].folder if exported.exports else None
        if folder is None or exported.outcome is not Outcome.PASSED:
            said = [
                f"{c.name}: {c.detail}"
                for c in (
                    *exported.checks.checks,
                    *(c for e in exported.exports for c in e.checks.checks),
                )
                if c.outcome is not Outcome.PASSED
            ]
            detail = "; ".join(said) or "it was not published"
            failed = exported.outcome is Outcome.FAILED
            return stop(
                (Check.failed if failed else Check.unchecked)(
                    EXPORT_CHECK, f"the float graph did not export: {detail}"
                )
            )
        _add(
            result.checks,
            events,
            Check.passed(EXPORT_CHECK, "exported in float32, parity as in float_export"),
        )
        for soc in request.socs:
            _one(request, result, soc, folder, staging, events)
        # The float graph goes with the staging folder; its checks and parity stay.
        exported.exports[0].folder = None
    except Exception as exc:  # noqa: BLE001 -- a fault here is reported with what was done
        logger.exception("the NPU convert stopped")
        _add(
            result.checks,
            events,
            Check.unchecked(EXPORT_CHECK, f"{type(exc).__name__}: {exc}; nothing more was done"),
        )
    finally:
        try:
            shutil.rmtree(staging)
        except OSError as exc:
            logger.exception("the staging folder %s was not removed", staging)
            result.limitations.append(f"the staging folder {staging} was not removed: {exc}")
    events.stage_finished(result.outcome.value)
    return result


# What the folder's record keeps of the float graph's, under `float_export`.
SOURCE_FACTS: Final = (
    "parity",
    "dtype_audit",
    "files",
    "limitations",
    "request",
    "seconds",
    "environment",
    "exporter",
)
# What a successful answer must carry.
ANSWER_KEYS: Final = ("model", "changes", "change_parity", "partitions", "stamp", "compiler")


def _one(
    request: VlaNpuRequest,
    result: VlaNpuResult,
    soc: str,
    source: Path,
    staging: Path,
    events: EventStream,
) -> None:
    """Rewrite, compile and publish for one SoC; every outcome is a check on `result`."""
    # Absolute: a container starts in its own working folder, where a relative --output-dir
    # names nothing.
    work = Path(os.path.abspath(staging / soc))
    source = Path(os.path.abspath(source))
    work.mkdir()
    script, spec, answer = work / SCRIPT_NAME, work / "spec.json", work / "answer.json"
    script.write_text(COMPILE_SCRIPT, encoding="utf-8")
    record = json.loads((source / CONVERT_RECORD_NAME).read_text(encoding="utf-8"))
    base = {
        "model": str(source / MODEL_FILE),
        "out": str(work / MODEL_FILE),
        "work": str(work),
        "soc": soc,
        "interface": record["interface"],
        "square_limit": SQUARE_LIMIT,
        "mask_fill": MASK_FILL,
        "probe_inputs": PROBE_INPUTS,
        "seed": PROBE_SEED,
        "tolerance": CHANGE_TOLERANCE,
        # The compile half's CPUs are docker's machine's where it runs in a container.
        "threads": (result.plan.runtime.cpus if result.plan else os.cpu_count()) or 1,
        "stamp_bytes": STAMP_BYTES,
        "system_requirements": list(request.env.system_requirements_on("linux")),
        "answer": str(answer),
    }
    name = COMPILE_CHECK.format(soc=soc)
    plan = result.plan
    # One process here, or the two halves: the rewrites here, the compile in the container.
    phases = ("all",) if plan is None else ("prepare", "compile")
    got: dict[str, Any] = {}
    for phase in phases:
        spec.write_text(
            json.dumps({**base, "phase": phase, **({"graph": got["graph"]} if got else {})}),
            encoding="utf-8",
        )
        answer.unlink(missing_ok=True)
        where = request.env.name if phase != "prepare" else request.host_env.name
        events.note(f"compiling the policy for {soc} in {where} ({phase})", soc=soc)
        started = time.monotonic()
        argv = ["python", str(script), str(spec)]
        try:
            if plan is None:
                proc = request.env.run(argv, timeout=request.timeout_s)
            elif phase == "prepare":
                proc = request.host_env.run(argv, timeout=request.timeout_s)
            else:
                try:
                    proc = plan.entry(
                        ["run", request.env.name, "--", *argv],
                        request.timeout_s,
                        writes=[work],
                        variables={"LITETUNE_PRELOAD": plan.preload} if plan.preload else None,
                    )
                except container.ContainerError as exc:
                    # `answer` was removed above: there again, the step ran.
                    proc = container.ran_if_reported(exc, answer)
        except subprocess.TimeoutExpired:
            _add(
                result.checks,
                events,
                Check.unchecked(name, f"no result within {request.timeout_s}s"),
            )
            return
        except container.ContainerError as exc:
            _add(result.checks, events, Check.unchecked(name, str(exc)))
            return
        except OSError as exc:
            _add(result.checks, events, Check.unchecked(name, f"could not be started: {exc}"))
            return
        key = "compile" if phase != "prepare" else "prepare"
        result.seconds[f"{key}_{soc}"] = round(time.monotonic() - started, 3)
        said = (proc.stderr or "").strip()[-600:] or "no stderr"
        try:
            with container.open_plain(answer) as handle:
                answered = json.loads(handle.read())
        except (OSError, ValueError):
            answered = None
        if not isinstance(answered, dict):
            reading = read_returncode(proc.returncode)
            _add(
                result.checks,
                events,
                Check.unchecked(name, f"{reading.describe('the script')} ({phase}): {said}"),
            )
            return
        if answered.get("ok") is not True:
            # `run` and `script` are faults of the run; any other cause is about the graph.
            cause, reason = str(answered.get("cause", "run")), str(answered.get("reason", answered))
            where = CHANGE_CHECK.format(soc=soc) if cause == "rewrite" else name
            verdict = Check.unchecked if cause in ("run", "script") else Check.failed
            _add(result.checks, events, verdict(where, reason))
            return
        if proc.returncode != 0:
            break
        got.update(answered)
    got.pop("phase", None)
    got.pop("graph", None)
    if plan is not None:
        # What the compile itself had to work round in the container (`GPU_WORKAROUND`).
        plan.workarounds.extend(w for w in got.get("workarounds", ()) if w not in plan.workarounds)
    missing = [k for k in ANSWER_KEYS if k not in got]
    # A regular file of its own (`is_plain_file`): the container wrote this folder.
    if proc.returncode != 0 or missing or not container.is_plain_file(work / MODEL_FILE):
        _add(
            result.checks,
            events,
            Check.unchecked(
                name,
                f"the script answered ok and exited {proc.returncode}, "
                f"without {', '.join(missing) or 'its file'}: {said}",
            ),
        )
        return
    changes = got["changes"]
    _add(
        result.checks,
        events,
        Check.passed(
            CHANGE_CHECK.format(soc=soc),
            f"{changes['norms_rescaled']} of {changes['norms']} norms rescaled, "
            f"{changes['fills']} mask fill(s), {changes['projections']} projection(s); actions "
            f"within {got['change_parity']['max_abs']:.3g} of the unchanged graph on the CPU",
        ),
    )
    _add(
        result.checks,
        events,
        Check.passed(name, f"the whole graph in one DISPATCH_OP, in {got['compile_s']:.0f}s"),
    )
    result.compiled[soc] = {k: v for k, v in got.items() if k not in ("ok", "model")}
    try:
        _publish(request, result, soc, source, work / MODEL_FILE, record, staging, events)
    except Exception as exc:  # noqa: BLE001 -- a full disk is the publish's, not the export's
        logger.exception("publishing for %s failed", soc)
        detail = f"{type(exc).__name__}: {exc}"
        _add(result.checks, events, Check.unchecked(PUBLISH_CHECK.format(soc=soc), detail))


def _publish(
    request: VlaNpuRequest,
    result: VlaNpuResult,
    soc: str,
    source: Path,
    model: Path,
    record: Mapping[str, Any],
    staging: Path,
    events: EventStream,
) -> None:
    """The folder: the float export's processor files, the compiled graph and its record."""
    name = PUBLISH_CHECK.format(soc=soc)
    out = staging / f"npu-{soc}"
    out.mkdir()
    for path in sorted(source.iterdir()):
        if path.name not in (MODEL_FILE, CONVERT_RECORD_NAME):
            shutil.copyfile(path, out / path.name)
    model.replace(out / MODEL_FILE)
    needles = local_paths(request.model, staging, request.output_dir)
    files, leaks = folder_digests(out, needles)
    if leaks:
        _add(
            result.checks,
            events,
            Check.failed(name, f"{', '.join(sorted(leaks))} name a local path"),
        )
        return
    # What describes the float graph, which is not here, is kept under its name.
    apart = (*SOURCE_FACTS, "shipped_bytes", "checks", "checks_note")
    report = {
        **{k: v for k, v in record.items() if k not in apart},
        "schema": SCHEMA,
        "recipe": PRECISION,
        "recipe_name": f"{PRECISION}-npu",
        "recipe_source": "litetune",
        "recipe_rules": None,
        "verified": False,
        "outcome": result.outcome.value,
        "checks": vla_litert._no_local([c.as_dict() for c in result.checks.checks], needles),
        "npu": {"soc": soc, "precision": PRECISION, **result.compiled[soc]},
        "float_export": {k: record.get(k) for k in SOURCE_FACTS},
        "environment": result.environment(),
        **({"container": result.plan.record()} if result.plan is not None else {}),
        "request": {
            "model": shareable_name(request.model),
            "npu": list(request.socs),
            "timeout_s": request.timeout_s,
        },
        "seconds": dict(result.seconds),
        "files": files.as_dict(),
        "shipped_bytes": files.total_bytes,
        "limitations": [NOT_RUN, RANDOM_RANGES, NEEDS],
    }
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    if any(n in text.encode("utf-8") for n in needles):
        _add(result.checks, events, Check.unchecked(name, "the report would name a local path"))
        return
    (out / CONVERT_RECORD_NAME).write_text(text, encoding="utf-8")
    target = request.dir_for(soc)
    try:
        rename_no_replace(out, target)
    except OSError as exc:
        _add(result.checks, events, Check.unchecked(name, f"{target} was not published: {exc}"))
        return
    result.published[soc], result.files[soc] = target, files
    events.artifact(str(target), name=f"litert vla npu {soc}", verified=False)
    _add(
        result.checks,
        events,
        Check.passed(name, f"{target} ({files.total_bytes:,} bytes in {len(files)} files)"),
    )


def summarise(result: VlaNpuResult) -> list[str]:
    lines = [
        f"outcome: {result.outcome.value}",
        f"  {result.request.model}: SmolVLA in {PRECISION} for the "
        f"{', '.join(result.request.socs)} NPU",
    ]
    for soc, folder in result.published.items():
        lines.append(f"  {soc}: {result.files[soc].total_bytes:,} bytes — {folder}")
    for check in result.checks.checks:
        if check.outcome is not Outcome.PASSED:
            lines.append(f"  {check.outcome.value}: {check.name} — {check.detail}")
        elif check.name.startswith("vla npu float16"):
            lines.append(f"  {check.name}: {check.detail}")
    if result.published:
        lines.extend(f"  note: {text}" for text in result.limitations)
    return lines


# Runs inside envs.NPU_VLA. tests/test_vla_npu.py runs its graph rewrites on small graphs and
# `check_compiled`, without ai-edge-litert.
COMPILE_SCRIPT: Final = r'''
"""Rewrite a SmolVLA float32 graph for float16 and compile it for one Qualcomm SoC.

Reads JSON (`vla_npu._one`) from argv[1]; writes {"ok": true, ...} or {"ok": false, "cause",
"reason"} to spec["answer"] and exits 0 or 3.
"""
import collections
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback

STATS = re.compile(r"Partitioned subgraph<(\d+)>, selected (\d+) ops, from a total of (\d+) ops. "
                   r"resulted in (\d+) partitions.")
SIGNATURE = "serving_default"
FLOAT16_MAX = 65504.0
FLATBUFFER_MAX = 2 ** 31 - 2 ** 26  # flatbuffers stops at 2 GiB; the rest is for what is added
FLOAT16_SMALL = 2.0 ** -20  # 16 times float16's smallest number above 0
# apply_plugin_main tries to load LiteRT's GPU accelerators by name from LD_LIBRARY_PATH, and
# ai-edge-litert 2.4.1's Linux WebGPU one dies with SIGILL as it loads under qemu-x86_64 7.0
# (2026-12-28, in litetune's container on a Mac). The compile does not use a GPU.
GPU_LIBRARY = "libLiteRtWebGpuAccelerator.so"
GPU_WORKAROUND = "gpu-accelerator-hidden"
WORKAROUNDS = []


class Refused(Exception):
    def __init__(self, cause, reason):
        super().__init__(reason)
        self.cause = cause


# -- the flatbuffer ------------------------------------------------------------------------------

def load(path):
    """The model as an object tree, weights stored after the flatbuffer brought into buffers."""
    import numpy as np
    from ai_edge_litert import schema_py_generated as s
    raw = np.fromfile(path, np.uint8)
    m = s.ModelT.InitFromPackedBuf(bytearray(raw), 0)
    for b in m.buffers:
        if b.offset and b.offset > 1:
            b.data, b.offset, b.size = raw[b.offset:b.offset + b.size], 0, 0
    return m


def save(m, path):
    import flatbuffers
    b = flatbuffers.Builder(1 << 20)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    with open(path, "wb") as f:
        f.write(b.Output())


class Graph:
    """The one subgraph of a model, with the lookups the rewrites need."""

    def __init__(self, m):
        from ai_edge_litert import schema_py_generated as s
        if len(m.subgraphs) != 1:
            raise Refused("rewrite", f"the float graph has {len(m.subgraphs)} subgraphs, not one")
        self.s, self.m, self.g = s, m, m.subgraphs[0]
        self.kinds = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in m.operatorCodes]
        self.producer = {int(t): i for i, o in enumerate(self.g.operators) for t in o.outputs}
        self.readers = collections.Counter(int(t) for o in self.g.operators for t in o.inputs)

    def kind(self, i):
        return self.kinds[self.g.operators[i].opcodeIndex]

    def shape(self, t):
        shape = self.g.tensors[t].shape
        return [] if shape is None else [int(x) for x in shape]

    def code(self, builtin):
        if builtin not in self.kinds:
            c = self.s.OperatorCodeT()
            c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), 1
            self.m.operatorCodes.append(c)
            self.kinds.append(builtin)
        return self.kinds.index(builtin)

    def constant(self, t):
        """A small float32 constant's values, or None."""
        import numpy as np
        tensor = self.g.tensors[t]
        data = self.m.buffers[tensor.buffer].data
        if tensor.type != self.s.TensorType.FLOAT32 or data is None or not len(data):
            return None
        return np.frombuffer(np.asarray(data, np.uint8).tobytes(), np.float32)

    def buffer(self, values):
        import numpy as np
        b = self.s.BufferT()
        b.data = np.frombuffer(np.asarray(values, np.float32).tobytes(), np.uint8).copy()
        self.m.buffers.append(b)
        return len(self.m.buffers) - 1

    def tensor(self, name, shape, values=None):
        import numpy as np
        t = self.s.TensorT()
        t.name, t.type, t.hasRank = name.encode(), self.s.TensorType.FLOAT32, True
        t.shape = np.array(shape, np.int32)
        t.buffer = 0 if values is None else self.buffer(values)
        self.g.tensors.append(t)
        return len(self.g.tensors) - 1

    def times(self, x, factor, out, name):
        import numpy as np
        o = self.s.OperatorT()
        o.opcodeIndex = self.code(self.s.BuiltinOperator.MUL)
        o.inputs = np.array([x, self.tensor(name, [], factor)], np.int32)
        o.outputs = np.array([out], np.int32)
        o.builtinOptionsType = self.s.BuiltinOptions.MulOptions
        o.builtinOptions = self.s.MulOptionsT()
        return o


# -- the rewrites --------------------------------------------------------------------------------

def find_norms(graph):
    """Every rsqrt(mean(square) + eps): the ops that make it, by index. One of another form is
    refused, since its squares would go unchecked."""
    B, ops, found = graph.s.BuiltinOperator, graph.g.operators, []

    def behind(t):
        i = graph.producer.get(int(t))
        while i is not None and graph.kind(i) == B.RESHAPE:
            i = graph.producer.get(int(ops[i].inputs[0]))
        return i

    def root(t):
        """The tensor `t` is a reshape of: x * x may read x once as [50, 720], once as given."""
        i = graph.producer.get(int(t))
        while i is not None and graph.kind(i) == B.RESHAPE:
            t = ops[i].inputs[0]
            i = graph.producer.get(int(t))
        return int(t)

    for r in range(len(ops)):
        if graph.kind(r) != B.RSQRT:
            continue
        add = behind(ops[r].inputs[0])
        mean = behind(ops[add].inputs[0]) if add is not None and graph.kind(add) == B.ADD else None
        square = (behind(ops[mean].inputs[0])
                  if mean is not None and graph.kind(mean) in (B.MEAN, B.SUM) else None)
        kind = graph.kind(square) if square is not None else None
        own = kind == B.MUL and len({root(t) for t in ops[square].inputs}) == 1
        if not (own or kind == B.SQUARED_DIFFERENCE):
            raise Refused("rewrite", f"op {r} is a reciprocal square root of a form this rewrite "
                                     "does not know (not mean(x*x) + eps)")
        if any(graph.readers[int(ops[i].outputs[0])] != 1 for i in (square, mean, add)):
            raise Refused("rewrite", f"the norm at op {r} shares a step with another op")
        eps = graph.constant(int(ops[add].inputs[1]))
        if eps is None or eps.size != 1:
            raise Refused("rewrite", f"the norm at op {r} adds no scalar epsilon")
        found.append({"rsqrt": r, "add": add, "square": square, "eps": float(eps[0]),
                      "sum": int(ops[add].outputs[0]),
                      "tensors": [int(ops[i].outputs[0]) for i in (square, mean)]})
    return found


def scale_for(square_max, limit):
    """The power of two that brings a norm's largest square to at most `limit`; 1.0 for one
    already there."""
    if square_max <= limit:
        return 1.0
    return 2.0 ** -math.ceil(math.log2(math.sqrt(square_max) / math.sqrt(limit)))


def rescale_norms(graph, norms, maxima, limit):
    """rsqrt(mean(x^2)+eps) as s*rsqrt(mean((s*x)^2)+s^2*eps) where the square, or a sum of them,
    passes `limit`. s^2*eps may be 0 in float16: `rewrite` checks that no row needs it."""
    import numpy as np
    ops, before, after, scales = graph.g.operators, {}, {}, []
    for n, largest in zip(norms, maxima, strict=True):
        s = scale_for(largest, limit)
        if s == 1.0:
            continue
        scales.append(s)
        q, r = ops[n["square"]], ops[n["rsqrt"]]
        scaled = {}
        for x in dict.fromkeys(int(t) for t in q.inputs):
            scaled[x] = graph.tensor(f"fp16_in_{n['square']}_{x}", graph.shape(x))
            before.setdefault(n["square"], []).append(
                graph.times(x, s, scaled[x], f"fp16_s_{n['square']}_{x}"))
        q.inputs = np.array([scaled[int(t)] for t in q.inputs], np.int32)
        add = ops[n["add"]]
        eps = graph.tensor(f"fp16_eps_{n['add']}", [], n["eps"] * s * s)
        add.inputs = np.array([add.inputs[0], eps], np.int32)
        out = int(r.outputs[0])
        inner = graph.tensor(f"fp16_rsqrt_{n['rsqrt']}", graph.shape(out))
        r.outputs = np.array([inner], np.int32)
        after[n["rsqrt"]] = graph.times(inner, s, out, f"fp16_back_{n['rsqrt']}")
    graph.g.operators = [x for i, o in enumerate(ops)
                         for x in (*before.get(i, ()), o, *((after[i],) if i in after else ()))]
    return scales


def clip_fills(graph, fill):
    """The attention masks' fills, float32's lowest number and -inf, clipped to +-|fill|. Any other
    constant past float16's range is refused."""
    import numpy as np
    done = {}
    for t, tensor in enumerate(graph.g.tensors):
        values = graph.constant(t)
        if values is None or np.abs(values).max() <= FLOAT16_MAX:
            continue
        if values.size != 1 or not values[0] <= np.finfo(np.float32).min:
            raise Refused("rewrite", f"a constant of {values.size} values passes float16's range: "
                                     "it is no mask fill")
        if tensor.buffer not in done:
            done[tensor.buffer] = graph.buffer(np.clip(values, -abs(fill), abs(fill)))
        tensor.buffer = done[tensor.buffer]
    return len(done)


def square_projections(graph):
    """FULLY_CONNECTED [n, d] -> [n, d] after a RESHAPE, no bias, as BATCH_MATMUL with the weight
    transposed."""
    import numpy as np
    s, B, count = graph.s, graph.s.BuiltinOperator, 0
    producer = {int(t): o for o in graph.g.operators for t in o.outputs}
    kind = lambda o: graph.kinds[o.opcodeIndex]  # noqa: E731
    for o in graph.g.operators:
        if kind(o) != B.FULLY_CONNECTED:
            continue
        x, w, out = int(o.inputs[0]), int(o.inputs[1]), int(o.outputs[0])
        source, shape = producer.get(x), graph.shape(x)
        if (source is None or kind(source) != B.RESHAPE or len(shape) != 2 or shape[0] < 2
                or graph.shape(out) != shape or graph.shape(w) != [shape[1], shape[1]]
                or any(int(t) >= 0 for t in o.inputs[2:]) or graph.constant(w) is None
                or o.builtinOptions.fusedActivationFunction):
            continue
        o.opcodeIndex, o.inputs = graph.code(B.BATCH_MATMUL), np.array([x, w], np.int32)
        o.builtinOptions = s.BatchMatMulOptionsT()
        o.builtinOptions.adjX, o.builtinOptions.adjY = False, True
        o.builtinOptionsType = s.BuiltinOptions.BatchMatMulOptions
        count += 1
    return count


# -- running it on the CPU -----------------------------------------------------------------------

def draw(np, interface, seed, count):
    """Seeded inputs as `vla_litert`'s parity draws them; the first fills the language width."""
    rng, out = np.random.default_rng(seed), []
    for k in range(count):
        feeds = {}
        for entry in interface["inputs"]:
            role, shape = entry["role"], entry["shape"]
            if role == "lang_tokens":
                n = shape[-1] if k == 0 else int(rng.integers(1, shape[-1] + 1))
        for entry in interface["inputs"]:
            role, shape = entry["role"], entry["shape"]
            if role.startswith("image") and role != "image_mask":
                v = rng.uniform(-1, 1, shape)
            elif role == "image_mask":
                v = np.ones(shape)
            elif role == "lang_tokens":
                v = rng.integers(0, 1000, shape)
            elif role == "lang_mask":
                v = np.broadcast_to(np.arange(shape[-1]) < n, shape)
            else:
                v = rng.standard_normal(shape)
            feeds[entry["name"]] = v.astype(entry["dtype"])
        out.append(feeds)
    return out


def run(path, inputs, threads, watch=None):
    """The graph's output on each input; with `watch` (tensor indices), each one's largest value
    and smallest over the inputs, read with every tensor kept."""
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    options = {} if watch is None else {
        "experimental_preserve_all_tensors": True,
        "experimental_op_resolver_type": OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}
    it = Interpreter(model_path=str(path), num_threads=threads, **options)
    it.allocate_tensors()
    call, outs = it.get_signature_runner(SIGNATURE), []
    largest, smallest = np.zeros(len(watch or ())), np.full(len(watch or ()), np.inf)
    for feeds in inputs:
        (out,) = call(**feeds).values()
        outs.append(out.copy())
        for i, t in enumerate(watch or ()):
            # np.maximum, unlike max(), keeps a NaN.
            sizes = np.abs(it.get_tensor(t))
            largest[i] = np.maximum(largest[i], sizes.max())
            smallest[i] = np.minimum(smallest[i], sizes.min())
    return outs, largest.tolist(), smallest.tolist()


def computed_floats(graph):
    """The float32 tensors the graph's ops write."""
    return [int(t) for o in graph.g.operators for t in o.outputs
            if graph.g.tensors[int(t)].type == graph.s.TensorType.FLOAT32]


def rewrite(spec):
    import numpy as np
    size = os.path.getsize(spec["model"])
    if size >= FLATBUFFER_MAX:
        raise Refused("rewrite", f"the float graph is {size:,} bytes; one of 2 GB or more cannot "
                                 "be written back with its weights inside")
    inputs = draw(np, spec["interface"], spec["seed"], spec["probe_inputs"])
    m = load(spec["model"])
    graph = Graph(m)
    norms = find_norms(graph)
    watch = [t for n in norms for t in n["tensors"]]
    refs, maxima, _ = run(spec["model"], inputs, spec["threads"], watch)
    if not all(math.isfinite(x) for x in maxima):
        raise Refused("rewrite", "a norm's square is not finite in float32 on the probe inputs")
    maxima = [max(pair) for pair in zip(maxima[::2], maxima[1::2], strict=True)]
    scales = rescale_norms(graph, norms, maxima, spec["square_limit"])
    fills = clip_fills(graph, spec["mask_fill"])
    projections = square_projections(graph)
    path = pathlib.Path(spec["work"]) / "rewritten.tflite"
    save(m, path)
    computed = computed_floats(graph)
    outs, maxima_after, minima = run(path, inputs, spec["threads"], computed)
    dims = spec["interface"].get("action_dim") or refs[0].shape[-1]
    # np.max, unlike max(), keeps a NaN, which the comparison below then refuses.
    apart = [np.abs(a - b)[..., :dims].max() for a, b in zip(outs, refs, strict=True)]
    worst = float(np.max(apart))
    if not worst <= spec["tolerance"]:
        raise Refused("rewrite", f"the rewritten graph's actions are {worst:.3g} from the float "
                                 f"graph's on the CPU, more than {spec['tolerance']:g}")
    # An overflow no rewrite above knows of: float32 on the CPU cannot show it in the actions.
    largest = float(np.max(maxima_after))
    if not largest <= FLOAT16_MAX / 2:
        name = graph.g.tensors[computed[int(np.argmax(maxima_after))]].name
        raise Refused("rewrite", f"the rewritten graph still computes {largest:.3g}, at "
                                 f"{(name or b'').decode()[-120:]}: past half of float16's range")
    # The sum a norm divides by: at 0 in float16 the row's norm is infinite.
    sums = {n["sum"] for n in norms}
    least = min((low for t, low in zip(computed, minima, strict=True) if t in sums), default=1.0)
    if not least >= FLOAT16_SMALL:
        raise Refused("rewrite", f"a norm divides by the root of {least:.3g} on the probe inputs, "
                                 "too small for float16")
    return path, {
        "changes": {"norms": len(norms), "norms_rescaled": len(scales),
                    "scales": dict(collections.Counter(map(str, scales))),
                    "largest_square": max(maxima, default=None), "fills": fills,
                    "projections": projections, "square_limit": spec["square_limit"],
                    "mask_fill": spec["mask_fill"], "largest_value_after": largest,
                    "smallest_norm_sum_after": least},
        "change_parity": {"max_abs": worst, "probe_inputs": len(inputs), "seed": spec["seed"],
                          "tolerance": spec["tolerance"],
                          "over": "the action columns, float32 on the CPU"}}


# -- the compile ---------------------------------------------------------------------------------

def sdk_libs():
    import ai_edge_litert_sdk_qualcomm
    try:
        libs = ai_edge_litert_sdk_qualcomm.path_to_sdk_libs()
    except Exception as exc:  # noqa: BLE001 -- the SDK raises on another host
        raise Refused("run", f"ai-edge-litert-sdk-qualcomm: {type(exc).__name__}: {exc}") from None
    missing = [n for n in ("libQnnHtp.so", "libQnnSystem.so")
               if libs is None or not (pathlib.Path(libs) / n).is_file()]
    if missing:
        raise Refused("run", f"{', '.join(missing)} not in {libs}: the SDK's QAIRT download did "
                             "not complete")
    return libs


def loader_path(path, root):
    """`path` (ai-edge-litert's folders), less the package's own folder where loading its GPU
    accelerator from there kills a process (`GPU_WORKAROUND`, recorded); else unchanged."""
    gpu = os.path.join(root, GPU_LIBRARY)
    if not os.path.exists(gpu):
        return path
    try:
        probe = subprocess.run([sys.executable, "-P", "-c",
                                "import ctypes, sys; ctypes.CDLL(sys.argv[1])", gpu],
                               capture_output=True, timeout=300)
        if probe.returncode >= 0:
            return path
    except subprocess.TimeoutExpired:
        pass  # a load that never returns is no better than one that kills
    if GPU_WORKAROUND not in WORKAROUNDS:
        WORKAROUNDS.append(GPU_WORKAROUND)
    top = os.path.realpath(root)
    return os.pathsep.join(d for d in path.split(os.pathsep) if d and os.path.realpath(d) != top)


def apply_plugin(model, out, soc, log, libs):
    from ai_edge_litert.aot.core import common
    binary = str(common.get_resource(pathlib.Path("tools/apply_plugin_main")))
    plugin = os.path.dirname(str(common.get_resource(
        pathlib.Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so"))))
    env = os.environ.copy()
    # The package's own folder: tools/apply_plugin_main is one below it.
    root = str(pathlib.Path(binary).parent.parent)
    lib = loader_path(common.construct_ld_library_path(), root)
    env["LD_LIBRARY_PATH"] = str(libs) + (os.pathsep + lib if lib else "")
    # Set by litetune only in an emulated container without PI futexes (`container.PI_WORKAROUND`),
    # for this process alone.
    preload = os.environ.get("LITETUNE_PRELOAD")
    if preload:
        env["LD_PRELOAD"] = preload
    started = time.time()
    with open(log, "wb") as f:
        code = subprocess.run(
            [binary, "--cmd=apply", f"--model={model}", f"--o={out}",
             "--soc_manufacturer=Qualcomm", f"--soc_model={soc}", "--err=--", f"--libs={plugin}"],
            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    said = pathlib.Path(log).read_text(errors="replace")
    if code < 0:
        raise Refused("run", f"apply_plugin_main was ended by signal {-code}: {said[-400:]}")
    if code or not os.path.exists(out):
        errors = [x for x in said.splitlines() if "ERROR" in x][:4]
        # Without its partition line the plugin never took the graph: the run's fault.
        cause = "compile" if STATS.search(said) else "run"
        raise Refused(cause, f"apply_plugin_main exited {code}: "
                                 + (" | ".join(errors)[:900] or said[-400:]))
    return time.time() - started, [list(map(int, x)) for x in STATS.findall(said)]


def describe(path):
    """The compiled file's ops, its signature's inputs and outputs, and its LiteRtStamp."""
    import numpy as np
    from ai_edge_litert import schema_py_generated as s
    raw = np.memmap(path, np.uint8, "r")
    m = s.Model.GetRootAs(raw, 0)
    names = []
    for i in range(m.OperatorCodesLength()):
        c = m.OperatorCodes(i)
        names.append(c.CustomCode().decode() if c.CustomCode()
                     else str(max(c.BuiltinCode(), c.DeprecatedBuiltinCode())))
    d = m.SignatureDefs(0)
    g = m.Subgraphs(d.SubgraphIndex())

    def entry(x):
        t = g.Tensors(x.TensorIndex())
        shape = t.ShapeAsNumpy().tolist() if t.ShapeLength() else []
        return [x.Name().decode(), shape, int(t.Type())]

    stamp = None
    for i in range(m.MetadataLength()):
        if m.Metadata(i).Name() == b"LiteRtStamp":
            stamp = m.Buffers(m.Metadata(i).Buffer()).DataAsNumpy().tobytes()
    return {"ops": dict(collections.Counter(names[g.Operators(i).OpcodeIndex()]
                                            for i in range(g.OperatorsLength()))),
            "signature": d.SignatureKey().decode(),
            "inputs": sorted(entry(d.Inputs(i)) for i in range(d.InputsLength())),
            "outputs": sorted(entry(d.Outputs(i)) for i in range(d.OutputsLength())),
            "stamp": stamp}


def check_compiled(compiled, source, soc, stamp_bytes, stats, system_requirements):
    """What the compiled file must be; `Refused` with the first thing it is not."""
    if not stats:
        needs = " and ".join(system_requirements) or "its system libraries"
        raise Refused("run", "the Qualcomm plugin did not run. It needs " + needs + ", and says "
                             "only that it loaded no plugin when one is missing")
    if compiled["ops"] != {"DISPATCH_OP": 1}:
        raise Refused("partitioned", f"the graph did not compile whole: {compiled['ops']}, "
                                     f"partitions {stats}")
    raw = compiled["stamp"] or b""
    half = stamp_bytes // 2
    stamp = [raw[:half].rstrip(b"\0").decode("ascii", "replace"),
             raw[half:].rstrip(b"\0").decode("ascii", "replace")]
    if len(raw) != stamp_bytes or stamp != ["Qualcomm", soc]:
        raise Refused("stamp", f"the file is stamped {stamp} in {len(raw)} bytes, not for {soc}")
    for key in ("signature", "inputs", "outputs"):
        if compiled[key] != source[key]:
            raise Refused("signature", f"the {key} changed in the compile: {source[key]} -> "
                                       f"{compiled[key]}")
    return stamp


def sha256_of(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            sha.update(block)
    return sha.hexdigest()


def compile_graph(spec, graph, libs):
    seconds, stats = apply_plugin(graph, spec["out"], spec["soc"],
                                  pathlib.Path(spec["work"]) / "compile.log", libs)
    stamp = check_compiled(describe(spec["out"]), describe(graph), spec["soc"],
                           spec["stamp_bytes"], stats, spec["system_requirements"])
    return {"ok": True, "model": spec["out"], "bytes": os.path.getsize(spec["out"]),
            "sha256": sha256_of(spec["out"]), "compile_s": round(seconds, 1),
            "partitions": stats, "stamp": stamp, "workarounds": list(WORKAROUNDS),
            "compiler": {d: importlib.metadata.version(d)
                         for d in ("ai-edge-litert", "ai-edge-litert-sdk-qualcomm")}}


def main(spec):
    # "prepare" and "compile" are the two halves, run in two environments where this host cannot
    # compile (litetune runs the second in a Linux x86-64 container); "all" is both, here.
    phase = spec.get("phase", "all")
    if phase == "compile":
        return compile_graph(spec, spec["graph"], sdk_libs())
    libs = sdk_libs() if phase == "all" else None
    rewritten, facts = rewrite(spec)
    facts = {**facts, "compiled_from_sha256": sha256_of(rewritten)}
    if phase == "prepare":
        return {"ok": True, "phase": "prepare", "graph": str(rewritten), **facts}
    return {**compile_graph(spec, rewritten, libs), **facts}


if __name__ == "__main__":
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        answer = main(spec)
    except Refused as exc:
        answer = {"ok": False, "cause": exc.cause, "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 -- recorded in the answer
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-6:])
        answer = {"ok": False, "cause": "script", "reason": f"{type(exc).__name__}: {exc}\n{tail}"}
    pathlib.Path(spec["answer"]).write_text(json.dumps(answer), encoding="utf-8")
    sys.exit(0 if answer["ok"] else 3)
'''


__all__ = [
    "COMPILE_SCRIPT",
    "NPU_SOCS",
    "VlaNpuError",
    "VlaNpuRequest",
    "VlaNpuResult",
    "request_problem",
    "run_vla_npu",
    "summarise",
]
