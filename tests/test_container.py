"""Steps run in a Linux container (`litetune.container`), against a stand-in for docker.

`FakeDocker` keeps what a Docker daemon keeps -- images, containers, which were removed -- and
answers the commands `container` sends. A container's command runs here: the nonce probe's shell
script for real, on the real folders (mounted at the same paths, so the same files), and
`python -m litetune.container ...` through a handler a test sets.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from litetune import container, envs
from litetune.container import ContainerError, Docker, Plan, Runtime

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in docker runs its probe in sh",
)

ARM = Runtime("29.5.2", "arm64", 6, 16 << 30, "unix:///var/run/docker.sock")


def _done(argv: Sequence[str], code: int = 0, out: str = "", err: str = "") -> Any:
    return subprocess.CompletedProcess(list(argv), code, out, err)


class FakeDocker:
    def __init__(self, arch: str = "arm64", endpoint: str = "unix:///x.sock") -> None:
        self.arch, self.endpoint = arch, endpoint
        self.images: dict[str, str] = {}
        self.containers: dict[str, dict[str, Any]] = {}
        self.removed: list[str] = []
        self.calls: list[list[str]] = []
        self.unshared: set[str] = set()
        self.create_fails: str | None = None
        self.context_wins = False
        self.context_fails = False
        # Folders Docker Desktop refuses at create: "Mounts denied".
        self.denied: set[str] = set()
        self.probe_hangs = False
        self.entry: Callable[[list[str], dict[str, Any]], Any] = lambda rest, c: _done(rest)
        self.attached_raises: BaseException | None = None
        self.ps: str = ""
        # The endpoint each command was pinned to (`docker -H`), None for an unpinned one.
        self.hosts: list[str | None] = []
        # `start` fails as docker does when its runtime cannot start a container.
        self.start_fails: str | None = None
        self.started: set[str] = set()
        self.no_buildx = False

    @property
    def docker(self) -> Docker:
        return Docker(short=self.short, attached=self.attached)

    def _unpinned(self, argv):
        argv = list(argv)
        if argv[1:2] == ["-H"]:
            self.hosts.append(argv[2])
            return [argv[0], *argv[3:]]
        self.hosts.append(None)
        return argv

    def short(self, argv, timeout, stdin=None):
        argv = self._unpinned(argv)
        self.calls.append(argv)
        verb = argv[1]
        if verb == "context":
            # As docker 29.9.1 answers: DOCKER_HOST, where set, is the `default` context's
            # endpoint and the one in use; `context_wins` stands for a client that goes by
            # DOCKER_CONTEXT first.
            if self.context_fails:
                return _done(argv, 1, err="context not found")
            host = os.environ.get("DOCKER_HOST")
            return _done(argv, 0, (self.endpoint if self.context_wins or not host else host) + "\n")
        if verb == "info":
            machine = "aarch64" if self.arch == "arm64" else "x86_64"
            return _done(argv, 0, f"29.5.2|{machine}|6|{16 << 30}|linux\n")
        if verb == "image":
            tag = argv[-1]
            return _done(argv, 0, self.images[tag] + "\n") if tag in self.images else _done(argv, 1)
        if verb == "build":
            asked = argv[argv.index("--platform") + 1].split("/")[1]
            # Without buildx, docker's legacy builder builds for its own machine (29.9.1).
            arch = self.arch if self.no_buildx else asked
            self.images[argv[argv.index("-t") + 1]] = f"sha256:built {arch}"
            self.built_text = stdin
            return _done(argv)
        if verb == "create":
            if self.create_fails:
                return _done(argv, 125, err=self.create_fails)
            made = _parse_create(argv)
            sources = [f for f, _ in made["mounts"]] + [made.get("package") or "/"]
            for given in sources:
                folder = next((d for d in self.denied if given.startswith(d)), given)
                assert folder.startswith("/"), f"a relative mount: {folder}"
                if folder in self.denied:
                    return _done(
                        argv,
                        125,
                        err=f"docker: Error response from daemon: Mounts denied: \nThe path "
                        f"{folder} is not shared from the host and is not known to Docker.",
                    )
            ident = f"c{len(self.containers)}"
            self.containers[ident] = made
            return _done(argv, 0, ident + "\n")
        if verb == "buildx":
            return _done(argv, 1, err="unknown command") if self.no_buildx else _done(argv)
        if verb == "start":
            return self._start(argv)
        if verb == "container" and argv[2] == "inspect":
            when = "2026-12-31T12:00:00Z" if argv[-1] in self.started else "0001-01-01T00:00:00Z"
            return _done(argv, 0, when + "\n")
        if verb == "rm":
            self.removed.append(argv[-1])
            return _done(argv)
        if verb == "ps":
            return _done(argv, 0, self.ps)
        raise AssertionError(f"unexpected docker call {argv}")

    def _start(self, argv):
        made = self.containers[argv[-1]]
        if self.start_fails and made["command"][:2] != ["sh", "-c"]:
            return _done(argv, 125, err=self.start_fails)
        self.started.add(argv[-1])
        command = made["command"]
        if command[:2] == ["sh", "-c"]:
            if self.probe_hangs:
                raise subprocess.TimeoutExpired(argv, 120)
            if any(folder in self.unshared for folder, _ in made["mounts"]):
                return _done(argv, 3, "unshared\n")
            return subprocess.run(command, capture_output=True, text=True, check=False)
        assert command[:3] == ["python", "-m", "litetune.container"], command
        return self.entry(command[3:], made)

    def attached(self, argv, timeout, stdin=None):
        argv = self._unpinned(argv)
        self.calls.append(argv)
        if self.attached_raises is not None:
            raise self.attached_raises
        return self._start(argv)


def _parse_create(argv: list[str]) -> dict[str, Any]:
    made: dict[str, Any] = {"mounts": [], "env": {}, "labels": {}, "argv": argv}
    i = 2
    while i < len(argv):
        flag = argv[i]
        if flag == "-v":
            source = argv[i + 1].partition(":")[0]
            assert not source.startswith("/"), "folders go by --mount, volumes by -v"
            i += 2
        elif flag == "--mount":
            fields = dict(f.partition("=")[::2] for f in argv[i + 1].split(","))
            assert fields["type"] == "bind"
            if fields["dst"] == f"{container.PACKAGE_ROOT}/litetune":
                assert "readonly" in fields
                made["package"] = fields["src"]
            else:
                assert fields["src"] == os.path.realpath(fields["dst"]), "from where it is"
                made["mounts"].append((fields["dst"], "readonly" in fields))
            i += 2
        elif flag == "-e":
            key, eq, value = argv[i + 1].partition("=")
            made["env"][key] = value if eq else None
            i += 2
        elif flag == "--label":
            key, _, value = argv[i + 1].partition("=")
            made["labels"][key] = value
            i += 2
        elif flag in ("--name", "--platform", "--user", "-w"):
            made[flag] = argv[i + 1]
            i += 2
        elif flag == "--init":
            i += 1
        else:
            made["image"], made["command"] = flag, argv[i + 1 :]
            break
    return made


@pytest.fixture
def fake(monkeypatch, tmp_path) -> FakeDocker:
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "home" / ".cache" / "litetune" / "envs"))
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_BUILDKIT", raising=False)
    container.forget_runtimes()
    return FakeDocker()


def _plan(
    fake: FakeDocker, env: envs.StageEnv = envs.VLA_SIM, arch: str | None = None, nopi: bool = False
) -> Plan:
    got = container.plan(env, arch=arch, nopi=nopi, docker=fake.docker)
    assert isinstance(got, Plan), got
    return got


# -- the runtime ----------------------------------------------------------------------------------


def test_no_docker_command_is_a_reason_not_an_error(fake):
    def missing(argv, timeout, stdin=None):
        raise FileNotFoundError("docker")

    assert container.probe_runtime(Docker(short=missing)) == "there is no docker command"


@pytest.mark.parametrize("endpoint", ["tcp://10.0.0.2:2376", "ssh://builder"])
def test_a_remote_docker_is_refused(fake, endpoint):
    fake.endpoint = endpoint
    said = container.probe_runtime(fake.docker)
    assert isinstance(said, str) and "not a local socket" in said and endpoint in said


def test_docker_host_outranks_the_context(fake, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://far:2375")
    assert "not a local socket" in str(container.probe_runtime(fake.docker))


def test_the_endpoint_is_the_one_docker_resolved_not_docker_host(fake, monkeypatch):
    """A client that goes by DOCKER_CONTEXT first talks to the context's daemon whatever
    DOCKER_HOST says: the endpoint checked is the one `docker context inspect` resolved."""
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/local.sock")
    monkeypatch.setenv("DOCKER_CONTEXT", "remote")
    fake.context_wins, fake.endpoint = True, "ssh://builder"
    said = container.probe_runtime(fake.docker)
    assert isinstance(said, str) and "ssh://builder" in said and "not a local socket" in said


def test_a_context_docker_cannot_inspect_is_no_runtime_even_with_docker_host(fake, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/local.sock")
    fake.context_fails = True
    said = container.probe_runtime(fake.docker)
    assert isinstance(said, str) and "context inspect failed" in said


def test_a_plan_that_may_not_build_never_builds_not_even_for_a_folder_probe(fake, tmp_path):
    plan = _plan(fake)
    plan.build = False
    folder = tmp_path / "out"
    folder.mkdir()
    with pytest.raises(ContainerError, match="is not built"):
        plan.mounts([], [folder])
    assert not [c for c in fake.calls if c[1] == "build"]


def test_the_record_names_the_socket_kind_not_its_path(fake):
    fake.endpoint = "unix:///Users/someone/.colima/default/docker.sock"
    record = _plan(fake).record()
    assert record["runtime"]["endpoint"] == "unix"
    assert "/Users/someone" not in json.dumps(record)


def test_the_runtime_is_read_from_docker_info(fake):
    found = container.probe_runtime(fake.docker)
    assert found == Runtime("29.5.2", "arm64", 6, 16 << 30, "unix:///x.sock")


def test_a_windows_containers_docker_is_refused(fake):
    def info(argv, timeout, stdin=None):
        if "info" in argv[:4]:
            return _done(argv, 0, "29|x86_64|8|1|windows")
        return fake.short(argv, timeout, stdin)

    assert "not Linux" in str(container.probe_runtime(Docker(short=info)))


# -- the plan -------------------------------------------------------------------------------------


def test_the_simulator_runs_natively_on_an_arm64_docker(fake):
    plan = _plan(fake)
    assert plan.platform == "linux/arm64" and plan.emulated is False


def test_the_compiler_names_amd64_and_is_emulated_on_arm64(fake):
    plan = _plan(fake, envs.NPU_VLA, arch="amd64", nopi=True)
    assert plan.platform == "linux/amd64" and plan.emulated is True
    assert plan.record()["emulated"] is True and plan.record()["workarounds"] == []


def test_an_environment_built_nowhere_there_is_no_plan(fake):
    said = container.plan(envs.NPU_VLA, docker=fake.docker)
    assert isinstance(said, str) and "linux/arm64" in said and "npu-vla" in said


def test_gr00ts_simulator_has_no_arm64_plan(fake):
    said = container.plan(envs.VLA_GROOT_SIM, docker=fake.docker)
    assert isinstance(said, str) and "Linux x86-64 only" in said and "arm64" in said


# -- the image ------------------------------------------------------------------------------------


def test_the_image_text_is_the_same_for_the_same_packages_and_names_its_tag():
    one = container.dockerfile(["libgl1", "ffmpeg"], False)
    assert one == container.dockerfile(["ffmpeg", "libgl1", "ffmpeg"], False)
    assert container.BASE_IMAGE in one and "@sha256:" in one
    assert "nopi" not in one and container.NOPI_LIBRARY not in one
    assert container.image_tag(one, "arm64") != container.image_tag(one, "amd64")
    assert container.image_tag(one, "arm64") != container.image_tag(
        container.dockerfile(["libgl1"], False), "arm64"
    )


def test_the_workaround_library_is_built_only_when_asked():
    text = container.dockerfile(["libc++1"], True)
    assert f"COPY --from=nopi /nopi.so {container.NOPI_LIBRARY}" in text
    assert "pthread_mutexattr_setprotocol" in text and "gcc" in text


def test_an_image_is_built_once_and_found_by_its_tag(fake):
    plan = _plan(fake)
    tag = plan.ensure_image()
    assert fake.built_text == plan.text
    again = _plan(fake)
    assert again.ensure_image() == tag
    assert sum(1 for c in fake.calls if c[1] == "build") == 1
    (build,) = [c for c in fake.calls if c[1] == "build"]
    assert build[build.index("--platform") + 1] == "linux/arm64"
    assert not any(c[1] == "pull" for c in fake.calls), "no public tag is pulled"


def test_a_failed_build_says_dockers_words(fake):
    def failing(argv, timeout, stdin=None):
        if argv[1] == "build":
            return _done(argv, 1, err="E: Unable to locate package libfoo")
        return fake.short(argv, timeout, stdin)

    plan = _plan(fake)
    plan.docker = Docker(short=failing, attached=fake.attached)
    with pytest.raises(ContainerError, match="Unable to locate package libfoo"):
        plan.ensure_image()


# -- the folders ----------------------------------------------------------------------------------


def test_reads_are_read_only_writes_are_made_and_a_folder_both_is_writable(fake, tmp_path):
    reads, writes = tmp_path / "policy", tmp_path / "out" / "new"
    reads.mkdir()
    (reads / "config.json").write_text("{}")
    got = container.checked_mounts(
        [reads / "config.json", tmp_path / "out"], [writes, reads], home=tmp_path / "home"
    )
    assert writes.is_dir()
    assert dict(got) == {
        str(reads): False,
        str(reads / "config.json"): True,  # a file as itself, not its folder
        str(tmp_path / "out"): True,
        str(writes): False,
    }


@pytest.mark.parametrize("which", ["root", "home"])
def test_the_root_and_the_home_folder_are_never_mounted(fake, tmp_path, which):
    home = tmp_path / "home"
    home.mkdir()
    target = Path("/") if which == "root" else home
    with pytest.raises(ValueError, match="not mounted whole"):
        container.checked_mounts([target], [], home=home)


def test_the_environment_cache_and_a_folder_holding_it_are_never_mounted(fake, tmp_path):
    cache = envs.env_cache_root()
    cache.mkdir(parents=True)
    for folder in (cache, cache.parent, cache / "vla-sim-1"):
        folder.mkdir(exist_ok=True)
        with pytest.raises(ValueError, match="litetune's environments"):
            container.checked_mounts([folder], [], home=tmp_path / "elsewhere")


def test_a_folder_behind_a_link_is_mounted_from_where_it_is_at_the_given_path(fake, tmp_path):
    real = tmp_path / "real"
    (real / "work").mkdir(parents=True)
    (tmp_path / "link").symlink_to(real)
    given = tmp_path / "link" / "work"
    plan = _plan(fake)
    fake.entry = lambda rest, c: _done(rest, 0, "ran")
    assert plan.entry(["run", "vla-sim", "--"], 5, [], [given]).stdout == "ran"
    made = [c for c in fake.containers.values() if c["command"][0] == "python"][-1]
    assert f"type=bind,src={real / 'work'},dst={given}" in made["argv"]


def test_a_link_to_the_environment_cache_is_still_refused(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LITETUNE_ENV_DIR", str(tmp_path / "envs"))
    (tmp_path / "envs").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "envs")
    with pytest.raises(ValueError, match="environments"):
        container.checked_mounts([tmp_path / "alias"], [], home=tmp_path / "home")


def test_a_missing_read_is_refused(fake, tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        container.checked_mounts([tmp_path / "nothing"], [], home=tmp_path / "home")


# -- running a step -------------------------------------------------------------------------------


def _step(fake, tmp_path, **kwargs) -> tuple[Plan, Path, Path]:
    plan = _plan(fake)
    reads, writes = tmp_path / "in", tmp_path / "work"
    reads.mkdir()
    return plan, reads, writes


def test_a_step_mounts_only_its_folders_and_passes_tokens_by_name(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    plan, reads, writes = _step(fake, tmp_path)
    proc = plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    assert proc.returncode == 0
    made = [c for c in fake.containers.values() if c["command"][0] == "python"][-1]
    folders = {m for m in made["mounts"] if m[0].startswith("/")}
    assert folders == {(str(reads), True), (str(writes), False)}
    # litetune's own package alone, read-only, copied into the work folder docker shares:
    # never the host's site-packages beside it.
    copy = Path(made["package"])
    assert copy.name == "litetune" and copy.parent.parent == plan.work_root() / "package"
    own = Path(container.__file__).resolve().parent
    assert (copy / "container.py").read_bytes() == (own / "container.py").read_bytes()
    assert not list(copy.rglob("__pycache__"))
    assert made["env"]["PYTHONPATH"] == container.PACKAGE_ROOT
    assert made["env"]["HF_TOKEN"] is None, "the name only; docker reads the value"
    assert "hf_secret" not in json.dumps(fake.calls)
    assert made["labels"]["litetune.pid"] == str(os.getpid())
    assert made["labels"][container.LABEL] == "vla-sim"
    assert made["env"]["LITETUNE_ENV_DIR"] == container.ENV_ROOT
    beat = Path(made["env"]["LITETUNE_HEARTBEAT"])
    assert beat.parent == writes and beat.name.startswith(container.HEARTBEAT_NAME + "-")
    if hasattr(os, "getuid"):
        assert made["--user"] == f"{os.getuid()}:{os.getgid()}"


def test_every_container_is_removed_by_id_whatever_happened(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.attached_raises = subprocess.TimeoutExpired(["docker"], 5)
    with pytest.raises(subprocess.TimeoutExpired):
        plan.entry(["run", "vla-sim", "--", "python"], 5, [reads], [writes])
    assert set(fake.removed) == set(fake.containers), "the probe's and the step's"
    assert not (writes / container.HEARTBEAT_NAME).exists()


def test_an_interrupt_still_removes_the_container(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.attached_raises = envs.StageInterrupted(15)
    with pytest.raises(envs.StageInterrupted):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert set(fake.removed) == set(fake.containers)


def test_a_create_failure_is_dockers_and_a_start_exit_is_the_steps(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.entry = lambda rest, c: _done(rest, 125, err="the script's own 125")
    proc = plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert proc.returncode == 125 and proc.stderr == "the script's own 125"
    fake.create_fails = "Error response from daemon: invalid mount config"
    with pytest.raises(ContainerError, match="docker create on linux/arm64 failed: Error response"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])


def test_a_folder_docker_does_not_share_stops_the_step_before_it_runs(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.unshared.add(str(reads))
    ran: list[Any] = []
    fake.entry = lambda rest, c: ran.append(rest) or _done(rest)
    with pytest.raises(ContainerError, match=f"{reads}: a folder of the step is not shared"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert ran == [], "the step never started"
    leftovers = [p.name for f in (reads, writes) for p in f.iterdir()]
    assert not any(n.startswith(container.NONCE_PREFIX) for n in leftovers)


def test_the_shared_check_reads_the_nonce_back_for_real(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    (reads / "model.onnx").write_bytes(b"w")
    fake.entry = lambda rest, c: _done(rest, 0, "ran")
    assert plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes]).stdout == "ran"
    probes = [c for c in fake.containers.values() if c["command"][:2] == ["sh", "-c"]]
    probe = next(c for c in probes if str(reads) in c["command"])
    assert probe["command"][2] == container.SHARED_PROBE
    assert str(writes) in probe["command"]


def test_a_folder_name_is_never_shell_text(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    plan = _plan(fake)
    odd = tmp_path / '$(touch pwned)"; touch pwned2; "'
    fake.entry = lambda rest, c: _done(rest, 0, "ran")
    monkeypatch.chdir(tmp_path)
    assert plan.entry(["run", "vla-sim", "--"], 5, [], [odd]).stdout == "ran"
    assert not list(tmp_path.glob("pwned*"))
    probe = next(c for c in fake.containers.values() if c["command"][:2] == ["sh", "-c"])
    assert "HF_TOKEN" not in probe["env"], "the probe gets no tokens"


def test_a_written_folder_whose_writes_do_not_come_back_is_refused(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)

    def start_without_writing(argv, timeout, stdin=None):
        made = fake.containers[argv[-1]]
        if made["command"][:2] == ["sh", "-c"]:
            return _done(argv, 0)
        return fake.short(argv, timeout, stdin)

    original = fake.short
    plan.docker = Docker(
        short=lambda a, t, s=None: start_without_writing(a, t, s)
        if a[1] == "start"
        else original(a, t, s),
        attached=fake.attached,
    )
    with pytest.raises(ContainerError, match="not shared"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])


# -- provisioning ---------------------------------------------------------------------------------


def _answers(fake: FakeDocker, ready: bool = True, pi: str = "ok") -> list[list[str]]:
    seen: list[list[str]] = []

    def entry(rest, made):
        seen.append(rest)
        if rest[0] == "provision":
            built = "--check" not in rest
            answer = {
                "ready": ready and (built or True),
                "identity": "inner123",
                "machine": "x86_64",
                "versions": {"numpy": "2.2.6"},
                "packages": {"libc++1": "14"},
            }
            if "--check" in rest and not ready:
                answer["ready"] = False
            return _done(rest, 0 if answer["ready"] else 1, json.dumps(answer) + "\n")
        if rest[0] == "pi-probe":
            return _done(rest, 0, f"pi-futex {pi}\n")
        return _done(rest)

    fake.entry = entry
    return seen


def test_provisioning_reads_identity_and_versions_inside(fake):
    seen = _answers(fake)
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    plan.provision()
    budget = str(envs.PROVISION_TIMEOUT_S * container.EMULATED_SLOWDOWN)
    assert seen == [["provision", "npu-vla", "--timeout", budget]], "emulated: a longer budget"
    record = plan.record()
    assert record["environment"] == {
        "name": "npu-vla",
        "identity": "inner123",
        "versions": {"numpy": "2.2.6"},
    }
    assert record["debian_packages"] == {"libc++1": "14"} and record["machine_inside"] == "x86_64"
    assert record["image_id"] == "sha256:built"


def test_no_provision_only_asks(fake):
    seen = _answers(fake, ready=False)
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    fake.images[container.image_tag(plan.text, "amd64")] = "sha256:there amd64"
    with pytest.raises(ContainerError, match="--no-provision"):
        plan.provision(build=False)
    assert seen[0][:2] == ["provision", "npu-vla"] and seen[0][-1] == "--check"
    assert not [c for c in fake.calls if c[1] == "build"]


def test_no_provision_does_not_build_a_missing_image(fake):
    seen = _answers(fake, ready=True)
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    with pytest.raises(ContainerError, match="is not built, and --no-provision"):
        plan.provision(build=False)
    assert not [c for c in fake.calls if c[1] == "build"] and seen == []


def test_a_failed_provision_says_what_happened_inside(fake):
    def entry(rest, made):
        return _done(rest, 1, "", "ERROR: No matching distribution found for numpy==9")

    fake.entry = entry
    plan = _plan(fake)
    with pytest.raises(ContainerError, match="No matching distribution"):
        plan.provision()


@pytest.mark.parametrize("said", ['{"ready": false}\n', "built\n", '{"identity": "x"}\n'])
def test_an_exit_of_zero_without_ready_is_not_a_provisioned_environment(fake, said):
    fake.entry = lambda rest, made: _done(rest, 0, said)
    plan = _plan(fake)
    with pytest.raises(ContainerError, match="could not be provisioned"):
        plan.provision()
    assert plan.inside == {}


def test_a_native_container_gets_the_hosts_provisioning_budget(fake):
    seen = _answers(fake)
    _plan(fake, envs.VLA_SIM, "arm64").provision()
    assert seen == [["provision", "vla-sim", "--timeout", str(envs.PROVISION_TIMEOUT_S)]]


def test_provisioning_out_of_time_is_a_container_error_not_a_crash(fake):
    def entry(rest, made):
        raise subprocess.TimeoutExpired(rest, 7500)

    fake.entry = entry
    with pytest.raises(ContainerError, match="within 7500 s"):
        _plan(fake).provision()
    assert fake.removed, "the container is removed all the same"


def test_inside_provision_passes_its_budget_on(monkeypatch, capsys):
    got = {}

    class Env:
        name, ready, identity, path, system_requirements = "x", False, "i", Path("/e"), ()

        def provision(self, **kwargs):
            got.update(kwargs)

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setattr(container, "_packages", lambda names: {})
    container.main(["provision", "x", "--timeout", "7200"])
    assert got == {"timeout": 7200}


def test_without_pi_futexes_the_workaround_is_named_and_preloaded(fake):
    _answers(fake, pi="Function not implemented")
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    plan.gate_pi_mutexes()
    assert plan.workarounds == [container.PI_WORKAROUND]
    assert plan.preload == container.NOPI_LIBRARY
    assert plan.record()["workarounds"] == [container.PI_WORKAROUND]


def test_with_pi_futexes_there_is_no_workaround(fake):
    _answers(fake, pi="ok")
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    plan.gate_pi_mutexes()
    assert plan.workarounds == [] and plan.preload is None


def test_without_pi_futexes_and_no_workaround_in_the_image_it_stops(fake):
    _answers(fake, pi="Function not implemented")
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=False)
    with pytest.raises(ContainerError, match="no priority-inheritance futexes"):
        plan.gate_pi_mutexes()


def test_the_pi_probe_takes_an_unheld_lock_on_linux():
    if not os.uname().sysname == "Linux":
        pytest.skip("the probe's syscall is Linux's")
    space: dict[str, Any] = {}
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(container.PI_PROBE, space)
    assert out.getvalue().strip() == "pi-futex ok"


# -- left behind, and the heartbeat ---------------------------------------------------------------


def test_containers_whose_litetune_is_gone_are_reported_not_removed(fake):
    fake.ps = "a1 4242 litetune-vla-sim-aa\nb2 99 litetune-npu-vla-bb\nc3  litetune-x\n"
    found = container.left_behind(fake.docker, alive=lambda pid: pid == 99)
    assert found == ["litetune-vla-sim-aa"]
    assert not any(c[1] == "rm" for c in fake.calls)


def test_the_watch_inside_stops_the_step_when_the_heartbeat_stops(monkeypatch, tmp_path):
    beat = tmp_path / "beat"
    beat.write_text("1")
    killed: list[int] = []
    monkeypatch.setattr(container, "HEARTBEAT_EVERY_S", 0.01)
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(sig))
    done = container._watch_heartbeat(str(beat), stale_s=0.05)
    try:
        deadline = time.monotonic() + 5
        while not killed and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        done.set()
    assert killed, "a heartbeat that stopped changing ends the step"


def test_the_watch_inside_lets_a_changing_heartbeat_run(monkeypatch, tmp_path):
    beat = tmp_path / "beat"
    killed: list[int] = []
    monkeypatch.setattr(container, "HEARTBEAT_EVERY_S", 0.01)
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(sig))
    done = container._watch_heartbeat(str(beat), stale_s=0.3)
    try:
        for n in range(40):
            beat.write_text(str(n))
            time.sleep(0.02)
    finally:
        done.set()
    assert killed == []


# -- inside ---------------------------------------------------------------------------------------


def test_inside_provision_check_does_not_build(monkeypatch, capsys):
    built: list[bool] = []

    class Env:
        name, ready, identity, path, system_requirements = "x", False, "i", Path("/e"), ()

        def provision(self):
            built.append(True)

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setattr(container, "_packages", lambda names: {})
    assert container.main(["provision", "x", "--check"]) == 1
    assert built == [] and json.loads(capsys.readouterr().out)["ready"] is False


def test_inside_a_failed_provision_answers_its_words_whole(monkeypatch, capsys):
    long = "x" * 3000 + " the start is kept"

    class Env:
        name, ready, identity, path, system_requirements = "x", False, "i", Path("/e"), ()

        def provision(self):
            raise RuntimeError("provisioning environment 'x': pip finished, but " + long)

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setattr(container, "_packages", lambda names: {})
    assert container.main(["provision", "x"]) == 1
    answer = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert answer["ready"] is False
    assert answer["error"].startswith("provisioning environment 'x': pip finished, but ")
    assert answer["error"].endswith("the start is kept")


def test_a_failed_provision_names_the_inside_error_from_its_start(fake):
    error = "provisioning environment 'npu-qualcomm': pip finished, but " + "y" * 2000
    said = json.dumps({"error": error, "ready": False}) + "\n"
    fake.entry = lambda rest, made: _done(rest, 1, said, "Traceback ...\n" + "z" * 1000)
    with pytest.raises(ContainerError) as raised:
        _plan(fake).provision()
    assert str(raised.value).endswith(": " + error)


def test_inside_run_relays_the_output_and_the_exit(monkeypatch, capsys):
    class Env:
        def run(self, args, timeout=None, env=None):
            assert args == ["python", "s.py"] and timeout is None
            assert env == {"LITETUNE_PRELOAD": "/opt/litetune/nopi.so"}
            return _done(args, 3, "out", "err")

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setenv("LITETUNE_PRELOAD", "/opt/litetune/nopi.so")
    monkeypatch.delenv("LITETUNE_HEARTBEAT", raising=False)
    assert container.main(["run", "x", "--", "python", "s.py"]) == 3
    said = capsys.readouterr()
    assert said.out == "out" and said.err == "err"


def test_a_mount_source_dockers_machine_lacks_is_named_as_unshared(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.create_fails = (
        'Error response from daemon: invalid mount config for type "bind": bind source path '
        f"does not exist: {writes}"
    )
    with pytest.raises(ContainerError, match="not shared with docker's machine"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert not list(writes.glob(container.NONCE_PREFIX + "*")), "the nonce files are removed"


def test_the_heartbeat_replaces_a_link_the_container_planted_and_never_follows_it(tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep", encoding="utf-8")
    beat = tmp_path / "work" / container.HEARTBEAT_NAME
    beat.parent.mkdir()
    beat.symlink_to(victim)
    stop = threading.Event()
    stop.set()
    container._Heartbeat(beat, stop).run()
    assert victim.read_text(encoding="utf-8") == "keep"
    assert not beat.is_symlink() and beat.read_text(encoding="utf-8") == "1"
    assert [p.name for p in beat.parent.iterdir()] == [container.HEARTBEAT_NAME]


# -- review fixes: hosts, timeouts, heartbeats, folders -------------------------------------------


@pytest.mark.parametrize("system", ["win32", "linux"])
def test_containers_are_started_on_a_mac_only(fake, monkeypatch, system):
    monkeypatch.setattr(container, "_host_system", lambda: system)
    said = container.plan(envs.VLA_SIM, docker=fake.docker)
    assert said == "litetune starts its Linux containers on a Mac only"
    assert fake.calls == [], "docker is not even asked"


def test_the_simulator_is_wider_in_a_container_than_on_a_host():
    # aarch64 in a container (measured there), x86-64 alone on a host.
    assert container.builds_on(envs.VLA_SIM, "arm64") is None
    assert envs.VLA_SIM.only_on is not None
    assert not envs.VLA_SIM.only_on[0](container.linux_host("arm64"))


def test_docker_not_answering_before_the_step_is_a_container_error(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    short = fake.short
    timed_out: list[str] = []

    def slow_create(argv, timeout, stdin=None):
        if argv[1] == "create" and "python" in argv:
            timed_out.append(argv[argv.index("--name") + 1])
            raise subprocess.TimeoutExpired(argv, timeout)
        return short(argv, timeout, stdin)

    plan.docker = Docker(short=slow_create, attached=fake.attached)
    with pytest.raises(ContainerError, match="did not answer within 120 s before the step began"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    # Docker may have made it anyway: removed by the name litetune gave it.
    (name,) = timed_out
    assert name in fake.removed


def test_a_futex_probe_out_of_time_is_a_container_error(fake):
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    fake.attached_raises = subprocess.TimeoutExpired(["docker"], 120)
    with pytest.raises(ContainerError, match="futex probe did not answer"):
        plan.gate_pi_mutexes()


def test_a_step_that_writes_nothing_still_has_a_heartbeat_of_its_own(fake, tmp_path):
    seen = _answers(fake)
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    plan.provision()
    made = [
        c
        for c in fake.containers.values()
        if c["command"][:3] == ["python", "-m", "litetune.container"]
    ]
    beats = {Path(c["env"]["LITETUNE_HEARTBEAT"]) for c in made}
    assert len(beats) == len(made) == len(seen), "one heartbeat per step"
    work = container.work_root()
    for beat in beats:
        assert beat.parent.parent == work and not beat.parent.exists(), "its folder is gone after"
    for c in made:
        (written,) = [f for f, ro in c["mounts"] if not ro]
        assert Path(written).parent == work


def _home(monkeypatch, tmp_path) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path / "home" / "Library" / "Caches" / "litetune" / container.WORK_FOLDER


def _work_probes(fake, folder) -> int:
    return sum(
        1
        for c in fake.containers.values()
        if c["command"][:2] == ["sh", "-c"] and [f for f, _ in c["mounts"]] == [str(folder)]
    )


def test_a_cache_docker_does_not_share_moves_the_work_to_the_users_own_cache(
    fake, tmp_path, monkeypatch
):
    fallback = _home(monkeypatch, tmp_path)
    fake.unshared.add(str(container.work_root()))
    seen = _answers(fake)
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    plan.provision()
    assert seen, "the step ran"
    steps = [c for c in fake.containers.values() if c["command"][0] == "python"]
    for c in steps:
        assert Path(c["env"]["LITETUNE_HEARTBEAT"]).parent.parent == fallback
    assert plan.work == fallback and plan.record()["work_folder"] == "user-caches"
    assert str(tmp_path) not in json.dumps(plan.record()), "a record names no folder of this host"
    plan.provision()
    assert _work_probes(fake, fallback) == 1, "the folder is probed once a plan"


def test_a_shared_cache_keeps_the_work_beside_the_environments(fake, tmp_path, monkeypatch):
    fallback = _home(monkeypatch, tmp_path)
    _answers(fake)
    plan = _plan(fake)
    plan.provision()
    assert plan.work == container.work_root() and not fallback.exists()
    assert plan.record()["work_folder"] == "litetune-cache"


def test_with_no_shared_work_folder_nothing_runs_and_both_are_named(fake, tmp_path, monkeypatch):
    fallback = _home(monkeypatch, tmp_path)
    fake.unshared |= {str(container.work_root()), str(fallback)}
    seen = _answers(fake)
    with pytest.raises(ContainerError) as raised:
        _plan(fake).provision()
    assert seen == [] and not [c for c in fake.containers.values() if c["command"][0] == "python"]
    said = str(raised.value)
    assert str(container.work_root()) in said and str(fallback) in said
    assert "LITETUNE_CACHE_DIR" in said


def test_off_a_mac_the_work_folder_has_no_second_place(monkeypatch):
    monkeypatch.setattr(container, "_host_system", lambda: "linux")
    assert container.work_roots() == [container.work_root()]


def test_docker_failing_otherwise_is_not_taken_for_an_unshared_folder(fake, tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    fake.create_fails = "Cannot connect to the Docker daemon"
    with pytest.raises(ContainerError, match="Cannot connect") as raised:
        _plan(fake).work_root()
    assert "none of" not in str(raised.value)


def test_docker_desktops_mounts_denied_is_an_unshared_folder_too(fake, tmp_path, monkeypatch):
    fallback = _home(monkeypatch, tmp_path)
    fake.denied.add(str(container.work_root()))
    plan = _plan(fake)
    assert plan.work_root() == fallback and plan.work_folder == "user-caches"


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="root writes in a read-only folder"
)
def test_a_cache_folder_this_host_cannot_write_in_is_the_next_ones_turn(
    fake, tmp_path, monkeypatch
):
    fallback = _home(monkeypatch, tmp_path)
    first = container.work_root()
    first.mkdir(parents=True)
    first.chmod(0o500)
    try:
        assert _plan(fake).work_root() == fallback
    finally:
        first.chmod(0o700)


def test_a_relative_cache_folder_is_mounted_as_an_absolute_one(fake, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITETUNE_CACHE_DIR", "rel-cache")
    chosen = _plan(fake).work_root()
    assert chosen == tmp_path / "rel-cache" / container.WORK_FOLDER and chosen.is_absolute()


def test_a_probe_docker_never_answers_is_a_container_error(fake, tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    fake.probe_hangs = True
    with pytest.raises(ContainerError, match="did not answer within 120 s while"):
        _plan(fake).work_root()


def test_the_move_to_the_users_cache_is_said(fake, tmp_path, monkeypatch):
    fallback = _home(monkeypatch, tmp_path)
    fake.unshared.add(str(container.work_root()))
    notes: list[str] = []
    events = types.SimpleNamespace(note=lambda text, **_: notes.append(text))
    _answers(fake)
    _plan(fake).provision(events=events)
    (said,) = [n for n in notes if "keep their work in" in n]
    assert str(container.work_root()) in said and str(fallback) in said


def test_an_answer_with_an_error_is_a_failure_even_when_ready(fake):
    said = json.dumps({"error": "pip finished, but x matched no file", "ready": True}) + "\n"
    fake.entry = lambda rest, made: _done(rest, 0, said)
    plan = _plan(fake)
    with pytest.raises(ContainerError, match="pip finished, but x matched no file"):
        plan.provision()
    assert plan.inside == {}


def test_inside_an_error_exits_one_even_when_the_environment_is_ready(monkeypatch, capsys):
    class Env:
        name, ready, identity, path, system_requirements = "x", True, "i", Path("/e"), ()

        def provision(self):
            raise RuntimeError("timed out waiting for another provisioner")

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setattr(container, "_packages", lambda names: {})
    monkeypatch.setattr(container, "_versions", lambda env: {})
    assert container.main(["provision", "x"]) == 1
    answer = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert answer["error"] == "timed out waiting for another provisioner"


def test_two_steps_in_one_folder_never_share_a_heartbeat(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    for _ in range(2):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    made = [c for c in fake.containers.values() if c["command"][0] == "python"]
    assert len({c["env"]["LITETUNE_HEARTBEAT"] for c in made}) == 2


def test_provisioning_names_containers_a_gone_litetune_left(fake, caplog):
    _answers(fake)
    fake.ps = "a1 999999999 litetune-npu-vla-old\n"
    plan = _plan(fake, envs.NPU_VLA, "amd64", nopi=True)
    noted: list[str] = []
    plan.provision(events=SimpleNamespace(note=noted.append))
    assert any("litetune-npu-vla-old" in n and "does not remove" in n for n in noted)
    assert "litetune-npu-vla-old" not in fake.removed


def test_a_step_a_signal_ended_reads_as_that_signal(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.entry = lambda rest, c: _done(rest, 137)
    proc = plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert proc.returncode == -9
    fake.entry = lambda rest, c: _done(rest, 3)
    assert plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes]).returncode == 3


def test_a_container_docker_did_not_remove_is_logged(fake, tmp_path, caplog):
    plan, reads, writes = _step(fake, tmp_path)
    short = fake.short

    def stuck(argv, timeout, stdin=None):
        if argv[1] == "rm":
            return _done(argv, 1, err="Error response from daemon: device busy")
        return short(argv, timeout, stdin)

    plan.docker = Docker(short=stuck, attached=fake.attached)
    with caplog.at_level("WARNING", logger="litetune.container"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    assert "was not removed" in caplog.text and "device busy" in caplog.text


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="root writes anywhere")
def test_a_read_folder_this_user_cannot_write_is_still_mounted(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    (reads / "weights").write_text("w")
    reads.chmod(0o555)
    try:
        proc = plan.entry(["run", "vla-sim", "--"], 5, [reads], [writes])
    finally:
        reads.chmod(0o755)
    assert proc.returncode == 0
    assert [p.name for p in reads.iterdir()] == ["weights"]


def test_a_path_with_a_comma_is_refused_before_docker(fake, tmp_path):
    plan, reads, _ = _step(fake, tmp_path)
    with pytest.raises(ContainerError, match="has a comma in its path"):
        plan.entry(["run", "vla-sim", "--"], 5, [reads], [tmp_path / "QCS8275,fp16"])
    assert not [c for c in fake.calls if c[1] == "create"]


def test_a_file_is_mounted_as_itself_even_in_the_home_folder(fake, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    split = home / "split.json"
    split.write_text("{}")
    assert container.checked_mounts([split], [], home=home) == [(str(split), True)]


def test_a_planted_link_or_pipe_is_never_read_through(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("host's own")
    link = tmp_path / "answer.json"
    link.symlink_to(secret)
    with pytest.raises(OSError):
        container.open_plain(link)
    if hasattr(os, "mkfifo"):
        pipe = tmp_path / "progress.jsonl"
        os.mkfifo(pipe)
        with pytest.raises(OSError, match="not a regular file"):
            container.open_plain(pipe)  # returns at once: neither read nor waited on
    plain = tmp_path / "plain"
    plain.write_text("ok")
    with container.open_plain(plain) as handle:
        assert handle.read() == "ok"


def test_only_a_regular_file_of_its_own_is_plain(tmp_path):
    own = tmp_path / "model.tflite"
    own.write_bytes(b"m")
    assert container.is_plain_file(own)
    link = tmp_path / "link.tflite"
    link.symlink_to(own)
    assert not container.is_plain_file(link)
    second = tmp_path / "second.tflite"
    os.link(own, second)
    assert not container.is_plain_file(own) and not container.is_plain_file(second)
    assert not container.is_plain_file(tmp_path) and not container.is_plain_file(tmp_path / "none")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_package_docker_does_not_share_runs_from_its_copy_in_the_work_folder(fake, tmp_path):
    # As a Homebrew install: the package in a Cellar docker's machine does not have.
    own = str(Path(container.__file__).resolve().parent)
    fake.denied.add(own)
    plan, reads, writes = _step(fake, tmp_path)
    proc = plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    assert proc.returncode == 0
    made = [c for c in fake.containers.values() if c["command"][0] == "python"]
    assert made and all(Path(c["package"]).is_relative_to(plan.work_root()) for c in made)
    probes = [c for c in fake.containers.values() if c["command"][:2] == ["sh", "-c"]]
    assert probes and not [c for c in probes if "package" in c], "a probe needs no package"
    # One copy for the same content, however many plans.
    again = _plan(fake)
    assert again.package_copy() == plan.package_copy()
    assert len([p for p in (plan.work_root() / "package").iterdir() if p.is_dir()]) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_folder_only_read_is_probed_without_a_file_written_into_it(fake, tmp_path):
    reads = tmp_path / "in"
    seen: list[list[str]] = []
    short = fake.short

    def watching(argv, timeout, stdin=None):
        if "start" in argv[:4]:
            seen.append(sorted(os.listdir(reads)))
        return short(argv, timeout, stdin)

    fake.short = watching
    plan, reads, writes = _step(fake, tmp_path)
    (reads / "model.onnx").write_bytes(b"weights")
    writes.mkdir()
    plan.mounts([reads], [writes])
    assert seen and all(listing == ["model.onnx"] for listing in seen)
    assert sorted(os.listdir(reads)) == ["model.onnx"]


@pytest.mark.skipif(sys.platform == "win32", reason="the probe runs in sh")
def test_the_probe_calls_a_folder_only_read_unshared_when_its_entry_is_not_there(tmp_path):
    seen = tmp_path / "seen"
    seen.mkdir()
    (seen / "model.onnx").write_bytes(b"w")
    probe = ["sh", "-c", container.SHARED_PROBE, "sh", "tok", "n"]
    ok = subprocess.run(
        [*probe, str(seen), "ro", "model.onnx", "-"], capture_output=True, text=True
    )
    gone = subprocess.run(
        [*probe, str(seen), "ro", "other.onnx", "-"], capture_output=True, text=True
    )
    assert ok.returncode == 0
    assert gone.returncode == 3 and gone.stdout.strip() == f"unshared {seen}"


@pytest.mark.skipif(sys.platform == "win32", reason="the probe runs in sh")
def test_the_probe_calls_a_same_named_file_of_another_tree_unshared(tmp_path):
    host, other = tmp_path / "host", tmp_path / "other"
    for folder, body in ((host, b'{"model": "mine"}'), (other, b'{"model": "else"}')):
        folder.mkdir()
        (folder / "config.json").write_bytes(body)
    name, sha = container._an_entry(str(host)) or ("", "")
    probe = ["sh", "-c", container.SHARED_PROBE, "sh", "tok", "n"]
    same = subprocess.run([*probe, str(host), "ro", name, sha], capture_output=True, text=True)
    swapped = subprocess.run([*probe, str(other), "ro", name, sha], capture_output=True, text=True)
    assert name == "config.json" and same.returncode == 0
    assert swapped.returncode == 3, "same name, another tree's bytes"


def test_an_entry_prefers_a_file_and_hashes_only_its_start(tmp_path):
    (tmp_path / "a-folder").mkdir()
    (tmp_path / "b.bin").write_bytes(b"x" * container.PROBE_BYTES + b"tail")
    import hashlib

    want = hashlib.sha256(b"x" * container.PROBE_BYTES).hexdigest()
    assert container._an_entry(str(tmp_path)) == ("b.bin", want)
    only = tmp_path / "only-folders"
    (only / "sub").mkdir(parents=True)
    assert container._an_entry(str(only)) == ("sub", "-")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in docker runs its probe in sh")
def test_a_step_that_would_write_where_the_package_copy_is_is_refused(fake, tmp_path):
    plan, reads, _ = _step(fake, tmp_path)
    with pytest.raises(container.ContainerError, match="package copies"):
        plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [plan.work_root()])
    assert not [c for c in fake.containers.values() if c["command"][0] == "python"]


@pytest.mark.skipif(sys.platform == "win32", reason="links")
def test_a_package_copy_replaced_by_a_link_is_made_again_in_place(fake, tmp_path):
    plan = _plan(fake)
    first = plan.package_copy()
    elsewhere = tmp_path / "elsewhere"
    first.rename(elsewhere)
    first.symlink_to(elsewhere, target_is_directory=True)
    again = _plan(fake).package_copy()
    assert again == first and not again.is_symlink() and not again.parent.is_symlink()
    assert (again / "container.py").is_file() and elsewhere.is_dir(), "the link's target stays"


def test_every_command_after_the_check_goes_to_the_endpoint_it_passed(fake, tmp_path, monkeypatch):
    plan, reads, writes = _step(fake, tmp_path)
    # The context changes between the check and the step: the step stays where it was checked.
    monkeypatch.setenv("DOCKER_HOST", "tcp://elsewhere.example:2376")
    plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    (first,) = [i for i, c in enumerate(fake.calls) if c[1] == "context"]
    assert first == 0 and fake.hosts[0] is None, "the endpoint is asked first, unpinned"
    assert [c[1] for c in fake.calls[1:2]] == ["info"], "then the daemon, at it"
    assert len(fake.hosts) > 3 and set(fake.hosts[1:]) == {"unix:///x.sock"}


def test_a_remote_endpoint_is_refused_before_any_daemon_is_asked(fake, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://user:abcdefgh12345678@remote.example:2376")
    said = container.probe_runtime(fake.docker)
    assert isinstance(said, str) and "not a local socket" in said
    assert [c[1] for c in fake.calls] == ["context"], "no docker info at a remote daemon"
    assert "abcdefgh12345678" not in said


def test_what_docker_said_is_masked_before_it_is_cut():
    said = "Authorization: Bearer abcdefgh12345678" + " " * 10 + "\nend"
    proc = subprocess.CompletedProcess(["docker"], 1, "", said)
    assert "abcdefgh" not in container._tail(proc, 30)
    assert "12345678" not in container._tail(proc, 30)


def test_a_container_docker_never_started_is_a_container_error(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.start_fails = "Error response from daemon: failed to create task: runc: exec failed"
    with pytest.raises(container.ContainerError, match="did not start the step's container"):
        plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    made = [k for k, c in fake.containers.items() if c["command"][0] == "python"]
    assert made and set(made) <= set(fake.removed), "removed all the same"


def test_a_step_that_ran_and_exited_non_zero_is_its_own_exit(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.entry = lambda rest, c: _done(rest, 2, err="boom")
    proc = plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    assert proc.returncode == 2


def test_a_package_copy_is_keyed_by_its_bytes_not_its_size_and_time(fake, tmp_path, monkeypatch):
    own = Path(container.__file__).resolve().parent
    fake_package = tmp_path / "pkg" / "litetune"
    fake_package.mkdir(parents=True)
    (fake_package / "container.py").write_text("A = 1\n")
    monkeypatch.setattr(container, "__file__", str(fake_package / "container.py"))
    first = _plan(fake).package_copy()
    info = (fake_package / "container.py").stat()
    (fake_package / "container.py").write_text("A = 2\n")  # same size
    os.utime(fake_package / "container.py", ns=(info.st_atime_ns, info.st_mtime_ns))
    second = _plan(fake).package_copy()
    assert second != first and (second / "container.py").read_text() == "A = 2\n"
    assert own.is_dir()


@pytest.mark.parametrize("how", ["changed", "cut short", "added"])
def test_a_damaged_package_copy_is_made_again(fake, how):
    first = _plan(fake).package_copy()
    module = first / "container.py"
    if how == "changed":
        module.write_bytes(module.read_bytes().replace(b"def ", b"deff", 1))
    elif how == "cut short":
        module.unlink()
    else:
        (first / "planted.py").write_text("import os\n")
    again = _plan(fake).package_copy()
    own = Path(container.__file__).resolve().parent / "container.py"
    assert again == first and (again / "container.py").read_bytes() == own.read_bytes()
    assert not (again / "planted.py").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="links")
@pytest.mark.parametrize("where", ["inside", "a link inside", "the copies"])
def test_no_step_writes_inside_or_above_the_package_copies(fake, tmp_path, where):
    plan, reads, _ = _step(fake, tmp_path)
    copy = plan.package_copy()
    if where == "inside":
        written = copy / "sub"
        written.mkdir()
    elif where == "a link inside":
        written = tmp_path / "innocent"
        written.symlink_to(copy, target_is_directory=True)
    else:
        written = copy.parent.parent
    with pytest.raises(container.ContainerError, match="package copies"):
        plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [written])


def test_a_staging_folder_whose_process_is_gone_is_removed_and_a_live_ones_kept(fake, monkeypatch):
    plan = _plan(fake)
    root = plan.work_root() / container.PACKAGE_COPIES
    root.mkdir(parents=True)
    prefix = container.STAGING_PREFIX
    gone, live = (root / f"{prefix}{n}-0123abcd" for n in (999999, 4242))
    other = root / f"{prefix}x-0123abcd"
    for folder in (gone, live, other):
        (folder / "litetune").mkdir(parents=True)
    neighbour = root / "not-ours"
    neighbour.mkdir()
    monkeypatch.setattr(container, "_pid_alive", lambda pid: pid == 4242)
    plan.package_copy()
    assert not gone.exists() and live.is_dir() and other.is_dir() and neighbour.is_dir()


# -- the closing reviews: builder, structured errors, the copy's lock, the attached start ------


def test_a_pinned_docker_command_runs_without_a_builder_or_context_override(monkeypatch):
    monkeypatch.setenv("BUILDX_BUILDER", "remote-builder")
    monkeypatch.setenv("DOCKER_CONTEXT", "remote")
    seen: dict[str, Any] = {}

    def run(argv, **kwargs):
        seen["argv"], seen["env"] = argv, kwargs.get("env")
        return _done(argv)

    monkeypatch.setattr(container.subprocess, "run", run)
    container.run_docker(["docker", "-H", "unix:///x.sock", "build", "-"], 5)
    assert seen["env"] is not None and seen["env"]["BUILDX_BUILDER"] == "default"
    assert "DOCKER_CONTEXT" not in seen["env"]
    container.run_docker(["docker", "context", "inspect"], 5)
    assert seen["env"] is None, "the endpoint is asked as the user's docker resolves it"


def test_an_image_build_names_no_builder_flag_the_legacy_builder_refuses(fake):
    _plan(fake).ensure_image()
    (build,) = [c for c in fake.calls if c[1] == "build"]
    assert not [a for a in build if a.startswith("--builder")]


def test_an_entry_gone_between_listing_and_reading_is_skipped(tmp_path, monkeypatch):
    (tmp_path / "a.bin").write_bytes(b"first")
    (tmp_path / "b.bin").write_bytes(b"second")
    real = os.path.getsize

    def gone(path):
        if str(path).endswith("a.bin"):
            raise FileNotFoundError(path)
        return real(path)

    monkeypatch.setattr(container.os.path, "getsize", gone)
    assert container._an_entry(str(tmp_path))[0] == "b.bin"


def test_a_provisioning_error_docker_answered_is_masked(fake):
    error = "download https://user:abcdefgh12345678@example.org/x failed, token=zq9xw7vt3k"
    said = json.dumps({"error": error, "ready": False}) + "\n"
    fake.entry = lambda rest, made: _done(rest, 1, said, "")
    with pytest.raises(ContainerError) as raised:
        _plan(fake).provision()
    assert "abcdefgh12345678" not in str(raised.value) and "zq9xw7vt3k" not in str(raised.value)
    assert "failed" in str(raised.value)


def test_inside_a_failed_provision_logs_and_answers_it_masked(monkeypatch, capsys, caplog):
    class Env:
        name, ready, identity, path, system_requirements = "x", False, "i", Path("/e"), ()

        def provision(self):
            raise RuntimeError("pip said: Authorization: Bearer abcdefgh12345678")

    monkeypatch.setattr(container, "_named", lambda name: Env())
    monkeypatch.setattr(container, "_packages", lambda names: {})
    with caplog.at_level("INFO"):
        assert container.main(["provision", "x"]) == 1
    out = capsys.readouterr()
    assert "abcdefgh12345678" not in out.out + out.err + caplog.text
    assert "Traceback" not in caplog.text and "Authorization: ***" in out.out


def test_a_docker_that_cannot_be_run_to_start_the_step_is_a_container_error(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    fake.attached_raises = OSError("docker: No such file or directory")
    with pytest.raises(ContainerError, match="could not be run to start"):
        plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])


@pytest.mark.parametrize("answer", ["fails", "nonsense"])
def test_a_start_time_docker_cannot_tell_is_not_taken_as_a_start(fake, tmp_path, answer):
    fake.entry = lambda rest, c: _done(rest, 125, err="Error response from daemon")
    short = fake.short

    def inspect_fails(argv, timeout, stdin=None):
        if "inspect" in argv[:6] and "container" in argv[:6]:
            return (
                _done(argv, 1, err="no such container")
                if answer == "fails"
                else _done(argv, 0, "<no value>\n")
            )
        return short(argv, timeout, stdin)

    fake.short = inspect_fails
    plan, reads, writes = _step(fake, tmp_path)
    with pytest.raises(ContainerError, match="did not say whether the container started") as got:
        plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    assert got.value.proc is not None and got.value.proc.returncode == 125
    with pytest.raises(ContainerError):
        container.ran_if_reported(got.value, tmp_path / "no-report.json")
    (tmp_path / "report.json").write_text("{}")
    assert container.ran_if_reported(got.value, tmp_path / "report.json") is got.value.proc


def test_a_report_is_no_evidence_where_docker_said_it_never_started(tmp_path):
    never = ContainerError("docker did not start the step's container: runc failed")
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ContainerError, match="did not start"):
        container.ran_if_reported(never, tmp_path / "report.json")


@pytest.mark.parametrize(
    "name",
    [
        ".copy-999999999999999999999-0123abcd",
        ".copy-4294967296-0123abcd",
        ".copy-123",
        ".copy-0-0123abcd",
        ".copy-7-xyz",
    ],
)
def test_a_staging_name_out_of_format_is_kept_and_breaks_nothing(fake, name):
    plan = _plan(fake)
    root = plan.work_root() / container.PACKAGE_COPIES
    (root / name).mkdir(parents=True)
    plan.package_copy()
    assert (root / name).is_dir()


@pytest.mark.skipif(sys.platform == "win32", reason="links")
def test_a_link_inside_a_package_copy_makes_it_again(fake, tmp_path):
    copy = _plan(fake).package_copy()
    (tmp_path / "planted").mkdir()
    (copy / "extra").symlink_to(tmp_path / "planted", target_is_directory=True)
    again = _plan(fake).package_copy()
    assert not (again / "extra").exists() and not os.path.islink(again / "extra")


def test_a_copy_that_comes_out_wrong_is_refused(fake, monkeypatch):
    real = container.shutil.copy2

    def wrong(src, dst, *args, **kwargs):
        real(src, dst, *args, **kwargs)
        if str(dst).endswith("container.py"):
            Path(dst).write_text("tampered\n")

    monkeypatch.setattr(container.shutil, "copy2", wrong)
    with pytest.raises(ContainerError, match="changed while it was made"):
        _plan(fake).package_copy()


@pytest.mark.skipif(sys.platform == "win32", reason="links")
def test_a_package_copies_folder_that_is_a_link_is_refused(fake, tmp_path):
    plan = _plan(fake)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (plan.work_root()).mkdir(parents=True, exist_ok=True)
    (plan.work_root() / container.PACKAGE_COPIES).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ContainerError, match="is a link"):
        plan.package_copy()


def test_the_same_plan_checks_its_copy_again_before_each_mount(fake, tmp_path):
    plan, reads, writes = _step(fake, tmp_path)
    plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    copy = plan.package
    assert copy is not None
    (copy / "container.py").write_text("tampered\n")
    plan.entry(["run", "vla-sim", "--", "python", "x.py"], 60, [reads], [writes])
    own = Path(container.__file__).resolve().parent / "container.py"
    last = [c for c in fake.containers.values() if c["command"][0] == "python"][-1]
    assert (Path(last["package"]) / "container.py").read_bytes() == own.read_bytes()


def test_a_repair_never_removes_a_copy_another_run_has_just_made(fake, monkeypatch):
    import threading

    first = _plan(fake).package_copy()
    (first / "container.py").write_text("damaged\n")
    a, b = _plan(fake), _plan(fake)
    real = container._same_copy
    b_saw_damage, a_done = threading.Event(), threading.Event()

    def same(place, wanted):
        verdict = real(place, wanted)
        if threading.current_thread().name == "b" and not verdict and not b_saw_damage.is_set():
            b_saw_damage.set()
            a_done.wait(2)  # with the lock, A waits for B and this times out
        return verdict

    monkeypatch.setattr(container, "_same_copy", same)
    errors: list[BaseException] = []

    def run_b():
        try:
            b.package_copy()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    tb = threading.Thread(target=run_b, name="b")
    tb.start()
    assert b_saw_damage.wait(5)
    got = a.package_copy()
    made = os.stat(got).st_ino
    a_done.set()
    tb.join(10)
    assert not errors, errors
    assert os.stat(got).st_ino == made, "the copy A returned is still the one there"


def test_docker_said_is_cut_at_a_line_start_before_it_is_masked():
    noise = ("x" * 99 + "\n") * 60_000  # about 6 MB
    line = "Authorization: Bearer abcdefgh12345678"
    # The credential's name falls just outside the window, its value just inside: never split.
    said = noise + line + "\n" + "y" * (container._TAIL_WINDOW - 20)
    proc = subprocess.CompletedProcess(["docker"], 1, "", said)
    import time

    started = time.monotonic()
    tail = container._tail(proc, container._TAIL_WINDOW)
    assert time.monotonic() - started < 2
    assert "12345678" not in tail and "abcdefgh" not in tail
    whole = subprocess.CompletedProcess(["docker"], 1, "", "ok\n" + line)
    assert container._tail(whole, 600).endswith("Authorization: ***")


@pytest.mark.skipif(sys.platform == "win32", reason="the probe runs in sh")
def test_a_file_the_probe_cannot_read_there_is_unshared_even_if_empty_here(tmp_path):
    import hashlib

    there = tmp_path / "there"
    there.mkdir()
    empty = hashlib.sha256(b"").hexdigest()
    probe = ["sh", "-c", container.SHARED_PROBE, "sh", "tok", "n"]
    said = subprocess.run(
        [*probe, str(there), "ro", "config.json", empty], capture_output=True, text=True
    )
    assert said.returncode == 3, "a missing file is not the empty one"


def test_an_entry_skips_an_empty_file(tmp_path):
    import hashlib

    (tmp_path / "a.json").write_bytes(b"")
    (tmp_path / "b.bin").write_bytes(b"weights")
    assert container._an_entry(str(tmp_path)) == ("b.bin", hashlib.sha256(b"weights").hexdigest())
    only = tmp_path / "only-empty"
    only.mkdir()
    (only / "x").write_bytes(b"")
    assert container._an_entry(str(only)) == ("x", "-")


def test_a_build_for_another_machine_without_buildx_is_refused_before_it(fake):
    fake.no_buildx = True
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    with pytest.raises(ContainerError, match="docker-buildx"):
        plan.ensure_image()
    assert not [c for c in fake.calls if c[1] == "build"], "refused before the build"


def test_a_build_for_dockers_own_machine_needs_no_buildx(fake):
    fake.no_buildx = True
    plan = _plan(fake)
    assert plan.ensure_image().startswith("litetune-stage:")
    assert [c for c in fake.calls if c[1] == "build"]


def test_an_image_of_the_wrong_machine_is_refused_and_named(fake):
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    tag = container.image_tag(plan.text, "amd64")
    fake.images[tag] = "sha256:wrong arm64"
    with pytest.raises(ContainerError, match=f"is arm64, not amd64.*docker rmi {tag}"):
        plan.ensure_image()


@pytest.mark.parametrize("value", ["0", "false", "F"])
def test_a_build_for_another_machine_with_buildkit_off_is_refused_before_it(
    fake, monkeypatch, value
):
    monkeypatch.setenv("DOCKER_BUILDKIT", value)
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    with pytest.raises(ContainerError, match=f"DOCKER_BUILDKIT={value} turns buildx off"):
        plan.ensure_image()
    assert not [c for c in fake.calls if c[1] == "build"], "refused before the build"


@pytest.mark.parametrize("silence", [OSError("docker: Bad CPU type"), "timeout"])
def test_a_build_for_another_machine_buildx_did_not_answer_for_is_refused(fake, silence):
    short = fake.short

    def buildx_silent(argv, timeout, stdin=None):
        if "buildx" in argv[:4]:
            if silence == "timeout":
                raise subprocess.TimeoutExpired(argv, timeout)
            raise silence
        return short(argv, timeout, stdin)

    fake.short = buildx_silent
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    with pytest.raises(ContainerError, match="did not say whether its command has the buildx"):
        plan.ensure_image()
    assert not [c for c in fake.calls if c[1] == "build"], "refused before the build"


def test_a_stale_image_of_the_wrong_machine_with_buildx_names_only_its_removal(fake, monkeypatch):
    monkeypatch.delenv("DOCKER_BUILDKIT", raising=False)
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    tag = container.image_tag(plan.text, "amd64")
    fake.images[tag] = "sha256:wrong arm64"
    with pytest.raises(ContainerError) as refused:
        plan.ensure_image()
    assert f"Remove it (docker rmi {tag})" in str(refused.value)
    assert "docker-buildx" not in str(refused.value)
    fake.no_buildx = True
    plan = _plan(fake, env=envs.NPU_VLA, arch="amd64")
    with pytest.raises(ContainerError, match=f"docker-buildx.*Then remove it \\(docker rmi {tag}"):
        plan.ensure_image()


def test_docker_said_one_line_longer_than_the_window_is_named_not_shown():
    said = "Authorization: Bearer " + "abcdefgh12345678" * (container._TAIL_WINDOW // 8)
    tail = container._tail(subprocess.CompletedProcess(["docker"], 1, "", said))
    assert "abcdefgh" not in tail and tail.startswith("exit 1; docker said one line")


@pytest.mark.skipif(sys.platform == "win32", reason="links and FIFOs as a Mac has them")
@pytest.mark.parametrize("planted", ["link", "fifo", "folder"])
def test_a_package_copy_lock_is_never_a_link_or_a_special_file(tmp_path, planted):
    victim = tmp_path / "victim"
    victim.write_bytes(b"host's own")
    lock = tmp_path / "abc.lock"
    if planted == "link":
        lock.symlink_to(victim)
    elif planted == "fifo":
        os.mkfifo(lock)
    else:
        lock.mkdir()
    with pytest.raises(ContainerError, match="lock"):
        with container._locked(lock):
            pass
    assert victim.read_bytes() == b"host's own"
    fresh = tmp_path / "fresh.lock"
    with container._locked(fresh):
        assert fresh.is_file() and not fresh.is_symlink()
