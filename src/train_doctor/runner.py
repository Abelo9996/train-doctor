"""Run a training command for a bounded window and collect raw evidence.

The command runs as a child process with the train-doctor hook directory
prepended to PYTHONPATH (see ``_hook/``). While it runs, a sampler thread
records CPU and memory of the whole process tree and GPU telemetry. Child
stdout and stderr are saved verbatim.
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psutil

from train_doctor.accel import gpu_backend, sample_gpu
from train_doctor.redact import dump_json

HOOK_DIR = Path(__file__).parent / "_hook"

# Matches "loss: 0.123", "loss=1.2e-3", "train_loss 0.5", "'loss': 0.5" and similar.
LOSS_RE = re.compile(r"(?i)\bloss['\"]?\s*[:=]?\s*(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)")


class CommandError(RuntimeError):
    """The training command could not be started."""


@dataclass
class RunConfig:
    cmd: list[str]
    cwd: str = "."
    warmup_steps: int = 5
    steps: int = 50
    seconds: float = 2.0
    timeout: float = 600.0
    profiler_steps: int = 0
    seed: int | None = None
    hook: bool = True
    stop_at_end: bool = True
    py_spy: bool = False
    sample_interval: float = 0.25
    gpu_interval: float = 1.0
    echo: bool = False
    env: dict = field(default_factory=dict)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class _Sampler(threading.Thread):
    def __init__(self, pid: int, out: Path, interval: float, gpu_interval: float) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.out = out
        self.interval = interval
        self.gpu_interval = gpu_interval
        self.stop_evt = threading.Event()
        self.procs: dict[int, psutil.Process] = {}
        self.backend = gpu_backend()

    def _tree(self) -> tuple[list[psutil.Process], bool]:
        try:
            root = psutil.Process(self.pid)
        except (psutil.Error, PermissionError):
            return [], False
        complete = True
        try:
            procs = [root, *root.children(recursive=True)]
        except (psutil.AccessDenied, PermissionError):
            procs = [root]
            complete = False
        except psutil.NoSuchProcess:
            return [], False
        live = []
        for p in procs:
            known = self.procs.get(p.pid)
            if known is None:
                try:
                    p.cpu_percent(None)  # prime
                except (psutil.Error, PermissionError):
                    complete = False
                    continue
                self.procs[p.pid] = p
                known = p
            live.append(known)
        return live, complete

    def run(self) -> None:
        psutil.cpu_percent(None)
        last_gpu = 0.0
        with open(self.out, "w") as f:
            while not self.stop_evt.is_set():
                t = time.time()
                cpu = 0.0
                rss = 0
                rss_max = 0
                n = 0
                procs, complete = self._tree()
                for p in procs:
                    try:
                        cpu += p.cpu_percent(None)
                        r = p.memory_info().rss
                    except (psutil.Error, PermissionError):
                        complete = False
                        continue
                    rss += r
                    rss_max = max(rss_max, r)
                    n += 1
                rec: dict = {
                    "wall": t,
                    "proc_cpu_pct": cpu,
                    "procs": n,
                    "process_tree_complete": complete,
                    "tree_rss": rss,
                    "max_proc_rss": rss_max,
                    "sys_cpu_pct": psutil.cpu_percent(None),
                }
                if self.backend != "none" and t - last_gpu >= self.gpu_interval:
                    g = sample_gpu(self.backend)
                    if g:
                        rec["gpu"] = g
                    last_gpu = t
                f.write(json.dumps(rec) + "\n")
                f.flush()
                self.stop_evt.wait(self.interval)


def _reader(stream, path: Path, loss_path: Path | None, echo: bool, tag: str) -> None:
    with open(path, "w", encoding="utf-8", errors="replace") as f, open(loss_path, "w") if loss_path else open(os.devnull, "w") as lf:
        for raw in iter(stream.readline, b""):
            wall = time.time()
            line = raw.decode("utf-8", errors="replace")
            f.write(line)
            f.flush()
            if echo:
                os.write(2, f"[{tag}] {line}".encode())
            if loss_path:
                m = LOSS_RE.search(line)
                if m:
                    try:
                        lf.write(json.dumps({"wall": wall, "loss": float(m.group(1))}) + "\n")
                    except ValueError:
                        pass
    stream.close()


# Files that mark an installed tool environment: `uv tool install` and pipx.
_TOOL_ENV_MARKERS = ("uv-receipt.toml", "pipx_metadata.json")


def _is_tool_env(prefix: Path) -> bool:
    # uvx builds a throwaway env inside the uv cache, under an "archive-v<N>" directory.
    return prefix.parent.name.startswith("archive-v") or any((prefix / m).exists() for m in _TOOL_ENV_MARKERS)


def tool_env_bin() -> str | None:
    """The bin directory of train-doctor's own tool environment, if it runs from one.

    ``uvx train-doctor`` puts that directory first on PATH, so a bare ``python`` in
    the user's command would start the tool's interpreter (no torch) instead of the
    user's. Returns None when train-doctor runs from the user's own environment, or
    when its environment has torch (``uvx --with torch train-doctor ...``).
    """
    prefix = Path(sys.prefix)
    if sys.prefix == sys.base_prefix or not _is_tool_env(prefix):
        return None
    if str(prefix) in {os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX")}:
        return None
    if importlib.util.find_spec("torch") is not None:
        return None
    return str(prefix / ("Scripts" if os.name == "nt" else "bin"))


def child_path(path: str | None = None) -> str:
    """PATH for the training command: the caller's PATH without train-doctor's tool env."""
    path = os.environ.get("PATH", "") if path is None else path
    own = tool_env_bin()
    if not own:
        return path
    own_real = os.path.realpath(own)
    return os.pathsep.join(d for d in path.split(os.pathsep) if d and os.path.realpath(d) != own_real)


_BARE_PYTHON = {"python", "python3"}


def find_target_python(cwd: str = ".") -> tuple[str | None, str]:
    """The interpreter the target repository would use, found the way the repo arranges it.

    Looks for a project virtualenv (``.venv``/``venv``/``.env``, as uv and ``python -m venv``
    create) and then a poetry environment. Returns ``(path, how)`` or ``(None, "")``.
    """
    base = Path(cwd)
    binname = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for rel in (".venv", "venv", ".env"):
        cand = base / rel / binname
        if cand.is_file():
            return str(cand), f"the {rel} virtualenv in the target directory"
    if shutil.which("poetry") and ((base / "poetry.lock").exists() or (base / "pyproject.toml").exists()):
        try:
            out = subprocess.run(["poetry", "env", "info", "-p"], cwd=cwd, capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired):
            out = None
        if out and out.returncode == 0 and out.stdout.strip():
            cand = Path(out.stdout.strip()) / binname
            if cand.is_file():
                return str(cand), "the poetry environment"
    return None, ""


def resolve_target_interpreter(cmd: list[str], cwd: str = ".") -> tuple[list[str], str | None]:
    """Point a bare ``python``/``python3`` at the target repo's interpreter.

    A command that already names an explicit interpreter (a path, or ``python3.12``) is left
    alone. Returns ``(command, note)`` where ``note`` explains any change, or a clear message
    when no interpreter could be found.
    """
    if not cmd or os.sep in cmd[0] or cmd[0] not in _BARE_PYTHON:
        return list(cmd), None
    path, how = find_target_python(cwd)
    if path:
        return [path, *cmd[1:]], f"resolved `{cmd[0]}` to {path} ({how})"
    alt = shutil.which("python3", path=child_path()) or shutil.which("python", path=child_path())
    if alt:
        return [alt, *cmd[1:]], (
            f"no project virtualenv found; using {alt} on PATH for `{cmd[0]}`. "
            "If it does not have your training dependencies, pass the full path to the interpreter that does."
        )
    return list(cmd), (
        f"could not resolve `{cmd[0]}`: no project virtualenv and no python on PATH. "
        "Pass the full interpreter path, for example .venv/bin/python."
    )


def install_missing(interpreter: str, module: str, cwd: str = ".") -> tuple[bool, str]:
    """Install ``module`` into ``interpreter``'s environment, preferring its own pip, then uv."""
    attempts = [[interpreter, "-m", "pip", "install", module]]
    uv = shutil.which("uv")
    if uv:
        attempts.append([uv, "pip", "install", "--python", interpreter, module])
    last = ""
    for cmd in attempts:
        try:
            out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=600, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            last = str(e)
            continue
        if out.returncode == 0:
            return True, f"installed {module} with `{' '.join(cmd)}`"
        last = (out.stderr or out.stdout).strip().splitlines()[-1] if (out.stderr or out.stdout).strip() else "non-zero exit"
    return False, f"could not install {module}: {last}"


def resolve_executable(cmd: list[str], cwd: str = ".") -> str | None:
    """Absolute path of the program the command will start, using the child's PATH."""
    if not cmd:
        return None
    if os.sep in cmd[0]:
        p = Path(cwd, cmd[0])
        return str(p.resolve()) if p.exists() else None
    return shutil.which(cmd[0], path=child_path())


def build_env(cfg: RunConfig, run_dir: Path) -> dict:
    env = dict(os.environ)
    env["PATH"] = child_path(env.get("PATH", ""))
    env.update({k: str(v) for k, v in cfg.env.items()})
    env["PYTHONUNBUFFERED"] = "1"
    if cfg.hook:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(HOOK_DIR) + (os.pathsep + prev if prev else "")
        env["TRAIN_DOCTOR_RUN_DIR"] = str(run_dir)
        env["TRAIN_DOCTOR_WARMUP"] = str(cfg.warmup_steps)
        env["TRAIN_DOCTOR_STEPS"] = str(cfg.steps)
        env["TRAIN_DOCTOR_SECONDS"] = str(cfg.seconds)
        env["TRAIN_DOCTOR_PROFILER_STEPS"] = str(cfg.profiler_steps)
        env["TRAIN_DOCTOR_STOP"] = "1" if cfg.stop_at_end else "0"
        if cfg.seed is not None:
            env["TRAIN_DOCTOR_SEED"] = str(cfg.seed)
    return env


def not_found_hint(cmd: list[str]) -> str:
    if len(cmd) == 1 and " " in cmd[0]:
        return " The whole command arrived as one argument; pass it as separate words (in zsh, an unquoted $VAR is not split)."
    if cmd and cmd[0] == "python":
        return " There is no `python` on PATH. Use `python3`, or the full path of the interpreter that has your training dependencies (for example .venv/bin/python)."
    return ""


def _kill_tree(proc: subprocess.Popen, grace: float = 10.0) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()


def run(cfg: RunConfig, run_dir: Path) -> dict:
    """Run ``cfg.cmd`` once, writing raw evidence into ``run_dir``. Returns run metadata."""
    run_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(cfg, run_dir)
    started = _now_iso()
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except OSError:
        load_1m = None
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            cfg.cmd,
            cwd=cfg.cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as e:
        raise CommandError(f"could not start {cfg.cmd!r}: {e.strerror or e}.{not_found_hint(cfg.cmd)}") from e
    readers = [
        threading.Thread(
            target=_reader, args=(proc.stdout, run_dir / "stdout.log", run_dir / "log_losses.jsonl", cfg.echo, "out"), daemon=True
        ),
        threading.Thread(target=_reader, args=(proc.stderr, run_dir / "stderr.log", None, cfg.echo, "err"), daemon=True),
    ]
    for r in readers:
        r.start()
    sampler = _Sampler(proc.pid, run_dir / "samples.jsonl", cfg.sample_interval, cfg.gpu_interval)
    sampler.start()
    spy = _start_py_spy(proc.pid, run_dir) if cfg.py_spy else None

    timed_out = False
    try:
        proc.wait(timeout=cfg.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
    except KeyboardInterrupt:
        _kill_tree(proc, grace=3.0)
        raise
    finally:
        sampler.stop_evt.set()
        sampler.join(timeout=5)
        for r in readers:
            r.join(timeout=5)
    wall = time.time() - t0
    spy_info = _finish_py_spy(spy, run_dir) if spy else None

    meta = {
        "cmd": list(cfg.cmd),
        "cwd": os.path.abspath(cfg.cwd),
        "started_at": started,
        "start_wall": t0,
        "load_avg_1m": load_1m,
        "wall_s": round(wall, 3),
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "config": {k: v for k, v in asdict(cfg).items() if k not in ("cmd", "env")},
        "env_set": {k: v for k, v in env.items() if k.startswith("TRAIN_DOCTOR_")},
        "hook_dir": str(HOOK_DIR) if cfg.hook else None,
        "executable": resolve_executable(cfg.cmd, cfg.cwd),
        "py_spy": spy_info,
    }
    dump_json(run_dir / "run.json", meta)
    return meta


# ----------------------------------------------------------------- py-spy
def _start_py_spy(pid: int, run_dir: Path) -> subprocess.Popen | None:
    exe = shutil.which("py-spy")
    if not exe:
        (run_dir / "pyspy.log").write_text("py-spy not found on PATH\n")
        return None
    log = open(run_dir / "pyspy.log", "w")  # noqa: SIM115 - closed in _finish_py_spy
    cmd = [
        exe,
        "record",
        "--pid",
        str(pid),
        "--subprocesses",
        "--format",
        "raw",
        "--rate",
        "100",
        "--output",
        str(run_dir / "pyspy.txt"),
        "--nonblocking",
    ]
    log.write(" ".join(cmd) + "\n")
    log.flush()
    try:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    except OSError as e:
        log.write(f"failed to start: {e}\n")
        log.close()
        return None
    p._td_log = log  # type: ignore[attr-defined]
    return p


def _finish_py_spy(p: subprocess.Popen, run_dir: Path) -> dict:
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.terminate()
        p.wait()
    p._td_log.close()  # type: ignore[attr-defined]
    out = run_dir / "pyspy.txt"
    return {"exit_code": p.returncode, "output": out.name if out.exists() else None}
