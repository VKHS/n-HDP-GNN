"""Small helpers shared by the pipeline: seeding, hashing, timing, JSON output."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=1)
def code_version() -> dict:
    """Git commit of this package and whether its files differ from it.

    Stored with every run result.  Outside a git checkout (a container image, for instance)
    the commit falls back to ``$NHDP_CODE_COMMIT``, then to ``$GITHUB_SHA``, and
    ``code_dirty`` is None.
    """
    here = Path(__file__).resolve().parent

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no", "--", ".")
    commit = git("rev-parse", "HEAD") or os.environ.get("NHDP_CODE_COMMIT") or os.environ.get("GITHUB_SHA")
    return {"code_commit": commit,
            "code_dirty": None if status is None else bool(status)}


_SIMD_FLAGS = frozenset({"sse4_2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl",
                         "avx512_vnni", "avx512_bf16", "amx_tile", "amx_bf16"})
_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_CORETYPE", "MKL_CBWR",
             "ATEN_CPU_CAPABILITY", "ONEDNN_MAX_CPU_ISA", "NPY_DISABLE_CPU_FEATURES")
_PACKAGES = ("numpy", "scipy", "scikit-learn", "networkx", "torch", "torch_geometric")
_CPUINFO = "/proc/cpuinfo"


def _numpy_simd():
    """The SIMD targets that numpy dispatches to on this machine (after NPY_DISABLE_CPU_FEATURES)."""
    from importlib import import_module

    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            module = import_module(name)
            return sorted(target for target in module.__cpu_dispatch__ if module.__cpu_features__.get(target))
        except (ImportError, AttributeError):
            continue
    return None


def _blas_libraries():
    """BLAS and OpenMP libraries loaded in this process, with the kernel family OpenBLAS selected."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return None
    keys = ("internal_api", "version", "architecture", "threading_layer", "num_threads")
    return [{key: info[key] for key in keys if info.get(key) is not None} for info in threadpool_info()]


@functools.lru_cache(maxsize=1)
def environment() -> dict:
    """The software and hardware that decide the last bits of a run's floating-point results.

    Stored with every run.  BLAS, numpy and PyTorch pick their kernels by CPU model and
    instruction set, so two executions agree bit for bit only on matching environments.  Besides
    the CPU this records the SIMD targets numpy uses and the BLAS libraries with the kernel
    family OpenBLAS selected.  Hostnames and other identifying values are not recorded.
    """
    import platform
    import sys
    from importlib import metadata

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    model, simd = None, []
    try:
        with open(_CPUINFO) as fh:
            for line in fh:
                key, _, value = line.partition(":")
                if model is None and key.strip() == "model name":
                    model = value.strip()
                elif key.strip() == "flags":
                    simd = sorted(_SIMD_FLAGS.intersection(value.split()))
                    break
    except OSError:
        pass
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_model": model or platform.processor() or None, "cpu_simd": simd, "cpu_count": os.cpu_count(),
            "packages": {name: version(name) for name in _PACKAGES},
            "numpy_simd": _numpy_simd(), "blas": _blas_libraries(),
            "variables": {name: os.environ[name] for name in _ENV_VARS if name in os.environ}}


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def config_hash(obj: dict, length: int = 12) -> str:
    """Stable short hash of a JSON-serialisable dict (used for run and cache keys)."""
    payload = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha1(payload).hexdigest()[:length]


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(path: str | os.PathLike, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, cls=_NumpyEncoder)
    os.replace(tmp, path)


def load_json(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return json.load(f)


@contextmanager
def timer(store: dict, key: str):
    """Accumulate wall-clock seconds of a block into ``store[key]``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0


class TimeLimitExceeded(RuntimeError):
    """Training cannot finish within its time limit; ``info`` holds the measured timings."""

    def __init__(self, message: str, **info):
        super().__init__(message)
        self.info = info


class TrainingDiverged(RuntimeError):
    """The selected model gives non-finite outputs; ``info`` holds where."""

    def __init__(self, message: str, **info):
        super().__init__(message)
        self.info = info


def cannot_finish(elapsed_s: float, fastest_epoch_s: float, epoch: int, best_epoch: int, patience: int,
                  max_epochs: int, limit_s: float) -> bool:
    """True if training provably exceeds ``limit_s``.

    Early stopping cannot stop before epoch ``best_epoch + patience`` (nor after
    ``max_epochs``), and no remaining epoch is assumed faster than the fastest one
    so far, so the projection is a lower bound on the total training time.
    """
    if limit_s <= 0:
        return False
    remaining = max(0, min(best_epoch + patience, max_epochs) - epoch)
    return elapsed_s + remaining * fastest_epoch_s > limit_s


def leave_process(status: int = 0) -> None:
    """End this process at once, without shutting the interpreter down, after flushing the standard streams.

    A process that returns normally from a distributed run aborts now and then at its very end ("terminate called
    without an active exception", SIGABRT), after the result is written.  Cause, from the core files of such processes:
    the worker threads of the gloo process group are still alive after ``destroy_process_group()``.  The one that has
    just finished a collective releases the tensors of that work, and for a tensor that Python has already dropped this
    needs the GIL.  If the main thread has begun to shut the interpreter down by then, Python ends the thread inside a
    destructor that must not throw, and the C++ runtime calls ``std::terminate``.  ``os._exit`` skips the interpreter
    shutdown and with it the race.  It also skips ``atexit`` handlers and finalizers; the package registers none, and
    the result is written before the barrier.  Measured with ``scripts/check_distributed_exit.py`` (CHANGELOG): 4 ranks,
    400 runs of each way of leaving; 15 aborts without the barrier, 3 with it, none with it and ``os._exit``.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


def run_program(main, argv) -> None:
    """Run ``main(argv)`` as the whole of this process, one rank of a distributed run, and end it with
    ``leave_process``, whether ``main`` returns (status 0) or raises (the traceback, then status 1).

    A rank raises when another rank has died. If its interpreter then shuts down in the normal way, gloo can throw once
    more for a connection to the dead rank, where nothing catches it ("terminate called after throwing an instance of
    'gloo::IoException'"), and the process aborts with SIGABRT instead of ending with status 1.  Measured with the
    killed-rank step of the network smoke test, 4 ranks: of the ranks that survived, 6 of 123 aborted in 41 kills when
    the interpreter shut down, and none of 180 in 60 kills with this function.
    """
    try:
        main(argv)
    except Exception:
        sys.excepthook(*sys.exc_info())                 # PyTorch's own, which names the rank in front of every line
        leave_process(1)
    leave_process()


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (Linux and macOS)."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


def dirichlet(conc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Dirichlet(conc) draw (1-D), exact for tiny parameters.

    numpy's sampler underflows to 0/0 when every parameter is very small; here log G_k = log Gamma(c_k + 1) +
    log(U_k) / c_k (the Gamma(c) = Gamma(c + 1) U^(1/c) identity) and the draw is a softmax of the logs.  Entries
    with a zero parameter get zero weight.  When every log is -inf (parameters near the smallest float), the draw
    is a vertex chosen with probability c_k / sum(c), the limit of the Dirichlet as all parameters go to 0.
    """
    conc = np.asarray(conc, dtype=np.float64)
    if conc.ndim != 1:
        raise ValueError("dirichlet draws one vector: conc must be 1-D")
    out = np.zeros_like(conc)
    pos = conc > 0
    c = conc[pos]
    with np.errstate(over="ignore", divide="ignore"):
        logg = np.log(rng.gamma(c + 1.0)) + np.log(np.maximum(rng.random(c.size), 1e-300)) / c
    top = logg.max()
    if np.isfinite(top):
        w = np.exp(logg - top)
    else:
        w = np.zeros(c.size)
        w[rng.choice(c.size, p=c / c.sum())] = 1.0
    out[pos] = w / w.sum()
    return out
