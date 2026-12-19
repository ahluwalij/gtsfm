"""Standalone Dask performance profiling harness for GTSfM runs.

Wraps ``GtsfmRunner`` without modifying core GTSfM code to record:
  - Process startup, import, LocalCluster spinup, SceneOptimizer construction, and teardown timings.
  - Exact stage-by-stage wall-clock breakdown across retrieval, loading, global verification,
    partitioning, cluster optimization, merging, post-merge retriangulation, and metrics export.
  - Dask task-stream breakdown (compute, transfer, deserialize, disk-read/write, task counts,
    stored bytes, worker idle/busy utilization) across the entire run.
  - Periodic resource telemetry (driver/worker RSS, worker thread & child process counts, host RAM
    and load average, plus optional GPU utilization via ``nvidia-smi``).

Usage example:
    python scripts/profile_dask_run.py \\
        --profile-out /tmp/dask_profile/run_w2 \\
        -- \\
        --config_name sift_front_end.yaml \\
        --loader olsson \\
        --dataset_dir tests/data/set1_lund_door \\
        --num_workers 2 \\
        --threads_per_worker 1 \\
        --worker_memory_limit 4GB \\
        --dashboard_port :0 \\
        --output_root /tmp/dask_profile/run_w2/gtsfm_out
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import psutil


class StageRecord(NamedTuple):
    """Wall-clock timing record for a single pipeline stage."""

    name: str
    start_ts: float
    end_ts: float
    duration_sec: float


class WorkerSnapshot(NamedTuple):
    """Process-level snapshot of a single Dask worker."""

    worker: str
    pid: int
    num_threads: int
    num_children: int
    rss_mb: float
    vms_mb: float
    torch_loaded: bool
    inductor_loaded: bool


class ResourceSample(NamedTuple):
    """Periodic host and process-tree resource measurement."""

    elapsed_sec: float
    driver_rss_mb: float
    children_rss_mb: float
    total_tree_rss_mb: float
    driver_threads: int
    child_processes: int
    total_child_threads: int
    host_mem_used_gb: float
    host_mem_avail_gb: float
    load_avg_1m: float
    gpu_util_pct: Optional[float]
    gpu_mem_used_mb: Optional[float]


def _collect_worker_snapshot() -> dict[str, Any]:
    """Collect process metrics inside a Dask worker."""
    proc = psutil.Process()
    children = proc.children(recursive=True)
    mem = proc.memory_info()
    return {
        "pid": os.getpid(),
        "num_threads": proc.num_threads(),
        "num_children": len(children),
        "rss_mb": round(mem.rss / 1e6, 2),
        "vms_mb": round(mem.vms / 1e6, 2),
        "torch_loaded": "torch" in sys.modules,
        "inductor_loaded": "torch._inductor" in sys.modules,
    }


def _sample_gpu_once(timeout_sec: float = 1.0) -> tuple[Optional[float], Optional[float], bool]:
    """Query GPU utilization and VRAM via nvidia-smi with a strict timeout.

    Args:
        timeout_sec: Maximum seconds to wait for nvidia-smi before disabling sampling.

    Returns:
        Tuple of (gpu_util_pct, gpu_mem_used_mb, ok).
    """
    if shutil.which("nvidia-smi") is None:
        return None, None, False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        util_str, mem_str = [part.strip() for part in first_line.split(",")[:2]]
        return float(util_str), float(mem_str), True
    except Exception:
        return None, None, False


class ResourceMonitor:
    """Background thread sampling process-tree RSS, threads, host memory, and optional GPU load."""

    def __init__(self, interval_sec: float = 0.5, sample_gpu: bool = False) -> None:
        """Initialize the resource monitor.

        Args:
            interval_sec: Seconds between telemetry samples.
            sample_gpu: Whether to attempt nvidia-smi GPU polling.
        """
        self._interval_sec = max(0.1, interval_sec)
        self._sample_gpu = sample_gpu
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.perf_counter()
        self.samples: list[ResourceSample] = []

    def start(self) -> None:
        """Start background resource sampling."""
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gtsfm-profile-monitor")
        self._thread.start()

    def stop(self) -> None:
        """Stop background sampling and wait briefly for thread exit."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        proc = psutil.Process()
        gpu_enabled = self._sample_gpu
        while not self._stop.is_set():
            try:
                driver_rss = proc.memory_info().rss / 1e6
                driver_threads = proc.num_threads()
                children = proc.children(recursive=True)
                child_rss = 0.0
                child_threads = 0
                alive_children = 0
                for child in children:
                    try:
                        child_rss += child.memory_info().rss / 1e6
                        child_threads += child.num_threads()
                        alive_children += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                vm = psutil.virtual_memory()
                load_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
                gpu_util: Optional[float] = None
                gpu_mem: Optional[float] = None
                if gpu_enabled:
                    gpu_util, gpu_mem, ok = _sample_gpu_once(timeout_sec=1.0)
                    if not ok:
                        gpu_enabled = False
                self.samples.append(
                    ResourceSample(
                        elapsed_sec=round(time.perf_counter() - self._t0, 3),
                        driver_rss_mb=round(driver_rss, 2),
                        children_rss_mb=round(child_rss, 2),
                        total_tree_rss_mb=round(driver_rss + child_rss, 2),
                        driver_threads=driver_threads,
                        child_processes=alive_children,
                        total_child_threads=child_threads,
                        host_mem_used_gb=round(vm.used / 1e9, 3),
                        host_mem_avail_gb=round(vm.available / 1e9, 3),
                        load_avg_1m=round(load_1m, 2),
                        gpu_util_pct=gpu_util,
                        gpu_mem_used_mb=gpu_mem,
                    )
                )
            except Exception:
                pass
            self._stop.wait(self._interval_sec)


class StageTimer:
    """Thread-safe recorder for named wall-clock stages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: list[StageRecord] = []

    def record(self, name: str, start_ts: float, end_ts: float) -> None:
        """Append a completed stage timing record.

        Args:
            name: Descriptive stage identifier.
            start_ts: Start timestamp (``time.perf_counter()``).
            end_ts: End timestamp (``time.perf_counter()``).
        """
        with self._lock:
            self.records.append(
                StageRecord(name=name, start_ts=start_ts, end_ts=end_ts, duration_sec=end_ts - start_ts)
            )

    def wrap_callable(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap a callable to record its wall-clock execution time.

        Args:
            name: Stage name recorded for each call.
            fn: Callable to instrument.

        Returns:
            Instrumented wrapper callable.
        """

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.record(name, t0, time.perf_counter())

        return _wrapped


def _task_prefix(key: Any) -> str:
    """Extract a clean human-readable task prefix from a Dask task key.

    Args:
        key: Dask task key (string or tuple).

    Returns:
        Normalized task function prefix.
    """
    if isinstance(key, tuple) and key:
        key = key[0]
    key_str = str(key)
    # Strip trailing hash or index tokens like -a1b2c3d4... or -12
    parts = key_str.split("-")
    if len(parts) >= 2 and (len(parts[-1]) >= 8 or parts[-1].isdigit()):
        return "-".join(parts[:-1])
    return key_str


def _summarize_task_stream(task_stream: list[dict[str, Any]], wall_span_sec: float) -> dict[str, Any]:
    """Aggregate raw Dask task-stream events into per-prefix and action summaries.

    Args:
        task_stream: Output of ``client.get_task_stream(plot=False)``.
        wall_span_sec: Total wall-clock duration covered by the stream.

    Returns:
        Structured dictionary with global totals, per-prefix stats, per-worker stats, and slowest tasks.
    """
    action_totals: dict[str, float] = defaultdict(float)
    action_counts: dict[str, int] = defaultdict(int)
    per_prefix: dict[str, dict[str, Any]] = {}
    per_worker: dict[str, dict[str, Any]] = {}
    slowest_tasks: list[dict[str, Any]] = []

    min_start: Optional[float] = None
    max_stop: Optional[float] = None

    for ev in task_stream:
        key = ev.get("key", "")
        prefix = _task_prefix(key)
        worker = str(ev.get("worker", "unknown"))
        nbytes = int(ev.get("nbytes") or 0)
        startstops = ev.get("startstops", [])

        p_entry = per_prefix.setdefault(
            prefix,
            {
                "count": 0,
                "compute_sec": 0.0,
                "transfer_sec": 0.0,
                "deserialize_sec": 0.0,
                "other_sec": 0.0,
                "total_sec": 0.0,
                "max_task_sec": 0.0,
                "nbytes_total": 0,
            },
        )
        p_entry["count"] += 1
        p_entry["nbytes_total"] += nbytes

        w_entry = per_worker.setdefault(
            worker,
            {"task_count": 0, "compute_sec": 0.0, "transfer_sec": 0.0, "deserialize_sec": 0.0, "other_sec": 0.0},
        )
        w_entry["task_count"] += 1

        task_total = 0.0
        task_compute = 0.0
        task_transfer = 0.0
        task_deserialize = 0.0

        for ss in startstops:
            action = str(ss.get("action", "other"))
            start = float(ss.get("start", 0.0))
            stop = float(ss.get("stop", 0.0))
            dur = max(0.0, stop - start)
            if start > 0:
                min_start = start if min_start is None else min(min_start, start)
            if stop > 0:
                max_stop = stop if max_stop is None else max(max_stop, stop)

            action_totals[action] += dur
            action_counts[action] += 1
            task_total += dur

            if action == "compute":
                p_entry["compute_sec"] += dur
                w_entry["compute_sec"] += dur
                task_compute += dur
            elif action == "transfer":
                p_entry["transfer_sec"] += dur
                w_entry["transfer_sec"] += dur
                task_transfer += dur
            elif action == "deserialize":
                p_entry["deserialize_sec"] += dur
                w_entry["deserialize_sec"] += dur
                task_deserialize += dur
            else:
                p_entry["other_sec"] += dur
                w_entry["other_sec"] += dur

        p_entry["total_sec"] += task_total
        if task_total > p_entry["max_task_sec"]:
            p_entry["max_task_sec"] = task_total

        slowest_tasks.append(
            {
                "key": str(key),
                "prefix": prefix,
                "worker": worker,
                "total_sec": round(task_total, 4),
                "compute_sec": round(task_compute, 4),
                "transfer_sec": round(task_transfer, 4),
                "deserialize_sec": round(task_deserialize, 4),
                "nbytes": nbytes,
            }
        )

    slowest_tasks.sort(key=lambda x: x["total_sec"], reverse=True)
    stream_span_sec = (max_stop - min_start) if (min_start is not None and max_stop is not None) else 0.0
    n_active_workers = max(1, len(per_worker))
    total_worker_active_sec = sum(action_totals.values())
    capacity_sec = wall_span_sec * n_active_workers if wall_span_sec > 0 else 0.0
    worker_utilization_pct = (100.0 * total_worker_active_sec / capacity_sec) if capacity_sec > 0 else 0.0

    rounded_prefixes = {}
    for pref, stats in sorted(per_prefix.items(), key=lambda kv: -kv[1]["total_sec"]):
        cnt = stats["count"]
        rounded_prefixes[pref] = {
            "count": cnt,
            "compute_sec": round(stats["compute_sec"], 4),
            "transfer_sec": round(stats["transfer_sec"], 4),
            "deserialize_sec": round(stats["deserialize_sec"], 4),
            "other_sec": round(stats["other_sec"], 4),
            "total_sec": round(stats["total_sec"], 4),
            "mean_ms": round(1000.0 * stats["total_sec"] / cnt, 2) if cnt else 0.0,
            "max_ms": round(1000.0 * stats["max_task_sec"], 2),
            "nbytes_total": stats["nbytes_total"],
        }

    rounded_workers = {
        w: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}
        for w, stats in sorted(per_worker.items())
    }

    return {
        "total_tasks": len(task_stream),
        "wall_span_sec": round(wall_span_sec, 4),
        "task_stream_span_sec": round(stream_span_sec, 4),
        "active_workers_seen": len(per_worker),
        "worker_utilization_pct_of_run_wall": round(worker_utilization_pct, 2),
        "action_totals_sec": {k: round(v, 4) for k, v in sorted(action_totals.items())},
        "action_counts": dict(sorted(action_counts.items())),
        "per_prefix": rounded_prefixes,
        "per_worker": rounded_workers,
        "top_25_slowest_tasks": slowest_tasks[:25],
    }


def _collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Collect hardware, OS, Git SHA, and key library versions.

    Args:
        repo_root: Path to the GTSfM git repository root.

    Returns:
        Dictionary of environment metadata.
    """
    pkg_versions: dict[str, str] = {}
    for pkg in ("torch", "torchvision", "dask", "distributed", "gtsam", "numpy", "opencv-python", "hydra-core"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass

    vm = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": sys.version.replace("\n", " "),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_avail_start_gb": round(vm.available / 1e9, 2),
        "load_avg_start": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else [],
        "git_sha": git_sha,
        "packages": pkg_versions,
        "env_overrides": {
            k: os.environ.get(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "TORCHINDUCTOR_COMPILE_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENCV_FOR_THREADS_NUM",
                "DASK_DISTRIBUTED__DIAGNOSTICS__NVML",
            )
            if k in os.environ
        },
    }


def _apply_cache_root(cache_root: str) -> None:
    """Redirect GTSfM frontend/two-view disk cachers to an isolated directory.

    Args:
        cache_root: Directory to use as ``CACHE_ROOT_PATH`` for all cachers.
    """
    cache_path = Path(cache_root)
    cache_path.mkdir(parents=True, exist_ok=True)
    for mod_name in (
        "gtsfm.frontend.cacher.global_descriptor_cacher",
        "gtsfm.frontend.cacher.detector_descriptor_cacher",
        "gtsfm.frontend.cacher.matcher_cacher",
        "gtsfm.two_view_estimator_cacher",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                import importlib

                mod = importlib.import_module(mod_name)
            except Exception:
                continue
        if hasattr(mod, "CACHE_ROOT_PATH"):
            setattr(mod, "CACHE_ROOT_PATH", cache_path)


def _register_cache_root_plugin(client: Any, cache_root: Path) -> None:
    """Register a Dask WorkerPlugin that redirects cacher disk storage on every worker.

    Args:
        client: Active Dask distributed client.
        cache_root: Isolated cache root directory shared by driver and workers.
    """
    from distributed.diagnostics.plugin import WorkerPlugin

    cache_root_str = str(cache_root.resolve())
    _apply_cache_root(cache_root_str)

    class _CacheRootPlugin(WorkerPlugin):
        name = "gtsfm-profile-cache-root"

        def __init__(self, root: str) -> None:
            self._root = root

        def setup(self, worker: Any) -> None:
            _apply_cache_root(self._root)

    client.register_plugin(_CacheRootPlugin(cache_root_str))


def parse_profiler_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Parse harness options separately from forwarded GtsfmRunner arguments.

    Args:
        argv: Raw CLI argument list (excluding program name).

    Returns:
        Tuple of (profiler_namespace, runner_args).
    """
    parser = argparse.ArgumentParser(description="Profile a GTSfM Dask run end-to-end.")
    parser.add_argument(
        "--profile-out",
        type=Path,
        required=True,
        help="Directory where profile_summary.json, task_stream.json, and copied Dask reports are written.",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="Optional isolated cache directory for GTSfM frontend/two-view cachers (both driver and workers).",
    )
    parser.add_argument(
        "--sample-interval-sec",
        type=float,
        default=0.5,
        help="Resource monitor polling interval in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--sample-gpu",
        action="store_true",
        help="Attempt nvidia-smi polling with a 1s timeout (auto-disables if unavailable).",
    )
    parser.add_argument(
        "--save-raw-task-stream",
        action="store_true",
        help="Write the full raw Dask task stream events to task_stream.json.",
    )

    if "--" in argv:
        split_idx = argv.index("--")
        return parser.parse_args(argv[:split_idx]), argv[split_idx + 1 :]
    return parser.parse_known_args(argv)


def run_profiled_gtsfm(argv: list[str]) -> int:
    """Execute a profiled GTSfM run and persist structured telemetry.

    Args:
        argv: CLI arguments (profiler options followed by ``--`` and GtsfmRunner args).

    Returns:
        Process exit code (0 on success).
    """
    proc_t0 = time.perf_counter()
    prof_args, runner_args = parse_profiler_args(argv)
    prof_out: Path = prof_args.profile_out.resolve()
    prof_out.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent.parent
    stages = StageTimer()
    monitor = ResourceMonitor(interval_sec=prof_args.sample_interval_sec, sample_gpu=prof_args.sample_gpu)
    monitor.start()

    # Stage 1: Import gtsfm.runner separately from gtsfm.scene_optimizer
    t_imp0 = time.perf_counter()
    import gtsfm
    from gtsfm.runner import GtsfmRunner, _shutdown_dask_client

    stages.record("import_gtsfm_runner", t_imp0, time.perf_counter())
    gtsfm_repo_root = Path(gtsfm.__file__).resolve().parent.parent
    env_meta = _collect_environment_metadata(gtsfm_repo_root if (gtsfm_repo_root / ".git").exists() else repo_root)

    # Stage 2: Initialize runner argparser
    t_init0 = time.perf_counter()
    runner = GtsfmRunner(override_args=runner_args)
    stages.record("runner_init", t_init0, time.perf_counter())

    # Stage 3: Spin up Dask cluster + Client
    t_cluster0 = time.perf_counter()
    client = runner._create_dask_client()
    stages.record("dask_cluster_spinup", t_cluster0, time.perf_counter())

    import gtsfm.scene_optimizer as scene_opt_mod

    workers_pre: list[WorkerSnapshot] = []
    workers_post: list[WorkerSnapshot] = []
    task_stream: list[dict[str, Any]] = []
    scatter_events: list[dict[str, Any]] = []
    scene_wall_sec = 0.0
    run_error: Optional[str] = None

    try:
        t_snap0 = time.perf_counter()
        raw_pre = client.run(_collect_worker_snapshot)
        workers_pre = [WorkerSnapshot(worker=w, **vals) for w, vals in sorted(raw_pre.items())]
        stages.record("worker_snapshot_pre", t_snap0, time.perf_counter())

        if prof_args.cache_root is not None:
            t_cache0 = time.perf_counter()
            _register_cache_root_plugin(client, prof_args.cache_root)
            stages.record("register_cache_root_plugin", t_cache0, time.perf_counter())

        # Instrument driver-side client.scatter calls to measure model/data scatter overhead
        orig_scatter = client.scatter

        def _timed_scatter(data: Any, *args: Any, **kwargs: Any) -> Any:
            t_s0 = time.perf_counter()
            res = orig_scatter(data, *args, **kwargs)
            dt = time.perf_counter() - t_s0
            obj_type = type(data).__name__
            if isinstance(data, list) and len(data) == 1:
                obj_type = f"list[{type(data[0]).__name__}]"
            scatter_events.append(
                {
                    "obj_type": obj_type,
                    "broadcast": bool(kwargs.get("broadcast", False)),
                    "hash": kwargs.get("hash", True),
                    "duration_sec": round(dt, 4),
                }
            )
            return res

        client.scatter = _timed_scatter  # type: ignore[method-assign]

        # Ensure dask_reports/ exists in CWD for SceneOptimizer performance_report calls
        (Path.cwd() / "dask_reports").mkdir(parents=True, exist_ok=True)

        # Stage 4: Construct SceneOptimizer (Hydra compose + instantiate)
        t_cons0 = time.perf_counter()
        runner.scene_optimizer = runner._construct_scene_optimizer()
        stages.record("scene_optimizer_construct", t_cons0, time.perf_counter())

        if runner._io_worker is not None:
            runner.scene_optimizer.loader._input_worker = runner._io_worker
            runner.scene_optimizer.cluster_optimizer._output_worker = runner._io_worker

        so = runner.scene_optimizer
        # Patch class/module methods (NEVER instance __dict__) so objects pickled by Dask
        # (loader, correspondence_generator, image_pairs_generator) remain 100% clean.
        patches: list[tuple[Any, str, Any, bool]] = []

        def _patch(target_obj: Any, attr_name: str, stage_name: str) -> None:
            if not hasattr(target_obj, attr_name):
                return
            in_own_dict = attr_name in getattr(target_obj, "__dict__", {})
            orig_attr = getattr(target_obj, attr_name)
            patches.append((target_obj, attr_name, orig_attr, in_own_dict))
            setattr(target_obj, attr_name, stages.wrap_callable(stage_name, orig_attr))

        _patch(type(so), "_run_retriever", "stage_retrieval_total")
        _patch(type(so.loader), "get_all_descriptor_image_batches_as_futures", "stage_retrieval_submit_image_batches")
        _patch(type(so.image_pairs_generator), "run", "stage_retrieval_image_pairs_generator")
        _patch(type(so.image_pairs_generator._retriever), "get_image_pairs", "stage_retrieval_similarity_and_pairs")
        _patch(type(so.loader), "get_image_futures", "stage_loader_get_image_futures")
        _patch(type(so.loader), "get_one_view_data_dict", "stage_loader_get_one_view_data_dict")
        _patch(type(so.graph_partitioner), "run", "stage_graph_partitioning")
        _patch(scene_opt_mod, "verify_visibility_graph", "stage_global_two_view_verification")
        _patch(scene_opt_mod, "get_2d_tracks", "stage_global_2d_tracks")
        _patch(scene_opt_mod, "save_metrics_reports", "stage_save_metrics_reports")
        _patch(scene_opt_mod, "create_v_corr_idxs", "stage_global_two_view_inline")
        _patch(scene_opt_mod, "create_v_corr_idxs_futures", "stage_global_two_view_futures")

        corr_gen = getattr(so.cluster_optimizer, "correspondence_generator", None)
        if corr_gen is not None:
            _patch(type(corr_gen), "generate_correspondences_futures", "stage_global_correspondence_futures")
            _patch(type(corr_gen), "generate_correspondences", "stage_global_correspondence_inline")

        # Run SceneOptimizer while capturing exact wall window for Dask task stream
        wall_epoch_start = time.time()
        t_run0 = time.perf_counter()
        try:
            so.run(client)
        finally:
            scene_wall_sec = time.perf_counter() - t_run0
            wall_epoch_stop = time.time()
            stages.record("scene_optimizer_run_total", t_run0, t_run0 + scene_wall_sec)
            for target_obj, attr_name, orig_attr, in_own_dict in reversed(patches):
                if in_own_dict:
                    setattr(target_obj, attr_name, orig_attr)
                else:
                    delattr(target_obj, attr_name)

        # Pull full task stream from scheduler before shutdown
        t_ts0 = time.perf_counter()
        task_stream = client.get_task_stream(start=wall_epoch_start - 1.0, stop=wall_epoch_stop + 1.0, plot=False)
        stages.record("collect_task_stream", t_ts0, time.perf_counter())

        raw_post = client.run(_collect_worker_snapshot)
        workers_post = [WorkerSnapshot(worker=w, **vals) for w, vals in sorted(raw_post.items())]
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        t_shut0 = time.perf_counter()
        _shutdown_dask_client(client)
        stages.record("dask_cluster_shutdown", t_shut0, time.perf_counter())
        monitor.stop()

        total_wall_sec = time.perf_counter() - proc_t0
        task_summary = _summarize_task_stream(task_stream, wall_span_sec=scene_wall_sec)

        # Copy Dask HTML reports generated in CWD/dask_reports if present
        copied_reports: list[str] = []
        for report_name in ("retriever.html", "scene-optimizer.html"):
            src = Path.cwd() / "dask_reports" / report_name
            if src.is_file():
                dst = prof_out / report_name
                shutil.copy2(src, dst)
                copied_reports.append(str(dst))

        peak_tree_rss_mb = max((s.total_tree_rss_mb for s in monitor.samples), default=0.0)
        peak_driver_rss_mb = max((s.driver_rss_mb for s in monitor.samples), default=0.0)
        peak_children_rss_mb = max((s.children_rss_mb for s in monitor.samples), default=0.0)
        max_child_procs = max((s.child_processes for s in monitor.samples), default=0)
        max_child_threads = max((s.total_child_threads for s in monitor.samples), default=0)

        summary = {
            "metadata": env_meta,
            "runner_args": runner_args,
            "error": run_error,
            "total_wall_sec": round(total_wall_sec, 4),
            "scene_optimizer_wall_sec": round(scene_wall_sec, 4),
            "stages": [
                {
                    "name": rec.name,
                    "duration_sec": round(rec.duration_sec, 4),
                    "pct_of_total_wall": round(100.0 * rec.duration_sec / total_wall_sec, 2) if total_wall_sec else 0.0,
                }
                for rec in stages.records
            ],
            "workers_pre": [dataclasses.asdict(w) if dataclasses.is_dataclass(w) else w._asdict() for w in workers_pre],
            "workers_post": [
                dataclasses.asdict(w) if dataclasses.is_dataclass(w) else w._asdict() for w in workers_post
            ],
            "scatter_events": scatter_events,
            "dask_task_stream_summary": task_summary,
            "resource_summary": {
                "num_samples": len(monitor.samples),
                "peak_total_tree_rss_mb": round(peak_tree_rss_mb, 2),
                "peak_driver_rss_mb": round(peak_driver_rss_mb, 2),
                "peak_children_rss_mb": round(peak_children_rss_mb, 2),
                "max_child_processes": max_child_procs,
                "max_child_threads": max_child_threads,
                "min_host_mem_avail_gb": round(min((s.host_mem_avail_gb for s in monitor.samples), default=0.0), 3),
                "mean_load_avg_1m": (
                    round(sum(s.load_avg_1m for s in monitor.samples) / len(monitor.samples), 2)
                    if monitor.samples
                    else 0.0
                ),
            },
            "resource_samples": [s._asdict() for s in monitor.samples],
            "copied_dask_reports": copied_reports,
        }

        summary_path = prof_out / "profile_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if prof_args.save_raw_task_stream:
            (prof_out / "task_stream.json").write_text(json.dumps(task_stream, default=str) + "\n", encoding="utf-8")

        print(f"\n=== GTSfM Dask Profile Summary ({summary_path}) ===", flush=True)
        print(f"Total wall: {total_wall_sec:.2f}s | SceneOptimizer: {scene_wall_sec:.2f}s", flush=True)
        print(
            f"Dask tasks: {task_summary['total_tasks']} | "
            f"compute={task_summary['action_totals_sec'].get('compute', 0.0):.2f}s "
            f"transfer={task_summary['action_totals_sec'].get('transfer', 0.0):.2f}s "
            f"deserialize={task_summary['action_totals_sec'].get('deserialize', 0.0):.2f}s",
            flush=True,
        )
        print(
            f"Peak RSS (driver+workers): {peak_tree_rss_mb:.1f} MB "
            f"(driver={peak_driver_rss_mb:.1f} MB, children={peak_children_rss_mb:.1f} MB, "
            f"max_child_procs={max_child_procs}, max_child_threads={max_child_threads})",
            flush=True,
        )
        for rec in stages.records:
            print(
                f"  {rec.name:40s} {rec.duration_sec:8.3f}s ({100.0 * rec.duration_sec / total_wall_sec:5.1f}%)",
                flush=True,
            )

    return 0


def main() -> None:
    """CLI entry point."""
    sys.exit(run_profiled_gtsfm(sys.argv[1:]))


if __name__ == "__main__":
    main()
