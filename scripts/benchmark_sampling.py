"""Time the 8 sampling strategies from scratch on the same slides and computer.

    python scripts/benchmark_sampling.py run --work-dir /tmp/bench          # everything
    python scripts/benchmark_sampling.py run --work-dir /tmp/bench --slides 2 --repeats 1 \
        --methods first_n,yottixel --out-dir /tmp/bench_smoke               # smoke test
    python scripts/benchmark_sampling.py summarize                          # tables

Every (strategy, repeat) is one run in its own process with a brand-new, empty
output folder and tile cache, so nothing is reused: the slides are tiled (and the
tile cache built), then the strategy's pipeline runs through to the sampled
patient features. The steps are timed one by one:

    sample_then_extract (all but conch_kmeans)   tile, combine, sample, extract
    extract_then_sample (conch_kmeans)           tile, extract_slides, combine, sample

(conch_kmeans clusters tile features, so every tile has to be extracted first.)
Model loading is timed separately and is not part of any step. The order of the
strategies is shuffled in every repeat, and the operating-system file cache of the
slide files is dropped before every run (best effort), so no strategy
systematically gets warm files. Load on the machine and GPU state are recorded
around every run.

Results go to `<out-dir>/results.jsonl` (one line per run, resumable) and
`<out-dir>/hardware.json`; `summarize` writes `<out-dir>/summary.md`.
"""

import argparse
import csv
import json
import os
import platform
import random
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("STAMP_DATASET_ROOT", "."))  # dataset folder (set STAMP_DATASET_ROOT)
CLEAN = ROOT / "patient_pipeline" / "sampling_comparison_clean"
TILING = "256um_224px_d82e0c"
STRATEGIES = [
    "first_n",
    "random",
    "spatial",
    "tissue",
    "entropy",
    "texture",
    "yottixel",
    "conch_kmeans",
]
STEP_ORDER = ["tile", "extract_slides", "combine", "sample", "extract"]


# --- one run (worker process) ---------------------------------------------------


def worker(config_path: Path, result_path: Path) -> None:
    import h5py

    from stamp.distributed.workqueue import run_step
    from stamp.preprocessing.data.clinical import load_patients
    from stamp.preprocessing.pipeline.config import StepName
    from stamp.preprocessing.pipeline.plan import (
        ModelLoaders,
        active_steps,
        build_plan,
        layout_for,
        prepare_run,
    )
    from stamp.utils.config import StampConfig

    cfg = StampConfig.model_validate(yaml.safe_load(config_path.read_text()))
    pre, pipe = cfg.preprocessing, cfg.pipeline
    steps = active_steps(pre, pipe)
    out = {"steps": {}, "reports": {}}

    models = ModelLoaders.from_config(pre, pipe)
    t0 = time.perf_counter()
    if StepName.EXTRACT in steps or StepName.EXTRACT_SLIDES in steps:
        models.extractor.get()
    out["model_load_s"] = time.perf_counter() - t0

    patients = load_patients(pipe.clinical_table, pipe.columns, pre.wsi_dir)
    prepare_run(pre, pipe)
    plan = build_plan(pre, pipe, patients, models)

    def cpu_s() -> float:
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    start = time.perf_counter()
    for name in steps:
        c0, w0 = cpu_s(), time.perf_counter()
        report = run_step(plan[name], pipe.coordination)
        out["steps"][str(name)] = {
            "wall_s": time.perf_counter() - w0,
            "cpu_s": cpu_s() - c0,
        }
        out["reports"][str(name)] = {
            "done": report.done,
            "failed": report.failed,
            "missing_inputs": report.missing_inputs,
        }
    out["pipeline_wall_s"] = time.perf_counter() - start
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    try:
        import torch

        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    except Exception:  # noqa: BLE001
        pass

    layout = layout_for(pre, pipe)
    bags = sorted(layout.training_bags.glob("*.h5"))
    shapes = set()
    for bag in bags:
        with h5py.File(bag) as h5:
            shapes.add(tuple(h5["feats"].shape))
    out["bags"] = len(bags)
    out["bag_shapes"] = sorted(map(list, shapes))
    cache = pre.cache_dir
    out["cache_gb"] = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e9
    result_path.write_text(json.dumps(out))


# --- driver ---------------------------------------------------------------------


def machine_state() -> dict:
    load = os.getloadavg()
    me = os.environ.get("USER", "")
    ps = subprocess.run(
        ["ps", "-eo", "user:20,pcpu", "--no-headers"], capture_output=True, text=True
    ).stdout.split("\n")
    others = sum(float(line.split()[1]) for line in ps if line.strip()
                 and line.split()[0] != me)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
    ).stdout.strip()
    users = len(subprocess.run(["who"], capture_output=True, text=True).stdout.splitlines())
    return {"load1": load[0], "other_users_cpu_pct": others, "gpu_util_mem": gpu,
            "logged_in_sessions": users}


class Monitor:
    """While a run is going, every few seconds add up the CPU use of every process
    that is not part of the run, and note any other process on the GPU. A run with
    a busy background is flagged in the summary."""

    def __init__(self, root_pid: int, every_s: float = 10.0) -> None:
        self.root, self.every, self.samples, self.gpu_pids = root_pid, every_s, [], set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            ps = subprocess.run(["ps", "-eo", "pid=,ppid=,pcpu=,etimes="], capture_output=True,
                                text=True).stdout.split("\n")
            rows = [tuple(map(float, line.split())) for line in ps if line.strip()]  # pid, ppid, pcpu, etimes
            parent = {int(p): int(pp) for p, pp, _, _ in rows}

            def in_run(pid: int) -> bool:
                while pid > 1:
                    if pid == self.root:
                        return True
                    pid = parent.get(pid, 1)
                return False

            mine = os.getpid()
            # `ps` reports a young process's CPU over its short life, so skip processes
            # under 30 s old (this monitor's own ps/nvidia-smi would read ~100%)
            self.samples.append(sum(c for p, _, c, age in rows
                                    if age >= 30 and not in_run(int(p)) and int(p) != mine))
            gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                                  "--format=csv,noheader"], capture_output=True,
                                 text=True).stdout.split()
            self.gpu_pids |= {int(g) for g in gpu if g.isdigit() and not in_run(int(g))}

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        return {"background_cpu_pct_max": max(self.samples, default=0.0),
                "background_cpu_pct_mean": statistics.mean(self.samples) if self.samples else 0.0,
                "foreign_gpu_pids": sorted(self.gpu_pids)}


def drop_file_cache(paths: list[Path]) -> None:
    """Ask the OS to forget the cached pages of the slide files (no root needed)."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def hardware(wsi_dir: Path, work_dir: Path) -> dict:
    def sh(cmd: str) -> str:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

    info = {
        "hostname": socket.gethostname(),
        "cpu": sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
        "logical_cpus": os.cpu_count(),
        "cores_sockets": sh("lscpu | grep -E '^(Core|Socket)' | tr -s ' ' | paste -sd' '"),
        "cpu_governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "ram": sh("free -h | awk '/Mem:/{print $2}'"),
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version "
                  "--format=csv,noheader"),
        "os": f"{platform.platform()}",
        "python": platform.python_version(),
        "wsi_storage": sh(f"df -h {wsi_dir} | tail -1 | awk '{{print $1\" (\"$2\")\"}}'"),
        "work_storage": sh(f"df -h {work_dir} | tail -1 | awk '{{print $1\" (\"$2\")\"}}'"),
        "stamp_commit": sh("git rev-parse --short HEAD"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return info


def pick_slides(n: int, seed: int, min_tiles: int) -> list[dict]:
    """n random slides from the clean table, one per patient, each with more than
    `min_tiles` tiles so that the sampler really has to choose."""
    import h5py

    rows = list(csv.DictReader(open(CLEAN / "clinical_table_clean.csv", newline="")))
    rng = random.Random(seed)
    rng.shuffle(rows)
    chosen, patients = [], set()
    for r in rows:
        key = (r["hospital"], r["patient_id"])
        if key in patients:
            continue
        with h5py.File(CLEAN / "shared/tile_positions" / TILING / f"{r['slide_id']}.h5") as h:
            tiles = int(h["coords"].shape[0])
        if tiles > min_tiles:
            patients.add(key)
            chosen.append({**r, "tiles": tiles})
        if len(chosen) == n:
            break
    return chosen


def run_config(strategy: str, n_tiles: int, run_dir: Path, table: Path) -> dict:
    return {
        "preprocessing": {
            "output_dir": str(run_dir / "out"),
            "wsi_dir": str(ROOT / "wsis"),
            "cache_dir": str(run_dir / "tile_cache"),
            "extractor": "conch1_5",
            "device": "cuda",
            "tile_size_px": 224,
            "tile_size_um": 256,
            "max_workers": 8,
            "save_visualisations": False,
        },
        "pipeline": {
            "clinical_table": str(table),
            "experiment": "bench",
            "run": strategy,
            "order": "extract_then_sample" if strategy == "conch_kmeans"
            else "sample_then_extract",
            "sampling": {"strategy": strategy, "n_tiles": n_tiles,
                         "pad_mode": "repeat", "seed": 0},
        },
    }


def run_all(args) -> None:
    out_dir, work_dir = args.out_dir, args.work_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    methods = args.methods.split(",")
    results_file = out_dir / "results.jsonl"
    done = set()
    if results_file.exists():
        for line in results_file.read_text().splitlines():
            r = json.loads(line)
            done.add((r["strategy"], r["repeat"]))

    slides = pick_slides(args.slides, args.seed, args.n_tiles)
    table = out_dir / "slides.csv"
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(slides[0]))
        w.writeheader()
        w.writerows(slides)
    # the pipeline's own table needs only the original columns
    clinical = work_dir / "clinical_table.csv"
    with clinical.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide_id", "label", "patient_id", "hospital"])
        w.writeheader()
        w.writerows({k: s[k] for k in w.fieldnames} for s in slides)
    wsi_files = [p for s in slides for p in (ROOT / "wsis").glob(f"{s['slide_id']}.*")]
    (out_dir / "hardware.json").write_text(
        json.dumps(hardware(ROOT / "wsis", work_dir), indent=2))
    print(f"{len(slides)} slides, tiles: {[s['tiles'] for s in slides]}", flush=True)

    rng = random.Random(args.seed + 1)
    for repeat in range(1, args.repeats + 1):
        order = methods[:]
        rng.shuffle(order)
        for strategy in order:
            if (strategy, repeat) in done:
                continue
            run_dir = work_dir / f"{strategy}_{repeat}"
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True)
            cfg_path = run_dir / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(run_config(strategy, args.n_tiles, run_dir, clinical)))
            drop_file_cache(wsi_files)
            before = machine_state()
            t0 = time.perf_counter()
            with (run_dir / "log.txt").open("w") as log:
                child = subprocess.Popen(
                    [sys.executable, __file__, "worker", str(cfg_path),
                     str(run_dir / "result.json")], stdout=log, stderr=log)
                with Monitor(child.pid) as monitor:
                    child.wait()
                proc = child
            total = time.perf_counter() - t0
            after = machine_state()
            record = {"strategy": strategy, "repeat": repeat, "exit_code": proc.returncode,
                      "process_wall_s": total, "before": before, "after": after,
                      "n_slides": len(slides), "n_tiles": args.n_tiles,
                      **monitor.summary()}
            if (run_dir / "result.json").exists():
                record.update(json.loads((run_dir / "result.json").read_text()))
            with results_file.open("a") as f:
                f.write(json.dumps(record) + "\n")
            steps = {k: round(v["wall_s"], 1) for k, v in record.get("steps", {}).items()}
            print(f"repeat {repeat} {strategy}: exit {proc.returncode}, {total:.0f}s, "
                  f"{steps}, load {before['load1']:.1f}->{after['load1']:.1f}", flush=True)
            if proc.returncode == 0 and not args.keep:
                shutil.rmtree(run_dir, ignore_errors=True)
    summarize(args)


def summarize(args) -> None:
    out_dir = args.out_dir
    runs = [json.loads(line) for line in (out_dir / "results.jsonl").read_text().splitlines()]
    runs = [r for r in runs if r["exit_code"] == 0]
    hw = json.loads((out_dir / "hardware.json").read_text())

    def stat(values):
        m = statistics.mean(values)
        return f"{m:7.1f} ± {statistics.stdev(values):5.1f}" if len(values) > 1 else f"{m:7.1f}"

    lines = ["# Sampling strategy timing", "", "## Computer", ""]
    lines += [f"- {k}: {v}" for k, v in hw.items()]
    first = runs[0]
    lines += ["", f"## Setup: {first['n_slides']} slides, {first['n_tiles']} tiles per patient, "
              f"256 um / 224 px, CONCH 1.5, empty tile cache each run", ""]
    lines += ["Seconds for all slides together (mean ± sd over repeats).", ""]
    cols = STEP_ORDER
    lines += ["| strategy | runs | " + " | ".join(cols) + " | total | sample / slide | peak RAM GB |",
              "|---|---|" + "---|" * (len(cols) + 3)]
    for s in STRATEGIES:
        rs = [r for r in runs if r["strategy"] == s]
        if not rs:
            continue
        cells = []
        for c in cols:
            vals = [r["steps"][c]["wall_s"] for r in rs if c in r["steps"]]
            cells.append(stat(vals) if vals else "–")
        total = [r["pipeline_wall_s"] for r in rs]
        per_slide = [r["steps"]["sample"]["wall_s"] / r["n_slides"] for r in rs]
        lines.append(f"| {s} | {len(rs)} | " + " | ".join(cells) +
                     f" | {stat(total)} | {stat(per_slide)} | "
                     f"{statistics.mean(r['peak_rss_gb'] for r in rs):.1f} |")
    lines += ["", "Model load (not in any step): " +
              stat([r["model_load_s"] for r in runs if r["model_load_s"] > 0.5]) + " s", ""]
    noisy = [r for r in runs if r.get("background_cpu_pct_max", 0) > 100
             or r.get("foreign_gpu_pids")]
    lines.append(f"Runs with a busy background (another process using > 100% CPU in "
                 f"total, or on the GPU, while running): {len(noisy)} of {len(runs)} "
                 f"({', '.join(f'{r['strategy']}#{r['repeat']}' for r in noisy) or 'none'}).")
    shapes = {json.dumps(r["bag_shapes"]) for r in runs}
    lines.append(f"Output bag shapes seen: {', '.join(sorted(shapes))}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["run", "summarize"])
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/sampling_timing"))
    parser.add_argument("--work-dir", type=Path, help="local scratch for the run folders")
    parser.add_argument("--slides", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--n-tiles", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", default=",".join(STRATEGIES))
    parser.add_argument("--keep", action="store_true", help="keep each run's folder")
    args = parser.parse_args()
    if args.action == "run":
        if args.work_dir is None:
            parser.error("--work-dir is required")
        run_all(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
