"""Keep a pipeline run going until it is complete and verified, then say so.

    python scripts/finish_when_done.py configs/clean_yottixel_1024_64um.yaml

1. Waits for any `screen` session named in --wait-for to end.
2. Reruns the pipeline (memory-bounded tiler) until every patient has a feature
   bag, up to --attempts times. Reruns skip finished work.
3. Checks every bag in the run's `features/` folder: shape (n_tiles, 768), no
   NaN/inf, and the expected number of patients.
4. Writes `<run dir>/DONE.json` only if all of that passed, otherwise
   `<run dir>/FAILED.txt`. Point anything that must wait for the run at DONE.json.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml


def screen_running(name: str) -> bool:
    out = subprocess.run(["screen", "-ls"], capture_output=True, text=True).stdout
    return f".{name}\t" in out or f".{name} " in out


def verify(features: Path, n_patients: int, n_tiles: int) -> list[str]:
    files = sorted(features.glob("*.h5"))
    problems = []
    if len(files) != n_patients:
        problems.append(f"{len(files)} bags, expected {n_patients}")
    for f in files:
        try:
            with h5py.File(f) as h5:
                feats = h5["feats"][:]
            if feats.shape != (n_tiles, 768):
                problems.append(f"{f.name}: shape {feats.shape}")
            elif not np.isfinite(feats).all():
                problems.append(f"{f.name}: non-finite values")
        except Exception as e:  # unreadable or half-written file
            problems.append(f"{f.name}: {e}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--wait-for", default="bounded64")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    pre, pipe = cfg["preprocessing"], cfg["pipeline"]
    run_dir = Path(pre["output_dir"]) / pipe["experiment"] / pipe["run"]
    n_tiles = pipe["sampling"]["n_tiles"]
    with open(pipe["clinical_table"], newline="") as f:
        patients = {(r["hospital"], r["patient_id"]) for r in csv.DictReader(f)}
    done, failed = run_dir / "DONE.json", run_dir / "FAILED.txt"
    done.unlink(missing_ok=True)
    failed.unlink(missing_ok=True)

    def log(msg: str) -> None:
        print(f"{datetime.now():%F %T} {msg}", flush=True)

    while screen_running(args.wait_for):
        time.sleep(30)
    problems = ["not checked"]
    for attempt in range(1, args.attempts + 1):
        problems = verify(run_dir / "features", len(patients), n_tiles)
        if not problems:
            break
        log(f"attempt {attempt}: {len(problems)} problems, e.g. {problems[:2]}; running")
        subprocess.run(
            [sys.executable, "scripts/run_bounded_tiling.py", "--config",
             str(args.config), "preprocess"]
        )
    else:
        problems = verify(run_dir / "features", len(patients), n_tiles)

    if problems:
        failed.write_text("\n".join(problems) + "\n")
        log(f"FAILED: {problems[:3]}")
        sys.exit(1)
    done.write_text(json.dumps({
        "finished": f"{datetime.now():%F %T}",
        "features": str(run_dir / "features"),
        "patients": len(patients),
        "tiles_per_patient": n_tiles,
        "feature_dim": 768,
    }, indent=2))
    log(f"DONE: {done}")


if __name__ == "__main__":
    main()
