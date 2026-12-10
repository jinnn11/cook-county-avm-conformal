"""Re-run the whole pipeline on a fresh clone and compare its results with the committed ones.

    uv run python scripts/reproduce.py run DIR       # clone HEAD into DIR (new or empty), then
                                                     # `make setup` and each step of `make all`
    uv run python scripts/reproduce.py compare DIR   # DIR's results vs the cloned commit's;
                                                     # writes results/reproduce.json here

`run` clones the committed HEAD, so uncommitted changes are not part of the run. The clone has no
data/ (it is git-ignored), so `make data` downloads the pinned files again. `run` executes
`make setup` and then each prerequisite of `make all`, in order, with ROBUST=all as `make all`
sets it, and records each step's wall-clock time; a step's output goes to
DIR/logs/reproduce/<step>.log (logs/ is git-ignored). Run it in the background (it takes hours);
a rerun skips the steps already recorded.

`compare` checks every tracked file under results/ of the clone: it must have been rewritten by
the run (modified after the clone) and equal the cloned commit's version byte for byte, except
results/runtime.json, which holds wall-clock times. results/reproduce.json, the record of an
earlier run, is skipped: `compare` writes it, and `make all` never does. For a JSON file that
differs it lists the differing keys. It also lists the other tracked files the run changed (README.md shows the run's
timings; binary figures can differ in metadata). It writes results/reproduce.json in this
repository and copies the clone's results/runtime.json here, so both describe the same run.
Nothing in either file names the clone's location.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    "setup",
    "data",
    "tune",
    "point",
    "intervals",
    "evaluate",
    "robust",
    "figures",
    "demo",
    "report",
)
EXCLUDED = ("results/runtime.json",)  # rewritten by every run, but holds wall-clock times
RECORD = "results/reproduce.json"  # written by `compare`, never by `make all`: not compared


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def all_steps() -> list[str]:
    """`make setup`, then the prerequisites of `make all` as the Makefile lists them."""
    for line in (ROOT / "Makefile").read_text().splitlines():
        if line.startswith("all:") and "=" not in line.split("#", 1)[0]:
            prereq = line.split("#", 1)[0].split(":", 1)[1].split()
            if tuple(["setup", *prereq]) != STEPS:
                raise SystemExit(f"the Makefile's `all` changed: {prereq}")
            return ["setup", *prereq]
    raise SystemExit("no `all:` rule in the Makefile")


def state_path(clone: Path) -> Path:
    return clone / "logs" / "reproduce" / "steps.json"


def machine() -> str:
    """A plain description of this computer, for the README."""
    if sys.platform == "darwin":

        def sysctl(key: str) -> str:
            return subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, check=True
            ).stdout.strip()

        chip = sysctl("machdep.cpu.brand_string")
        cores = int(sysctl("hw.ncpu"))
        memory = int(sysctl("hw.memsize")) / 2**30
        os_name = f"macOS {platform.mac_ver()[0]}"
    else:
        chip = platform.processor() or platform.machine()
        cores = os.cpu_count() or 0
        memory = 0.0
        os_name = f"{platform.system()} {platform.release()}"
    mem = f", {memory:.0f} GB memory" if memory else ""
    return f"{chip}, {cores} cores{mem}, {os_name}; pipeline capped at 5 threads, shared laptop"


def run(clone: Path) -> None:
    clone = clone.resolve()
    state = state_path(clone)
    if state.exists():
        rec = json.loads(state.read_text())
        log(f"resuming the run of commit {rec['commit']}")
    else:
        if clone.exists() and any(clone.iterdir()):
            raise SystemExit(f"{clone} is not empty")
        clone.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", str(ROOT), str(clone)], check=True)
        if (clone / "data").exists():
            raise SystemExit("the clone has a data/ directory")
        time.sleep(1.0)
        cloned_at = time.time()  # files the run writes are newer than this; cloned ones older
        rec = {
            "commit": git(clone, "rev-parse", "--short", "HEAD"),
            "date": date.today().isoformat(),
            "cloned_at": cloned_at,
            "machine": machine(),
            "steps": [],
        }
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps(rec, indent=1) + "\n")
        log(f"cloned commit {rec['commit']}")
    done = {s["target"] for s in rec["steps"]}
    # the clone's make and uv must not see this checkout's environment
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["PATH"] = os.pathsep.join(
        d for d in env.get("PATH", "").split(os.pathsep) if not d.startswith(str(ROOT))
    )
    for step in all_steps():
        if step in done:
            continue
        out = state.parent / f"{step}.log"
        log(f"make {step} (log: {out.name})")
        t0 = time.time()
        with out.open("w") as fh:
            proc = subprocess.run(
                ["make", step, "ROBUST=all"],
                cwd=clone,
                stdout=fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        seconds = round(time.time() - t0, 1)
        if proc.returncode != 0:
            raise SystemExit(f"make {step} failed after {seconds} s (see {out})")
        rec["steps"].append({"target": step, "seconds": seconds})
        state.write_text(json.dumps(rec, indent=1) + "\n")
        log(f"make {step}: {seconds} s")
    log("all steps done")


def json_differences(a: Any, b: Any, path: str = "", out: list[str] | None = None) -> list[str]:
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} (only in one)")
            else:
                json_differences(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            json_differences(x, y, f"{path}/{i}", out)
    elif a != b:
        out.append(path or "/")
    return out


def comparison(clone: Path, cloned_at: float) -> dict[str, Any]:
    """The clone's tracked results files (all but RECORD) against the cloned commit's versions,
    and the other files the run changed. Writes nothing."""
    tracked = [n for n in git(clone, "ls-files", "results").splitlines() if n != RECORD]
    compared, differing, not_rewritten = 0, [], []
    for name in tracked:
        path = clone / name
        if not path.exists() or path.stat().st_mtime <= cloned_at:
            not_rewritten.append(name)
        if name in EXCLUDED:
            continue
        compared += 1
        committed = subprocess.run(
            ["git", "show", f"HEAD:{name}"], cwd=clone, capture_output=True, check=True
        ).stdout
        now = path.read_bytes() if path.exists() else b""
        if now != committed:
            keys = (
                json_differences(json.loads(committed), json.loads(now))
                if name.endswith(".json") and now
                else []
            )
            differing.append({"file": name, "keys": keys[:20], "n_keys": len(keys)})
    status = subprocess.run(  # not git(): stripping would cut the first line's status column
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=clone,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {
        "files_compared": compared,
        "identical": compared - len(differing),
        "differing_files": differing,
        "not_rewritten": not_rewritten,
        "untracked_results_files": sorted(
            line[3:] for line in status if line.startswith("??") and line[3:].startswith("results/")
        ),
        "excluded": list(EXCLUDED),
        "skipped": [RECORD],
        "other_tracked_files_changed": sorted(
            line[3:] for line in status if not line[3:].startswith("results/")
        ),
    }


def compare(clone: Path) -> None:
    clone = clone.resolve()
    rec = json.loads(state_path(clone).read_text())
    steps = [s["target"] for s in rec["steps"]]
    if steps != all_steps():
        raise SystemExit(f"the run is not complete: {steps}")
    cmp = comparison(clone, rec["cloned_at"])
    out = {
        "note": "A fresh clone of the commit below, with no data/, ran `make setup` and then each "
        "step of `make all` (ROBUST=all), timed by scripts/reproduce.py; seconds are wall-clock "
        "and vary between runs. comparison: every tracked results file of that run against the "
        "cloned commit's, byte for byte (runtime.json excluded: wall-clock times; skipped: this "
        "record, which `make all` does not write); not_rewritten lists tracked results files the "
        "run did not write; other_tracked_files_changed lists the other tracked files the run "
        "changed.",
        "written_by": "scripts/reproduce.py",
        "commit": rec["commit"],
        "date": rec["date"],
        "machine": rec["machine"],
        "steps": rec["steps"],
        "total_seconds": round(sum(s["seconds"] for s in rec["steps"]), 1),
        "comparison": cmp,
    }
    target = ROOT / "results" / "reproduce.json"
    target.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    shutil.copyfile(clone / "results" / "runtime.json", ROOT / "results" / "runtime.json")
    log(
        f"{cmp['files_compared']} results files compared, {len(cmp['differing_files'])} differ, "
        f"{len(cmp['not_rewritten'])} not rewritten; other tracked files changed: "
        f"{cmp['other_tracked_files_changed']}"
    )
    log(f"wrote {target.relative_to(ROOT)} and copied the run's results/runtime.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["run", "compare"])
    ap.add_argument("dir", type=Path, help="where the clone goes (new or empty)")
    args = ap.parse_args()
    if args.command == "run":
        run(args.dir)
    else:
        compare(args.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
