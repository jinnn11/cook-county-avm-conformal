"""scripts/reproduce.py's comparison of a fresh clone's results files with the cloned commit's, and
the README's sentence for a run whose files do not all match (scripts/make_report.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

from avmcp.config import ROOT

CLONED_AT = 1_000_000.0  # files older than this came with the clone; newer ones the run wrote
GIT_ENV = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test",
}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


reproduce = load("reproduce")


def write(repo: Path, name: str, text: str, when: float) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (when, when))


def fresh_clone(tmp_path: Path) -> Path:
    """A committed repository as a fresh clone has it: two results files, the timings, the record
    of an earlier run and a README, all older than the clone."""
    repo = tmp_path / "clone"
    files = {
        "results/a.json": {"x": 1},
        "results/b.json": {"y": [1, 2]},
        "results/runtime.json": {"seconds": 1.0},
        "results/reproduce.json": {"commit": "earlier"},
    }
    for name, value in files.items():
        write(repo, name, json.dumps(value) + "\n", CLONED_AT - 10)
    write(repo, "README.md", "readme\n", CLONED_AT - 10)
    env = {**os.environ, **GIT_ENV}
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)
    return repo


def test_a_matching_run_skips_the_record_and_the_timings(tmp_path: Path) -> None:
    repo = fresh_clone(tmp_path)
    write(repo, "results/a.json", '{"x": 1}\n', CLONED_AT + 10)
    write(repo, "results/b.json", '{"y": [1, 2]}\n', CLONED_AT + 10)
    write(repo, "results/runtime.json", '{"seconds": 2.0}\n', CLONED_AT + 10)
    cmp = reproduce.comparison(repo, CLONED_AT)
    assert (cmp["files_compared"], cmp["identical"]) == (2, 2)
    assert cmp["differing_files"] == [] and cmp["not_rewritten"] == []
    assert cmp["excluded"] == ["results/runtime.json"]
    assert cmp["skipped"] == ["results/reproduce.json"]  # `make all` never writes it
    assert cmp["untracked_results_files"] == [] and cmp["other_tracked_files_changed"] == []


def test_differing_unwritten_new_and_other_changed_files_are_listed(tmp_path: Path) -> None:
    repo = fresh_clone(tmp_path)
    write(repo, "results/a.json", '{"x": 2}\n', CLONED_AT + 10)
    write(repo, "results/runtime.json", '{"seconds": 2.0}\n', CLONED_AT + 10)
    write(repo, "results/new.json", "{}\n", CLONED_AT + 10)
    write(repo, "README.md", "readme, regenerated\n", CLONED_AT + 10)
    cmp = reproduce.comparison(repo, CLONED_AT)
    assert cmp["differing_files"] == [{"file": "results/a.json", "keys": ["/x"], "n_keys": 1}]
    assert cmp["not_rewritten"] == ["results/b.json"]
    assert cmp["untracked_results_files"] == ["results/new.json"]
    # README.md is the first line of `git status`, whose status column must survive parsing
    assert cmp["other_tracked_files_changed"] == ["README.md"]


def test_readme_sentence_for_a_run_that_does_not_match() -> None:
    report = load("make_report")
    rep: dict[str, Any] = {
        "comparison": {
            "differing_files": [{"file": "results/a.json"}],
            "not_rewritten": ["results/b.json"],
        }
    }

    def value(path: str, fmt: str = "str") -> str:
        node: Any = rep
        for part in path.split("/"):
            node = node[int(part)] if isinstance(node, list) else node[part]
        return str(node)

    tail = " (`results/reproduce.json` has the details)."
    assert report.run_mismatches(value, rep["comparison"]) == (
        "Results files of that run that differ from the committed ones: `results/a.json`. "
        "Tracked results files the run did not write: `results/b.json`" + tail
    )
    rep["comparison"]["differing_files"] = []
    assert report.run_mismatches(value, rep["comparison"]) == (
        "Tracked results files the run did not write: `results/b.json`" + tail
    )
