#!/usr/bin/env python3
"""Score a submission on a whole grid of cells (spec §10): task × robot × budget K × training seed.

Each cell is one call of the sealed `standard_bench.evaluate.evaluate()`, exactly as scripts/evaluate.py
makes it. The grid folder is <data disk>/submissions/<method>/grid_<UTC>/ (shared by everyone; --out to
change). Results go to <grid>/<task>__<robot>__K<K>__seed<s>/ (run.json, episodes.jsonl, summary.json),
and <grid>/grid.json records the submission, the manifest hash and every cell's state. Summarize with
scripts/summarize_grid.py.

The checkpoint per cell comes from --checkpoint-template, with {task} (folder-safe: / -> __), {robot},
{K} (none on the Panda) and {seed}. Every placeholder is optional: leave out {task} when one model serves
every task (practice_scope: all_tasks). Without a template every cell gets checkpoint None.

  /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/evaluate_grid.py \
      --submission my_method/submission.yaml --checkpoint-template 'ckpts/{robot}/K{K}_seed{seed}.pt'

Scoreboard: a grid is logged unless it is a test run (--limit, --allow-unsealed or --no-log). A grid that will
be logged refuses to start unless the method folder (the submission's workdir) is committed in git with no
uncommitted changes; the commit is recorded in grid.json, and --resume refuses if the folder has moved off it.
Test runs may use uncommitted code. When every cell is done, the grid adds itself to the scoreboard
(scripts/scoreboard.py, which logs what it is given). --version and --note name the row; --board picks another board.

Resume an interrupted grid (cells with a summary.json are skipped):
  ... scripts/evaluate_grid.py --resume /mnt/data-hdd/cross_robot_real2sim_data/submissions/my_method/grid_<UTC>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scoreboard
import subprocess
os.environ.setdefault("MUJOCO_GL", "egl")

SOURCE_ROBOT = "panda"


def slug(task: str) -> str:
    return task.replace("/", "__")


def cell_name(cell: dict) -> str:
    k = "none" if cell["budget"] is None else cell["budget"]
    return f"{slug(cell['task'])}__{cell['robot']}__K{k}__seed{cell['seed']}"


def checkpoint_for(template: str | None, cell: dict) -> str | None:
    if not template:
        return None
    k = "none" if cell["budget"] is None else cell["budget"]
    return template.format(task=slug(cell["task"]), robot=cell["robot"], K=k, seed=cell["seed"])


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_cell(job: dict) -> dict:
    """One cell, in a worker process."""
    from cross_robot_real2sim.standard_bench.episode import Submission
    from cross_robot_real2sim.standard_bench.evaluate import evaluate

    cell, out = job["cell"], Path(job["out"])
    try:
        summary = evaluate(cell["task"], cell["robot"], Submission.load(job["submission"]), job["checkpoint"],
                           cell["seed"], cell["budget"], out_dir=out, videos=job["videos"], limit=job["limit"],
                           log=lambda *_: None, allow_unsealed=job["allow_unsealed"])
        return dict(name=cell_name(cell), ok=True, held_success_rate=summary["held_success_rate"],
                    sealed=summary["sealed"])
    except Exception as error:  # one failed cell must not stop the grid
        return dict(name=cell_name(cell), ok=False, error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(limit=5))


def method_git(workdir: str) -> dict:
    """The method folder's git state: HEAD commit, the folder inside its repo, uncommitted changes."""
    def git(*args):
        out = subprocess.run(["git", "-C", workdir, *args], capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(out.stderr.strip())
        return out.stdout.strip()
    try:
        top = git("rev-parse", "--show-toplevel")
        dirty = git("status", "--porcelain", "--untracked-files=all", "--", ".")
        return dict(in_git=bool(git("ls-files", "--", ".")), repo=top, commit=git("rev-parse", "HEAD"),
                    folder=str(Path(workdir).resolve().relative_to(Path(top).resolve())),
                    uncommitted_changes=bool(dirty), changed_files=dirty.splitlines()[:20])
    except (RuntimeError, ValueError) as error:
        return dict(in_git=False, error=str(error))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submission", help="the method's submission.yaml (not needed with --resume)")
    parser.add_argument("--checkpoint-template", default=None,
                        help="e.g. ckpts/{robot}/K{K}_seed{seed}.pt; {task} is optional (one model for all tasks)")
    parser.add_argument("--tasks", nargs="*", default=None, help="default: every task in the manifest")
    parser.add_argument("--robots", nargs="*", default=None, help="default: panda ur5e gr1_fixed")
    parser.add_argument("--budgets", nargs="*", type=int, default=None,
                        help="K values for the target robots (default: all of 0 10 20 50 100); the Panda runs once per seed")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2], help="training seeds")
    parser.add_argument("--jobs", type=int, default=1, help="cells run in parallel (each loads the policy)")
    parser.add_argument("--out", default=None, help="grid folder (default <data disk>/submissions/<method>/grid_<UTC>)")
    parser.add_argument("--resume", default=None, help="an existing grid folder: run only unfinished cells")
    parser.add_argument("--videos", type=int, default=0, help="GIFs of the first N episodes per cell")
    parser.add_argument("--limit", type=int, default=None, help="only the first N starts per cell (testing)")
    parser.add_argument("--allow-unsealed", action="store_true", help="development run (results sealed: false)")
    parser.add_argument("--version", default=None, help="scoreboard row name (default <method>@<commit>)")
    parser.add_argument("--note", default=None, help="scoreboard note: what changed in this version")
    parser.add_argument("--no-log", action="store_true", help="test run: not logged, may use uncommitted code")
    parser.add_argument("--board", default=None, help="scoreboard folder (default <data disk>/scoreboard)")
    args = parser.parse_args()
    import scoreboard

    from cross_robot_real2sim.standard_bench import manifest, runtime as rt
    from cross_robot_real2sim.standard_bench.episode import Submission
    from cross_robot_real2sim.standard_bench.evaluate import K_VALUES

    seal = manifest.verify()
    if args.resume:
        grid_dir = Path(args.resume)
        grid = json.loads((grid_dir / "grid.json").read_text())
        submission_path = grid["submission_path"]
        if sha256(submission_path) != grid["submission_sha256"]:
            sys.exit(f"refused: {submission_path} changed since this grid started")
        if seal.get("sha256") != grid["manifest_sha256"]:
            sys.exit("refused: the benchmark manifest changed since this grid started")
        cells, template = grid["cells"], grid["checkpoint_template"]
        limit, videos, allow_unsealed = grid["limit"], grid["videos"], grid["allow_unsealed"]
    else:
        if not args.submission:
            parser.error("--submission is required (or --resume)")
        submission = Submission.load(args.submission)
        submission_path = submission.path
        budgets = args.budgets if args.budgets is not None else list(K_VALUES)
        bad = [k for k in budgets if k not in K_VALUES]
        if bad:
            parser.error(f"budgets must be in {K_VALUES}, got {bad}")
        known = manifest.load_cells()
        tasks = args.tasks or sorted({c["task"] for c in known}, key=[c["task"] for c in known].index)
        robots = args.robots or ["panda", "ur5e", "gr1_fixed"]
        cells = []
        for task in tasks:
            for robot in robots:
                if dict(task=task, robot=robot) not in known:
                    parser.error(f"({task}, {robot}) is not a benchmark cell")
                for budget in ([None] if robot == SOURCE_ROBOT else budgets):
                    for seed in args.seeds:
                        cells.append(dict(task=task, robot=robot, budget=budget, seed=seed))
        template, limit, videos, allow_unsealed = args.checkpoint_template, args.limit, args.videos, args.allow_unsealed
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        grid_dir = Path(args.out or rt.DATA_ROOT / "submissions" / submission.method / f"grid_{stamp}")
        if grid_dir.exists():
            sys.exit(f"refused: {grid_dir} already exists (use --resume)")
        grid = dict(method=submission.method, submission=submission.record(), submission_path=submission_path,
                    submission_sha256=sha256(submission_path), manifest_sha256=seal.get("sha256"),
                    manifest_ok=seal["ok"], started_utc=stamp, checkpoint_template=template, limit=limit,
                    videos=videos, allow_unsealed=allow_unsealed, cells=cells, status={},
                    method_git=method_git(submission.record()["workdir"]))
    log = grid.setdefault("scoreboard", dict(version=None, note="", no_log=False, board=None))
    for key, value in (("version", args.version), ("note", args.note), ("board", args.board)):
        if value is not None:
            log[key] = value
    if args.no_log or limit or allow_unsealed:
        log["no_log"] = True
    if not log["no_log"]:  # the one check on the method's code: committed, and still at the recorded commit
        workdir = grid["submission"]["workdir"]
        recorded, now = grid.get("method_git") or {}, method_git(workdir)
        if not now.get("in_git"):
            sys.exit(f"refused: the method folder {workdir} is not in git. Commit it first "
                     "(or make this a test run with --limit or --no-log; test runs are not logged).")
        if now["uncommitted_changes"]:
            sys.exit(f"refused: the method folder {workdir} has uncommitted changes: {now['changed_files']}. Commit "
                     "first (or make this a test run with --limit or --no-log; test runs are not logged).")
        if now["commit"] != recorded.get("commit"):
            sys.exit(f"refused: the method folder moved from commit {str(recorded.get('commit'))[:10]} to "
                     f"{now['commit'][:10]} since this grid started")

    missing = sorted({p for c in cells if (p := checkpoint_for(template, c)) and not Path(p).exists()})
    if missing:
        sys.exit("refused: missing checkpoints:\n  " + "\n  ".join(missing[:50])
                 + (f"\n  … and {len(missing) - 50} more" if len(missing) > 50 else ""))
    if not seal["ok"] and not allow_unsealed:
        sys.exit("refused: benchmark manifest check failed: " + "; ".join(seal["differences"][:10]))

    grid_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for cell in cells:
        out = grid_dir / cell_name(cell)
        if (out / "summary.json").exists():
            continue
        if out.exists():  # an interrupted cell: start it again from scratch
            for f in sorted(out.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
            out.rmdir()
        todo.append(dict(cell=cell, out=str(out), submission=submission_path,
                         checkpoint=checkpoint_for(template, cell), videos=videos, limit=limit,
                         allow_unsealed=allow_unsealed))

    def save() -> None:
        temporary = grid_dir / "grid.json.tmp"
        temporary.write_text(json.dumps(grid, indent=2) + "\n")
        os.replace(temporary, grid_dir / "grid.json")

    save()
    print(f"{grid_dir}: {len(cells)} cells, {len(cells) - len(todo)} done, {len(todo)} to run, {args.jobs} at a time",
          flush=True)
    failed = 0
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, args.jobs), mp_context=context) as pool:
        futures = [pool.submit(run_cell, job) for job in todo]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            grid["status"][result["name"]] = result
            save()
            failed += not result["ok"]
            text = (f"{result['held_success_rate']:.2f}" if result["ok"] else f"FAILED {result['error']}")
            print(f"[{n}/{len(todo)}] {result['name']}: {text}", flush=True)
    print(f"done: {grid_dir} ({failed} failed)")
    if not failed:
        print(f"If this is your final run, send this path to the benchmark owner:\n  {grid_dir.resolve()}")
        if log["no_log"]:
            print("scoreboard: not logged (test run: --limit, --allow-unsealed or --no-log)")
        else:
            print("scoreboard: " + scoreboard.try_add(grid_dir, log["version"], log["note"], log["board"]), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
