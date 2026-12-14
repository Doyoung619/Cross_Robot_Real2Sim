#!/usr/bin/env python3
"""The benchmark scoreboard: one row per evaluated version of a method, with its code commit and its score.

The source of truth is one append-only file, <data disk>/scoreboard/versions.jsonl. Every change (add,
withdraw, restore, note) is a new line; the board is rebuilt from the lines in order, and README.md, chart.png
and board.json next to it are regenerated after every change (never edit them by hand).

scripts/evaluate_grid.py adds a row by itself when a grid finishes with every cell sealed and complete, the
grid is one of the standard tiers below, and the method folder was committed in git (no uncommitted changes)
when the grid started. Everything else is skipped with a reason. The commands are for the exceptions:

  python3 scripts/scoreboard.py add <grid> --version v0 --note "..." [--method-commit SHA]
  python3 scripts/scoreboard.py withdraw <version> --reason "..." [--delete]
  python3 scripts/scoreboard.py restore <version>
  python3 scripts/scoreboard.py note <version> "..."
  python3 scripts/scoreboard.py list | render
  python3 scripts/scoreboard.py quick-command <submission.yaml> '<checkpoint template>'

`add --method-commit` is for grids whose method code was not in git when they ran: every file of the
method folder must match that commit's copy in this repo (methods/<method>/ unless --method-path), or it is refused.

Tiers (a grid's tier is decided by exactly which cells it holds):
  full   every task; Panda; UR5e and GR1 at K = 0, 10, 20, 50, 100; seeds 0, 1, 2   (~10 h on one GPU)
  quick  4 tasks (QUICK_TASKS); Panda; UR5e and GR1 at K = 0, 10; seed 0             (~1 h)
  smoke  turn_on_the_stove; Panda; UR5e and GR1 at K = 0, 10; seed 0                  (scripts/smoke_pipeline.sh)

Headline: mean held success over the target robots and K values (each the spec §10 mean over tasks), shown
with the Panda. A row's verdict compares it with the best earlier active row of the same tier and benchmark
version: better / worse when the headline moved by more than the noise, else within noise. Noise is the larger
of the two rows' 95% binomial half-width and half their seed range. The best active full-tier row is the
fallback. Rows of different benchmark versions (manifests) are never compared.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

TARGETS = ("ur5e", "gr1_fixed")
K_ALL = (0, 10, 20, 50, 100)
QUICK_TASKS = ("put_the_bowl_on_the_stove", "put_the_cream_cheese_in_the_bowl",
               "libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
               "libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy")
SMOKE_TASKS = ("turn_on_the_stove",)
BENCH_PYTHON = "/mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python"


class Refused(Exception):
    pass


# ---------------------------------------------------------------- board files

def default_board() -> Path:
    if os.environ.get("XR2S_SCOREBOARD"):
        return Path(os.environ["XR2S_SCOREBOARD"])
    from cross_robot_real2sim.standard_bench import runtime as rt
    return rt.DATA_ROOT / "scoreboard"


BOARD_FILES = (".lock", "versions.jsonl", "README.md", "board.json", "chart.png")


def shared(path: Path) -> Path:
    """Let every user write the board: the folder is 1777 (anyone may add files, only owners may delete them,
    as in /tmp) and its files 0666, so anyone's grid can append and re-render. Only the owner can chmod;
    for everyone else this is a no-op, which is fine once the owner has set it."""
    try:
        if path.exists() and path.stat().st_uid == os.getuid():
            os.chmod(path, 0o1777 if path.is_dir() else 0o666)
    except OSError:
        pass
    return path


@contextmanager
def locked(board: Path):
    if not board.exists():
        board.mkdir(parents=True, exist_ok=True)
        shared(board)
    with open(board / ".lock", "a") as lock:
        shared(board / ".lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_events(board: Path) -> list[dict]:
    log = board / "versions.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def append_event(board: Path, event: dict) -> None:
    event = dict(utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), user=getpass.getuser(), **event)
    with open(board / "versions.jsonl", "a") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())
    shared(board / "versions.jsonl")


def state(events: list[dict]) -> list[dict]:
    """Rows in the order added, each with status active / withdrawn / deleted and its current note."""
    rows: dict[str, dict] = {}
    for e in events:
        if e["event"] == "add":
            if e["row"]["version"] in rows and rows[e["row"]["version"]]["status"] != "deleted":
                continue  # cannot happen through this script; ignore a hand-edited duplicate
            rows[e["row"]["version"]] = dict(e["row"], status="active", added_utc=e["utc"], added_by=e["user"], history=[])
        elif e["version"] in rows:
            r = rows[e["version"]]
            if e["event"] == "withdraw":
                r["status"] = "deleted" if e.get("delete") else "withdrawn"
            elif e["event"] == "restore":
                r["status"] = "active"
            elif e["event"] == "note":
                r["note"] = e["note"]
            r["history"].append({k: e[k] for k in e if k not in ("version",)})
    return list(rows.values())


# ---------------------------------------------------------------- reading a grid

def git(path: Path | str, *args) -> str:
    out = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    if out.returncode:
        raise Refused(f"git {' '.join(args)} failed in {path}: {out.stderr.strip()}")
    return out.stdout.strip()


def method_git(workdir: str) -> dict:
    """The method folder's git state: repo, HEAD commit, the folder inside the repo, uncommitted changes.
    evaluate_grid.py stores this in grid.json when a grid starts."""
    try:
        top = git(workdir, "rev-parse", "--show-toplevel")
        tracked = git(workdir, "ls-files", "--", ".")
        dirty = git(workdir, "status", "--porcelain", "--untracked-files=all", "--", ".")
        return dict(in_git=bool(tracked), repo=top, commit=git(workdir, "rev-parse", "HEAD"),
                    folder=str(Path(workdir).resolve().relative_to(Path(top).resolve())),
                    uncommitted_changes=bool(dirty), changed_files=dirty.splitlines()[:20])
    except (Refused, ValueError) as error:
        return dict(in_git=False, error=str(error))


def method_files(workdir: Path) -> list[Path]:
    return sorted(p for p in workdir.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and not any(part.startswith(".") for part in p.relative_to(workdir).parts))


def check_files_match(workdir: Path, commit: str, folder: str) -> None:
    """Every file of the method folder must equal the copy in commit:folder (by sha256)."""
    bad = []
    for f in method_files(workdir):
        rel = f"{folder}/{f.relative_to(workdir)}"
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{rel}"], capture_output=True)
        if blob.returncode:
            bad.append(f"{rel}: not in {commit[:10]}")
        elif hashlib.sha256(blob.stdout).digest() != hashlib.sha256(f.read_bytes()).digest():
            bad.append(f"{rel}: differs from {commit[:10]}")
    if bad:
        raise Refused("the method folder does not match --method-commit:\n  " + "\n  ".join(bad))


def first_run_json(grid: Path) -> dict:
    for d in sorted(grid.iterdir()):
        if (d / "run.json").exists():
            return json.loads((d / "run.json").read_text())
    raise Refused(f"no results in {grid}")


def tier_of(table: dict) -> str:
    cells = {(c["task"], c["robot"], c["budget"], s) for c in table["cells"] for s in c["seeds"]}
    from cross_robot_real2sim.standard_bench import manifest
    all_tasks = tuple(dict.fromkeys(c["task"] for c in manifest.load_cells()))

    def expect(tasks, ks, seeds):
        return ({(t, "panda", None, s) for t in tasks for s in seeds}
                | {(t, r, k, s) for t in tasks for r in TARGETS for k in ks for s in seeds})
    for name, want in (("full", expect(all_tasks, K_ALL, (0, 1, 2))), ("quick", expect(QUICK_TASKS, (0, 10), (0,))),
                       ("smoke", expect(SMOKE_TASKS, (0, 10), (0,)))):
        if cells == want:
            return name
    raise Refused(f"not a standard tier (full, quick or smoke): {len(cells)} cells, tasks {sorted({c[0] for c in cells})}, "
                  f"K {sorted({c[2] for c in cells if c[2] is not None})}, seeds {sorted({c[3] for c in cells})}")


def headline(table: dict) -> dict:
    """Mean over target robots and K of the per-(robot, K) means; per-seed values; 95% binomial half-width."""
    groups = [o for o in table["overall"] if o["robot"] in TARGETS]
    value = sum(o["mean"] for o in groups) / len(groups)
    per_seed = []
    for s in table["seeds"]:
        vals = []
        for o in groups:
            cs = [c for c in table["cells"] if (c["robot"], c["budget"]) == (o["robot"], o["budget"])]
            vals.append(sum(c["seeds"][s]["rate"] for c in cs) / len(cs))
        per_seed.append(sum(vals) / len(vals))
    # variance of a mean of means of binomial rates
    var = 0.0
    for o in groups:
        cs = [c for c in table["cells"] if (c["robot"], c["budget"]) == (o["robot"], o["budget"])]
        for c in cs:
            for v in c["seeds"].values():
                var += v["rate"] * (1 - v["rate"]) / v["n"] / (len(c["seeds"]) * len(cs) * len(groups)) ** 2
    panda = next((o["mean"] for o in table["overall"] if o["robot"] == "panda"), None)
    return dict(target=round(value, 4), panda=panda, per_seed=[round(x, 4) for x in per_seed],
                ci95_half=round(1.96 * math.sqrt(var), 4))


def build_row(grid: Path, version: str | None, note: str, method_commit: str | None, method_path: str | None) -> dict:
    from summarize_grid import summarize
    if not (grid / "grid.json").exists():
        raise Refused(f"{grid} is not a grid folder (no grid.json)")
    g = json.loads((grid / "grid.json").read_text())
    if g.get("limit") or g.get("allow_unsealed"):
        raise Refused("a --limit or --allow-unsealed grid is a development run")
    done = [n for n, s in g.get("status", {}).items() if s.get("ok")]
    if len(done) != len(g["cells"]):
        raise Refused(f"grid not finished: {len(done)} of {len(g['cells'])} cells done")
    try:
        table = summarize([str(grid)])
    except SystemExit as e:
        raise Refused(str(e))
    if table["development_result"] or table["unsealed_left_out"]:
        raise Refused("some results are unsealed or partial")
    tier = tier_of(table)
    run = first_run_json(grid)
    workdir = Path(run["submission"]["workdir"])
    if method_commit:
        folder = method_path or f"methods/{table['method']}"
        commit = git(ROOT, "rev-parse", "--verify", f"{method_commit}^{{commit}}")
        check_files_match(workdir, commit, folder)
        mg = dict(in_git=True, repo=str(ROOT), commit=commit, folder=folder, uncommitted_changes=False,
                  how=f"--method-commit: files of {workdir} matched {commit[:10]}:{folder}")
    else:
        mg = g.get("method_git")
        if mg is None:
            raise Refused("this grid predates method tracking; give --method-commit (after committing the method)")
        if not mg.get("in_git"):
            raise Refused(f"the method folder {workdir} was not in git when the grid started")
        if mg.get("uncommitted_changes"):
            raise Refused(f"the method folder had uncommitted changes when the grid started: {mg.get('changed_files')}")
        now = method_git(str(workdir))
        if now.get("uncommitted_changes") or now.get("commit") != mg["commit"]:
            # the folder moved on during the grid: accept only if its files still equal the commit the grid started from
            check_files_match_any(workdir, mg)
    prov = run["provenance"]
    version = version or f"{table['method']}@{mg['commit'][:7]}"
    return dict(version=version, tier=tier, method=table["method"], note=note,
                benchmark_commit=prov["commit"], benchmark_uncommitted=prov["uncommitted_changes"],
                manifest_sha256=table["manifest_sha256"], method_git=mg,
                submission=run["submission"].get("path"), submission_sha256=g.get("submission_sha256"),
                checkpoint_template=g.get("checkpoint_template"), grid=str(grid.resolve()),
                started_utc=g.get("started_utc"), host=prov.get("host"), seeds=table["seeds"], tasks=len(table["tasks"]),
                overall=[{k: o[k] for k in ("robot", "budget", "mean", "seed_min", "seed_max")} for o in table["overall"]],
                headline=headline(table))


def check_files_match_any(workdir: Path, mg: dict) -> None:
    bad = []
    for f in method_files(workdir):
        rel = f"{mg['folder']}/{f.relative_to(workdir)}" if mg["folder"] not in ("", ".") else str(f.relative_to(workdir))
        blob = subprocess.run(["git", "-C", mg["repo"], "show", f"{mg['commit']}:{rel}"], capture_output=True)
        if blob.returncode or blob.stdout != f.read_bytes():
            bad.append(rel)
    if bad:
        raise Refused("the method folder changed while the grid ran: " + ", ".join(bad[:10]))


# ---------------------------------------------------------------- verdicts

def noise(a: dict, b: dict) -> float:
    def one(h):
        spread = (max(h["per_seed"]) - min(h["per_seed"])) / 2 if len(h["per_seed"]) > 1 else 0.0
        return max(h["ci95_half"], spread)
    return max(one(a), one(b))


def annotate(rows: list[dict]) -> list[dict]:
    """Verdict per active row (vs the best earlier active row of its tier and manifest) and the fallback."""
    active = [r for r in rows if r["status"] == "active"]
    for i, r in enumerate(active):
        earlier = [p for p in active[:i] if p["tier"] == r["tier"] and p["manifest_sha256"] == r["manifest_sha256"]]
        if not earlier:
            r["verdict"], r["compared_with"] = "first of its tier", None
            continue
        best = max(earlier, key=lambda p: p["headline"]["target"])
        d, n = r["headline"]["target"] - best["headline"]["target"], noise(r["headline"], best["headline"])
        r["verdict"] = "better" if d > n else "worse" if d < -n else "within noise"
        r["compared_with"], r["delta"], r["noise"] = best["version"], round(d, 4), round(n, 4)
        old = {(o["robot"], o["budget"]): o for o in best["overall"]}
        drops = []
        for o in r["overall"]:
            p = old.get((o["robot"], o["budget"]))
            if p and o["robot"] in TARGETS:
                spread = max((o["seed_max"] or 0) - (o["seed_min"] or 0), (p["seed_max"] or 0) - (p["seed_min"] or 0)) / 2
                band = max(spread, 1.96 * math.sqrt(max(p["mean"] * (1 - p["mean"]), 0.01) / (50 * r["tasks"] * len(r["seeds"]))))
                if o["mean"] < p["mean"] - band:
                    drops.append(f"{o['robot']} K={o['budget']}: {p['mean']:.2f} -> {o['mean']:.2f}")
        r["drops"] = drops
    for manifest_hash in {r["manifest_sha256"] for r in active}:
        full = [r for r in active if r["tier"] == "full" and r["manifest_sha256"] == manifest_hash]
        if full:
            max(full, key=lambda r: r["headline"]["target"])["fallback"] = True
    return rows


# ---------------------------------------------------------------- output

def render(board: Path) -> None:
    rows = annotate(state(read_events(board)))
    shown = [r for r in rows if r["status"] != "deleted"]
    (board / "board.json").write_text(json.dumps(dict(
        made_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), rows=shown), indent=1) + "\n")
    lines = ["# Benchmark scoreboard", "",
             "Generated by `scripts/scoreboard.py` from `versions.jsonl` (the source of truth); do not edit. "
             "Headline: mean held success over UR5e and GR1 and over K (spec §10 means over tasks). "
             "Verdict: against the best earlier active row of the same tier and benchmark version.", ""]
    if shown:
        lines += ["![headline per version](chart.png)", ""]
    for manifest_hash in dict.fromkeys(r["manifest_sha256"] for r in reversed(shown)):
        sec = [r for r in reversed(shown) if r["manifest_sha256"] == manifest_hash]
        fb = next((r for r in sec if r.get("fallback")), None)
        lines += [f"## Benchmark manifest `{manifest_hash[:12]}`", ""]
        if fb:
            lines += [f"**Fallback (best full-tier version): `{fb['version']}`**, method commit "
                      f"`{fb['method_git']['commit'][:10]}`, checkpoints `{fb['checkpoint_template']}`.", ""]
        lines += ["| Version | Tier | Added | By | Method commit | Targets | Panda | Verdict | Note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sec:
            h = r["headline"]
            if r["status"] == "withdrawn":
                verdict = "withdrawn: " + next((e.get("reason", "") for e in reversed(r["history"]) if e["event"] == "withdraw"), "")
            else:
                verdict = r.get("verdict", "")
                if r.get("compared_with"):
                    verdict += f" ({r['delta']:+.2f} vs {r['compared_with']}, noise ±{r['noise']:.2f})"
                if r.get("drops"):
                    verdict += "; dropped: " + "; ".join(r["drops"])
            name = f"**{r['version']}** (fallback)" if r.get("fallback") else r["version"]
            if r["status"] == "withdrawn":
                name = f"~~{r['version']}~~"
            panda = "" if h["panda"] is None else f"{h['panda']:.2f}"
            lines.append(f"| {name} | {r['tier']} | {r['added_utc'][:16]} | {r['added_by']} | `{r['method_git']['commit'][:10]}` "
                         f"| {h['target']:.2f} | {panda} | {verdict} | {r.get('note', '')} |")
        lines.append("")
    (board / "README.md").write_text("\n".join(lines) + "\n")
    chart(board / "chart.png", [r for r in shown if r["status"] == "active"])
    for name in ("board.json", "README.md", "chart.png"):
        shared(board / name)


def chart(path: Path, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:  # someone else's file in the 1777 folder: leave the old chart
            pass
        return
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
    COLOR = {"full": "#257de0", "quick": "#f47230", "smoke": "#8c8c8c"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    xs = range(len(rows))
    for tier in ("full", "quick", "smoke"):
        pts = [(i, r) for i, r in zip(xs, rows) if r["tier"] == tier]
        if not pts:
            continue
        ix = [i for i, _ in pts]
        ys = [r["headline"]["target"] * 100 for _, r in pts]
        err = [max(r["headline"]["ci95_half"], (max(r["headline"]["per_seed"]) - min(r["headline"]["per_seed"])) / 2) * 100 for _, r in pts]
        ax.errorbar(ix, ys, yerr=err, color=COLOR[tier], marker="o", markersize=7, linewidth=2, capsize=4, label=f"{tier} tier")
        for i, r in pts:
            if r.get("fallback"):
                ax.annotate("fallback", (i, r["headline"]["target"] * 100), textcoords="offset points", xytext=(0, 12),
                            ha="center", color=TEXT2, fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r["version"] for r in rows], rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Target-robot held success (mean over K)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Benchmark scoreboard", x=0.1, ha="left", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.82, top=0.88, bottom=0.25)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------- operations

def add(board: Path, grid: Path, version: str | None = None, note: str = "", method_commit: str | None = None,
        method_path: str | None = None) -> dict:
    row = build_row(grid, version, note, method_commit, method_path)
    with locked(board):
        rows = state(read_events(board))
        taken = {r["version"] for r in rows if r["status"] != "deleted"}
        if version and version in taken:
            raise Refused(f"version {version} already exists")
        if not version:
            base, n = row["version"], 2
            while row["version"] in taken:
                row["version"], n = f"{base}-{n}", n + 1
        same_grid = [r["version"] for r in rows if r["status"] != "deleted" and r["grid"] == row["grid"]]
        if same_grid:
            raise Refused(f"this grid is already on the board as {same_grid[0]}")
        append_event(board, dict(event="add", row=row))
        render(board)
        rows = annotate(state(read_events(board)))
    return next(r for r in rows if r["version"] == row["version"])


def try_add(grid: Path, version: str | None = None, note: str = "", board: Path | None = None) -> str:
    """Called by evaluate_grid.py at the end of a grid. Never raises: returns the line to print."""
    try:
        board = Path(board) if board else default_board()
        blocked = [p for p in [board, *(board / n for n in BOARD_FILES)] if p.exists() and not os.access(p, os.W_OK)]
        if blocked:
            return (f"not logged: {blocked[0]} is not writable for {getpass.getuser()} "
                    f"(the board's owner can run: chmod 1777 {board}; chmod 666 {board}/* {board}/.lock)")
        r = add(board, Path(grid), version, note)
        return f"logged as {r['version']} ({r['tier']}): targets {r['headline']['target']:.2f}, {describe(r)}  [{board}]"
    except Refused as e:
        return f"not logged: {e}"
    except Exception as e:  # the grid itself is fine; never fail it over the scoreboard
        return f"not logged: {type(e).__name__}: {e}"


def describe(r: dict) -> str:
    if r.get("compared_with"):
        s = f"{r['verdict']} ({r['delta']:+.2f} vs {r['compared_with']}, noise ±{r['noise']:.2f})"
        return s + ("; dropped: " + "; ".join(r["drops"]) if r.get("drops") else "")
    return r.get("verdict", "")


def change(board: Path, version: str, event: dict, allowed_from: tuple) -> None:
    with locked(board):
        rows = {r["version"]: r for r in state(read_events(board))}
        if version not in rows or rows[version]["status"] == "deleted":
            raise Refused(f"no version {version} on the board")
        if rows[version]["status"] not in allowed_from:
            raise Refused(f"{version} is {rows[version]['status']}")
        append_event(board, dict(event, version=version))
        render(board)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--board", default=None, help="board folder (default <data disk>/scoreboard, or $XR2S_SCOREBOARD)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a finished grid")
    a.add_argument("grid")
    a.add_argument("--version", default=None)
    a.add_argument("--note", default="")
    a.add_argument("--method-commit", default=None, help="for grids whose method code was not in git when they ran")
    a.add_argument("--method-path", default=None, help="the method folder in this repo (default methods/<method>)")
    w = sub.add_parser("withdraw", help="hide a row (kept in the record); --delete erases it from the board")
    w.add_argument("version")
    w.add_argument("--reason", required=True)
    w.add_argument("--delete", action="store_true")
    r = sub.add_parser("restore", help="bring back a withdrawn row")
    r.add_argument("version")
    n = sub.add_parser("note", help="replace a row's note")
    n.add_argument("version")
    n.add_argument("note")
    sub.add_parser("list", help="print the board, including withdrawn rows")
    sub.add_parser("render", help="regenerate README.md, chart.png and board.json")
    q = sub.add_parser("quick-command", help="print the evaluate_grid.py command for the quick tier")
    q.add_argument("submission")
    q.add_argument("checkpoint_template")
    args = parser.parse_args()
    board = Path(args.board) if args.board else default_board()

    try:
        if args.cmd == "add":
            row = add(board, Path(args.grid), args.version, args.note, args.method_commit, args.method_path)
            print(f"added {row['version']} ({row['tier']}): targets {row['headline']['target']:.2f}, {describe(row)}")
        elif args.cmd == "withdraw":
            change(board, args.version, dict(event="withdraw", reason=args.reason, delete=args.delete), ("active", "withdrawn"))
            print(f"{'deleted' if args.delete else 'withdrew'} {args.version}")
        elif args.cmd == "restore":
            change(board, args.version, dict(event="restore"), ("withdrawn",))
            print(f"restored {args.version}")
        elif args.cmd == "note":
            change(board, args.version, dict(event="note", note=args.note), ("active", "withdrawn"))
            print(f"note set on {args.version}")
        elif args.cmd == "list":
            rows = annotate(state(read_events(board)))
            if not rows:
                print(f"(empty board: {board})")
            for x in rows:
                if x["status"] == "deleted":
                    continue
                flag = " FALLBACK" if x.get("fallback") else ""
                print(f"{x['version']:<28} {x['tier']:<6} {x['status']:<10} targets {x['headline']['target']:.2f}  "
                      f"manifest {x['manifest_sha256'][:8]}  commit {x['method_git']['commit'][:8]}  "
                      f"{describe(x) if x['status'] == 'active' else ''}{flag}")
        elif args.cmd == "render":
            with locked(board):
                render(board)
            print(f"wrote {board}/README.md, chart.png, board.json")
        elif args.cmd == "quick-command":
            cmd = [BENCH_PYTHON, "-I", "scripts/evaluate_grid.py", "--submission", args.submission,
                   "--checkpoint-template", args.checkpoint_template, "--tasks", *QUICK_TASKS,
                   "--budgets", "0", "10", "--seeds", "0", "--jobs", "5"]
            print(" ".join(shlex.quote(c) for c in cmd))
    except Refused as e:
        sys.exit(f"refused: {e}")


if __name__ == "__main__":
    main()
