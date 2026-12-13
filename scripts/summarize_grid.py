#!/usr/bin/env python3
"""Combine evaluation results into the spec §10 table: README.md, table.json and a chart.

Input: a grid folder from scripts/evaluate_grid.py, or any eval_* folders from scripts/evaluate.py (all of
one method). Per cell (task, robot, K): held-success rate and 95% Wilson interval per training seed, and the
mean over seeds. Per robot and K: the unweighted mean over tasks (spec §10), with the lowest and highest
per-seed mean. Only sealed results on all 50 evaluation starts count; --include-unsealed adds unsealed and
partial (--limit) runs and labels the output as a development result.

  python3 scripts/summarize_grid.py results/grid_my_method_<UTC>
  python3 scripts/summarize_grid.py results/eval_my_method_* --out results/summary_my_method
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROBOTS = ("panda", "ur5e", "gr1_fixed")
LABEL = {"panda": "Panda (source)", "ur5e": "UR5e", "gr1_fixed": "GR1"}
EVAL_STARTS = 50  # evaluation starts per task (spec §8)
COLOR = {"panda": "#191919", "ur5e": "#257de0", "gr1_fixed": "#f47230"}


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval (same formula as standard_bench.episode.wilson)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(center - half, 4), round(center + half, 4))


def result_dirs(paths: list[str]) -> list[Path]:
    found = []
    for p in map(Path, paths):
        if (p / "summary.json").exists():
            found.append(p)
        else:
            found += sorted(d.parent for d in p.glob("*/summary.json"))
    return found


def k_label(k) -> str:
    return "—" if k is None else str(k)


def summarize(paths: list[str], include_unsealed: bool = False) -> dict:
    """Table for one method from result folders (a grid folder, or eval_* folders). Exits on refusal."""
    dirs = result_dirs(paths)
    if not dirs:
        sys.exit("no results found (no summary.json under the given paths)")
    runs, unsealed = [], []
    for d in dirs:
        s = json.loads((d / "summary.json").read_text())
        run = json.loads((d / "run.json").read_text())
        n = s["episodes"]
        full = n >= EVAL_STARTS - len(run.get("excluded_starts", []))  # a --limit run is partial
        row = dict(dir=str(d), method=s["method"], task=s["task"], robot=s["robot"], budget=s["budget"],
                   seed=s["training_seed"], n=n, held=round((s["held_success_rate"] or 0) * n),
                   sealed=s["sealed"] and full, manifest=s.get("manifest_sha256"),
                   practice_scope=run.get("submission", {}).get("practice_scope", "—"))
        (runs if row["sealed"] or include_unsealed else unsealed).append(row)
    if not runs:
        sys.exit(f"no sealed, complete results among {len(dirs)} folders "
                 "(pass --include-unsealed for development or partial runs)")
    methods = {r["method"] for r in runs}
    if len(methods) > 1:
        sys.exit(f"refused: results of several methods mixed: {sorted(methods)}")
    hashes = {r["manifest"] for r in runs if r["sealed"]}
    if len(hashes) > 1:
        sys.exit(f"refused: sealed results from different benchmark manifests: {sorted(map(str, hashes))}")
    method = methods.pop()
    development = any(not r["sealed"] for r in runs)

    # per cell: seeds
    cells = defaultdict(dict)
    for r in runs:
        key = (r["task"], r["robot"], r["budget"])
        if r["seed"] in cells[key]:
            sys.exit(f"refused: two results for {key} seed {r['seed']}: {cells[key][r['seed']]['dir']} and {r['dir']}")
        cells[key][r["seed"]] = r
    tasks = sorted({k[0] for k in cells})
    seeds = sorted({r["seed"] for r in runs})
    cell_rows = []
    for (task, robot, budget), by_seed in sorted(cells.items(), key=lambda kv: (kv[0][0], ROBOTS.index(kv[0][1]), kv[0][2] or -1)):
        per_seed = {s: dict(rate=round(r["held"] / r["n"], 4), ci95=wilson(r["held"], r["n"]), n=r["n"])
                    for s, r in sorted(by_seed.items())}
        cell_rows.append(dict(task=task, robot=robot, budget=budget, seeds=per_seed,
                              mean=round(sum(v["rate"] for v in per_seed.values()) / len(per_seed), 4)))

    # per robot and K: mean over tasks (spec §10), per-seed spread, missing cells
    groups = defaultdict(list)
    for c in cell_rows:
        groups[(c["robot"], c["budget"])].append(c)
    overall = []
    for (robot, budget), cs in sorted(groups.items(), key=lambda kv: (ROBOTS.index(kv[0][0]), kv[0][1] or -1)):
        seed_means = []
        for s in seeds:
            vals = [c["seeds"][s]["rate"] for c in cs if s in c["seeds"]]
            if len(vals) == len(cs):
                seed_means.append(sum(vals) / len(vals))
        overall.append(dict(robot=robot, budget=budget, tasks=len(cs), missing_tasks=sorted(set(tasks) - {c["task"] for c in cs}),
                            mean=round(sum(c["mean"] for c in cs) / len(cs), 4),
                            seed_min=round(min(seed_means), 4) if seed_means else None,
                            seed_max=round(max(seed_means), 4) if seed_means else None))

    scopes = sorted({r["practice_scope"] for r in runs})
    return dict(method=method, development_result=development, manifest_sha256=next(iter(hashes), None),
                practice_scope=", ".join(scopes), seeds=seeds, tasks=tasks, overall=overall,
                cells=cell_rows, unsealed_left_out=[u["dir"] for u in unsealed])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="a grid folder, or eval_* result folders")
    parser.add_argument("--out", default=None, help="output folder (default: the grid folder)")
    parser.add_argument("--include-unsealed", action="store_true")
    args = parser.parse_args()

    table = summarize(args.paths, args.include_unsealed)
    method, development, overall, cell_rows = table["method"], table["development_result"], table["overall"], table["cells"]
    seeds, tasks, unsealed = table["seeds"], table["tasks"], table["unsealed_left_out"]
    out = Path(args.out) if args.out else (Path(args.paths[0]) if len(args.paths) == 1 and not (Path(args.paths[0]) / "summary.json").exists()
                                           else Path("results") / f"summary_{method}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(table, indent=2) + "\n")
    chart(out / "chart_success_vs_K.png", method, overall, development)

    lines = [f"# Results: {method}", ""]
    if development:
        lines += ["**Development result, not a benchmark result:** it includes unsealed or partial runs.", ""]
    lines += [f"Held success (goal true for 1 s within 300 steps), {len(tasks)} tasks, training seeds {seeds}. "
              "Per robot and K: unweighted mean over tasks of the per-cell mean over seeds (spec §10); "
              "range = lowest and highest per-seed mean. Made by `scripts/summarize_grid.py`.", "",
              f"Practice scope: **{table['practice_scope']}** (per_task: each checkpoint learns from its own task's "
              "practice; all_tasks: one model per robot learns from every task's practice; spec §7.2).", "",
              "![success vs K](chart_success_vs_K.png)", "",
              "| Robot | K | Tasks | Mean success | Seed range | Missing tasks |", "|---|---|---|---|---|---|"]
    for o in overall:
        rng = "" if o["seed_min"] is None else f"{o['seed_min']:.2f}–{o['seed_max']:.2f}"
        lines.append(f"| {LABEL[o['robot']]} | {k_label(o['budget'])} | {o['tasks']} | {o['mean']:.2f} | {rng} | "
                     f"{', '.join(o['missing_tasks']) or ''} |")
    lines += ["", "## Per task (mean over seeds; 95% Wilson interval shown for one seed)", "",
              "| Task | Robot | K | Success | 95% interval |", "|---|---|---|---|---|"]
    for c in cell_rows:
        ci = f"{c['seeds'][seeds[0]]['ci95'][0]:.2f}–{c['seeds'][seeds[0]]['ci95'][1]:.2f}" if len(c["seeds"]) == 1 else "per seed in table.json"
        lines.append(f"| {c['task']} | {LABEL[c['robot']]} | {k_label(c['budget'])} | {c['mean']:.2f} | {ci} |")
    if unsealed:
        lines += ["", f"Left out (unsealed or partial): {len(unsealed)} results, listed in table.json."]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}/README.md, table.json, chart_success_vs_K.png")


def chart(path: Path, method: str, overall: list, development: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    ks = sorted({o["budget"] for o in overall if o["budget"] is not None})
    for robot in ("ur5e", "gr1_fixed"):
        pts = sorted((o["budget"], o["mean"]) for o in overall if o["robot"] == robot and o["budget"] is not None)
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, [y * 100 for y in ys], color=COLOR[robot], linewidth=2, marker="o", markersize=7, label=LABEL[robot])
    for o in overall:
        if o["robot"] == "panda":
            ax.axhline(o["mean"] * 100, color=COLOR["panda"], linewidth=1.2, linestyle=(0, (4, 3)),
                       label=f"{LABEL['panda']}, no practice")
    ax.set_xlim(-5, 105) if len(ks) > 1 else ax.set_xlim(-10, 10)
    ax.set_xticks(ks or [0])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Practice episodes on the target robot (K)")
    ax.set_ylabel("Held success, mean over tasks")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    title = f"{method}" + ("  (development, unsealed)" if development else "")
    fig.suptitle(title, x=0.1, ha="left", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.74, top=0.88, bottom=0.12)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    main()
