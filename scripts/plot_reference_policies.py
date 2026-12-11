#!/usr/bin/env python3
"""Chart of simple reference policies on the benchmark, per robot (no practice, K = 0).

- hold still (examples/benchmark_policy): the floor;
- demo replay (examples/reference_policies/demo_replay): the released Panda demo actions sent open loop
  from the evaluation starts; on the UR5e and GR1 this is naive transfer;
- demo replay with correction (scripts/check_achievability.py, the task-validation check): demo command
  + correction toward the Panda's hand, run in the demos' own object layouts, so drawn hatched: not a
  benchmark score.

Input: two grid folders from scripts/evaluate_grid.py and the achievability results folder.
Writes results/reference_policies_<UTC>/ (chart.png, README.md, summary.json).

  python3 scripts/plot_reference_policies.py --hold-still results/grid_hold_still_example_<UTC> \
      --demo-replay results/grid_demo_replay_<UTC> --task-validation results/achievability_20261211T070932Z
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("panda", "ur5e", "gr1_fixed")
LABEL = {"panda": "Panda", "ur5e": "UR5e", "gr1_fixed": "GR1"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def short(task: str) -> str:
    return task.split("/")[-1].replace("KITCHEN_", "K").replace("STUDY_", "S").replace("_", " ")


def grid_cells(folder: Path) -> dict:
    """(task, robot) -> (held successes, episodes), sealed K=0 / Panda results only."""
    cells = {}
    for f in sorted(folder.glob("*/summary.json")):
        s = json.loads(f.read_text())
        if not s["sealed"] or s["budget"] not in (None, 0) or s["training_seed"] != 0:
            continue
        cells[(s["task"], s["robot"])] = (round(s["held_success_rate"] * s["episodes"]), s["episodes"])
    return cells


def validation_cells(folder: Path) -> dict:
    s = json.loads((folder / "summary.json").read_text())
    return {(c["task"], c["robot"]): (c["successes"], len(c["demos"])) for c in s["cells"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hold-still", required=True)
    parser.add_argument("--demo-replay", required=True)
    parser.add_argument("--task-validation", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    policies = [("Hold still", grid_cells(Path(args.hold_still)), False),
                ("Demo replay", grid_cells(Path(args.demo_replay)), False),
                ("Demo replay with correction", validation_cells(Path(args.task_validation)), True)]
    tasks = sorted({t for _, cells, _ in policies for t, _ in cells}, key=lambda t: (t.count("/"), t))
    summary = []
    for name, cells, hatched in policies:
        for robot in ROBOTS:
            per_task = {t: cells[(t, robot)] for t in tasks if (t, robot) in cells}
            k, n = sum(v[0] for v in per_task.values()), sum(v[1] for v in per_task.values())
            rates = [v[0] / v[1] for v in per_task.values()]
            summary.append(dict(policy=name, robot=robot, tasks=len(per_task), episodes=n,
                                mean=round(sum(rates) / len(rates), 4) if rates else None,
                                ci95=[round(x, 4) for x in wilson(k, n)],
                                per_task={t: round(v[0] / v[1], 4) for t, v in per_task.items()},
                                benchmark_score=not hatched))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out or ROOT / "results" / f"reference_policies_{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(sources=vars(args), policies=summary), indent=2) + "\n")
    chart(out / "chart.png", summary)

    lines = [f"# Reference policies on the benchmark ({stamp})", "",
             "Held success (goal true for 1 s within 300 steps), no practice on the target robot (K = 0), mean "
             "over the 10 tasks. Hold still and demo replay: sealed evaluation runs, 50 evaluation starts per "
             "task and robot (training seed 0; both policies are deterministic). Demo replay with "
             "correction (the task-validation check, spec §9.3) ran in the demos' own object layouts (10 demos per task and robot) and uses the "
             "Panda's hand path, so it is not a benchmark score. Script: `scripts/plot_reference_policies.py`.", "",
             "![reference policies](chart.png)", "",
             "| Policy | " + " | ".join(LABEL[r] for r in ROBOTS) + " |", "|---|" + "---|" * len(ROBOTS)]
    for name, _, _ in policies:
        row = [s for s in summary if s["policy"] == name]
        lines.append(f"| {name} | " + " | ".join(f"{s['mean']:.0%}" if s["mean"] is not None else "–" for s in row) + " |")
    lines += ["", "## Per task", "", "| Task | " + " | ".join(f"{p} {LABEL[r]}" for p, _, _ in policies[1:] for r in ROBOTS) + " |",
              "|---|" + "---|" * (2 * len(ROBOTS))]
    for t in tasks:
        vals = []
        for name, _, _ in policies[1:]:
            for r in ROBOTS:
                s = next(x for x in summary if x["policy"] == name and x["robot"] == r)
                vals.append(f"{s['per_task'][t]:.0%}" if t in s["per_task"] else "–")
        lines.append(f"| {short(t)} | " + " | ".join(vals) + " |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def chart(path: Path, summary: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
    COLORS = {"Hold still": "#b5b5b5", "Demo replay": "#257de0", "Demo replay with correction": "#00b894"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    names = list(COLORS)
    width = 0.26
    for i, name in enumerate(names):
        for j, robot in enumerate(ROBOTS):
            s = next(x for x in summary if x["policy"] == name and x["robot"] == robot)
            if s["mean"] is None:
                continue
            x = j + (i - 1) * (width + 0.02)
            hatched = not s["benchmark_score"]
            ax.bar(x, s["mean"] * 100, width=width, color="#ffffff" if hatched else COLORS[name],
                   edgecolor=COLORS[name], hatch="///" if hatched else None, linewidth=1.5 if hatched else 0)
            lo, hi = s["ci95"]
            ax.errorbar(x, s["mean"] * 100, yerr=[[max(0, s["mean"] - lo) * 100], [max(0, hi - s["mean"]) * 100]],
                        color=TEXT2, linewidth=1, capsize=3)
            ax.text(x, max(s["mean"], hi) * 100 + 2, f"{s['mean']:.0%}", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(ROBOTS)), [LABEL[r] for r in ROBOTS])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Held success, mean over 10 tasks")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0)
    handles = [Patch(color=COLORS["Hold still"], label="Hold still"),
               Patch(color=COLORS["Demo replay"], label="Demo replay"),
               Patch(facecolor="#ffffff", edgecolor=COLORS["Demo replay with correction"], hatch="///",
                     label="Demo replay with correction")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=12)
    fig.text(0.5, 0.03, "Hatched: run in the demos' own object layouts, so not a benchmark score.",
             ha="center", fontsize=10.5, color=TEXT2)
    fig.suptitle("Simple policies on the benchmark, no practice on the target robot", x=0.08, ha="left",
                 fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    main()
