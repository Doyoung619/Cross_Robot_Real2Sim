#!/usr/bin/env python3
"""Final comparison of methods: one chart and one table from the result folders people chose.

Each method owner sends the path of their final grid folder (in <data disk>/submissions/<method>/). Put
the paths on the command line, or one per line in a text file (--list; lines starting with # are skipped).
Several folders for one method are allowed (e.g. seeds run separately); they are combined. Only sealed
results on all 50 evaluation starts count, and all methods must use the same benchmark version.

  python3 scripts/compare_methods.py --list final_runs.txt
  python3 scripts/compare_methods.py <grid folder> <grid folder> ...

Writes <data disk>/submissions/final_<UTC>/ (chart.png, README.md, table.json); --out to change.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from summarize_grid import LABEL, ROBOTS, result_dirs, summarize  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00a37a", "#8e5bd0", "#d6336c", "#a07a00", "#0f8ba8", "#5c5c5c"]
GREYS = ["#8c8c8c", "#b5b5b5", "#5f5f5f"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="grid folders (or eval_* folders)")
    parser.add_argument("--list", default=None, help="text file with one folder path per line")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    paths = list(args.paths)
    if args.list:
        paths += [line.strip() for line in Path(args.list).read_text().splitlines()
                  if line.strip() and not line.strip().startswith("#")]
    if not paths:
        parser.error("give grid folders, or --list")
    for p in paths:
        if not Path(p).is_dir():
            sys.exit(f"refused: not a folder: {p}")

    by_method = defaultdict(list)
    for p in paths:
        for d in result_dirs([p]):
            by_method[json.loads((d / "summary.json").read_text())["method"]].append(str(d))
    empty = [p for p in paths if not result_dirs([p])]
    if empty:
        sys.exit("refused: no results in: " + ", ".join(empty))

    tables = {}
    for method, dirs in by_method.items():
        try:
            tables[method] = summarize(dirs)
        except SystemExit as e:
            sys.exit(f"{method}: {e}")
    versions = {t["manifest_sha256"] for t in tables.values()}
    if len(versions) > 1:
        sys.exit("refused: methods scored on different benchmark versions: "
                 + ", ".join(f"{m}={t['manifest_sha256'][:12]}" for m, t in tables.items()))

    from cross_robot_real2sim.standard_bench import runtime as rt
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out or rt.DATA_ROOT / "submissions" / f"final_{stamp}")
    out.mkdir(parents=True, exist_ok=False)
    order = sorted(tables, key=lambda m: (not is_reference(tables[m]), m))
    (out / "table.json").write_text(json.dumps(dict(made_utc=stamp, folders=paths,
                                                    methods={m: tables[m] for m in order}), indent=2) + "\n")
    chart(out / "chart.png", order, tables)

    ks = sorted({o["budget"] for t in tables.values() for o in t["overall"] if o["budget"] is not None})
    lines = [f"# Method comparison ({stamp})", "",
             "Held success (goal true for 1 s within 300 steps), mean over tasks of the mean over training seeds "
             "(spec §10). Made by `scripts/compare_methods.py` from the folders listed below.", "",
             "![comparison](chart.png)", "",
             "| Method | Practice | Robot | " + " | ".join(f"K={k}" for k in ks) + " | Panda |",
             "|---|---|---|" + "---|" * (len(ks) + 1)]
    for m in order:
        t = tables[m]
        get = {(o["robot"], o["budget"]): o for o in t["overall"]}
        panda = get.get(("panda", None))
        for robot in ("ur5e", "gr1_fixed"):
            cells = [cell_text(get.get((robot, k))) for k in ks]
            lines.append(f"| {m} | {t.get('practice_scope', '—')} | {LABEL[robot]} | " + " | ".join(cells)
                         + f" | {cell_text(panda)} |")
    lines += ["", "Cells: mean success (tasks scored; seeds). Blank: not scored. Practice: per_task (one checkpoint "
              "per task) or all_tasks (one model per robot learns from every task's practice), spec §7.2.", "",
              "## Folders used", ""]
    for m in order:
        lines.append(f"- **{m}** (seeds {tables[m]['seeds']}):")
        lines += [f"  - `{p}`" for p in paths if any(d.startswith(str(Path(p))) for d in by_method[m])]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def is_reference(table: dict) -> bool:
    """Scored only without practice (K = 0): drawn as a flat dashed line."""
    return all(o["budget"] in (None, 0) for o in table["overall"])


def cell_text(o: dict | None) -> str:
    if o is None:
        return ""
    return f"{o['mean']:.0%} ({o['tasks']})"


def chart(path: Path, order: list, tables: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), dpi=150, gridspec_kw=dict(width_ratios=[0.8, 2, 2]))
    learned = [m for m in order if not is_reference(tables[m])]
    refs = [m for m in order if is_reference(tables[m])]
    color = {m: COLORS[i % len(COLORS)] for i, m in enumerate(learned)}
    color.update({m: GREYS[i % len(GREYS)] for i, m in enumerate(refs)})
    ks = sorted({o["budget"] for t in tables.values() for o in t["overall"] if o["budget"] is not None})
    span = (min(ks + [0]) - 5, max(ks + [10]) + 5)

    ax = axes[0]
    panda = [(m, o) for m in order for o in tables[m]["overall"] if o["robot"] == "panda"]
    for i, (m, o) in enumerate(panda):
        ax.bar(i, o["mean"] * 100, color=color[m], width=0.7)
        ax.text(i, o["mean"] * 100 + 2, f"{o['mean']:.0%}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(panda)), [m for m, _ in panda], rotation=35, ha="right", fontsize=10)
    ax.set_title("Panda (source), no practice", loc="left", fontsize=12)

    for ax, robot in zip(axes[1:], ("ur5e", "gr1_fixed")):
        for m in order:
            pts = sorted((o["budget"], o["mean"]) for o in tables[m]["overall"]
                         if o["robot"] == robot and o["budget"] is not None)
            if not pts:
                continue
            if is_reference(tables[m]):
                ax.plot(span, [pts[0][1] * 100] * 2, color=color[m], linewidth=1.5, linestyle=(0, (4, 3)), label=m)
            else:
                xs, ys = zip(*pts)
                ax.plot(xs, [y * 100 for y in ys], color=color[m], linewidth=2, marker="o", markersize=6, label=m)
        ax.set_xlim(*span)
        ax.set_xticks(ks or [0])
        ax.set_xlabel("Practice episodes on the target robot (K)")
        ax.set_title(LABEL[robot], loc="left", fontsize=12)

    for ax in axes:
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Held success, mean over tasks")
    handles, labels = axes[1].get_legend_handles_labels()
    for h, l in zip(*axes[2].get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False, fontsize=11)
    fig.suptitle("Methods on the benchmark", x=0.06, ha="left", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.3, wspace=0.18)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    main()
