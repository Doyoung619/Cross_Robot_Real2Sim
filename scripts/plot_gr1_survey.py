#!/usr/bin/env python3
"""Charts for a GR1 reach survey folder (scripts/survey_gr1_reach.py): reach per task, passing tasks per scene.

Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/plot_gr1_survey.py results/gr1_reach_survey_<UTC>
Writes chart_reach_per_task.png and chart_passing_per_scene.png into that folder.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cross_robot_real2sim.standard_bench import runtime as rt

folder = sys.argv[1]; s = json.load(open(f"{folder}/summary.json"))
BENCH = {t: i for i, t in enumerate(rt.TASKS, 1)}  # task number as in the task list (spec §3)
SHORT = ["bowl on the stove", "cream cheese in the bowl", "turn on the stove", "stack the bowls", "bowl on the plate",
         "open the top drawer", "close the top drawer", "bowl in the bottom drawer", "open the drawer, put the bowl in", "book in the caddy"]
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
ROOM = {"LIBERO_Kitchen_Tabletop_Manipulation": ("Kitchen", "#257de0"),
        "LIBERO_Study_Tabletop_Manipulation": ("Study", "#f47230"),
        "LIBERO_Tabletop_Manipulation": ("Plain table (LIBERO-Goal, -Spatial)", "#00b894")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})

# ---- Chart 1: reach per task -------------------------------------------------------------
tasks = sorted(s["tasks"], key=lambda t: -t["gr1_reach"])
n_pass = sum(t["gr1_reach"] >= 0.9 for t in tasks)
fig, ax = plt.subplots(figsize=(15, 6.2), dpi=150, facecolor=SURF)
xs = range(len(tasks))
for x, t in zip(xs, tasks):
    if t["gr1_reach"] > 0:
        ax.bar(x, t["gr1_reach"] * 100, width=0.78, color=ROOM[t["room"]][1], linewidth=0)
    if t["task"] in BENCH:
        ax.text(x, -2.5, str(BENCH[t["task"]]), ha="center", va="top", color=TEXT, fontsize=8.5, fontweight="bold", clip_on=False)
ax.axhline(90, color=TEXT, linewidth=1.2, linestyle=(0, (4, 3)))
ax.text(len(tasks) - 0.5, 91.5, "pass mark 90%", ha="right", va="bottom", color=TEXT, fontsize=11)
ax.axvline(n_pass - 0.5, color=TEXT2, linewidth=1)
ax.text(n_pass / 2 - 0.5, 103, f"{n_pass} tasks pass", ha="center", color=TEXT, fontsize=12, fontweight="bold")
zero = [t for t in tasks if t["gr1_reach"] == 0]
z0 = len(tasks) - len(zero)
ax.text(z0 + len(zero) / 2 - 0.5, 2, f"{len(zero)} tasks at 0% (living room {sum('Living' in t['room'] for t in zero)}, floor {sum('Floor' in t['room'] for t in zero)}):\nnowhere for the GR1 to stand.",
        ha="center", va="bottom", color=TEXT2, fontsize=10.5)
ax.set_xlim(-1, len(tasks)); ax.set_ylim(0, 110)
ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xticks([]); ax.set_xlabel("All 130 LIBERO tasks, best to worst", labelpad=16)
ax.set_ylabel("GR1 reach (share of demo hand poses it can reach)")
ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
handles = [Patch(color=c, label=l) for l, c in ROOM.values()]
ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1.04), ncol=3, frameon=False, fontsize=10.5)
key = "\n".join(f"{i:>2}  {n}" for i, n in enumerate(SHORT, 1))
ax.text(0.745, 0.76, "Benchmark tasks (number under the bar)", transform=ax.transAxes, ha="left", va="top", color=TEXT, fontsize=10.5, fontweight="bold")
ax.text(0.745, 0.715, key, transform=ax.transAxes, ha="left", va="top", color=TEXT, fontsize=10, linespacing=1.45)
fig.suptitle(f"The GR1 can do {n_pass} of the 130 LIBERO tasks", x=0.06, ha="left", fontsize=17, fontweight="bold")
fig.text(0.06, 0.885, "Reach = share of the Panda demo's hand positions the GR1 can reach from its best standing spot (feet on the floor, nothing inside the table).",
         ha="left", color=TEXT2, fontsize=11)
fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.1)
fig.savefig(f"{folder}/chart_reach_per_task.png", facecolor=SURF); plt.close(fig)

# ---- Chart 2: passing tasks per scene ----------------------------------------------------
NAMES = {"libero_goal": "LIBERO-Goal", "libero_spatial": "LIBERO-Spatial", "libero_object": "LIBERO-Object (floor)"}
groups = sorted(s["groups"], key=lambda g: (g["passing"], g["mean_reach"]))
fig, ax = plt.subplots(figsize=(11, 8.2), dpi=150, facecolor=SURF)
for y, g in enumerate(groups):
    label = NAMES.get(g["group"], g["group"].replace("_SCENE", " scene ").replace("LIVING_ROOM", "Living room").replace("KITCHEN", "Kitchen").replace("STUDY", "Study"))
    room = ROOM.get(g["room"])
    color = room[1] if room else TEXT2
    ax.barh(y, g["tasks"], height=0.62, color="#eeeeee", linewidth=0)
    if g["passing"]:
        ax.barh(y, g["passing"], height=0.62, color=color, linewidth=0)
    ax.text(g["tasks"] + 0.15, y, f"{g['passing']} of {g['tasks']} pass", va="center", color=TEXT, fontsize=10.5)
    if g["mean_reach"] == 0:
        ax.text(0.15, y, "no place for the GR1 to stand", va="center", color=TEXT2, fontsize=10, style="italic")
    ax.text(-0.2, y, label, va="center", ha="right", color=TEXT, fontsize=10.5)
ax.axvline(10, color=TEXT, linewidth=1.2, linestyle=(0, (4, 3)))
ax.text(10, len(groups) - 0.2, "10 tasks needed", ha="center", va="bottom", color=TEXT, fontsize=10.5)
ax.set_xlim(0, 12); ax.set_ylim(-0.6, len(groups) + 0.4); ax.set_yticks([])
ax.set_xticks(range(0, 11, 2)); ax.set_xlabel("Tasks in the scene (grey) and tasks the GR1 passes (colour)")
ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
ax.tick_params(axis="x", length=0)
handles = [Patch(color=c, label=l) for l, c in ROOM.values()] + [Patch(color="#eeeeee", label="tasks that don't pass")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=4, frameon=False, fontsize=10)
fig.suptitle("No single scene has 10 GR1-friendly tasks: the best has 5", x=0.3, ha="left", fontsize=16, fontweight="bold")
fig.text(0.3, 0.925, "So the 10 tasks would come from several scenes, each with its own robot placement.", ha="left", color=TEXT2, fontsize=11)
fig.subplots_adjust(left=0.3, right=0.97, top=0.9, bottom=0.13)
fig.savefig(f"{folder}/chart_passing_per_scene.png", facecolor=SURF); plt.close(fig)
print("ok")
