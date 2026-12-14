#!/bin/bash
# Whole-pipeline smoke test (~10-20 min; longer while the machine is busy): seal -> practice -> train -> grid -> summarize/compare -> scoreboard,
# plus the refusals, with a deterministic scripted policy (methods/smoke_replay: open-loop demo replay).
# Results must equal tests/smoke_expected.json exactly (timings ignored). Run it after any change to the
# benchmark or the pipeline scripts. Everything goes to a new scratch folder and a scratch scoreboard.
#
#   bash scripts/smoke_pipeline.sh                    # PASS / FAIL
#   bash scripts/smoke_pipeline.sh --update-expected  # after an intended change: rewrite the expected file
#
# Needs: the benchmark sealed (build_manifest.py --verify ok) and methods/smoke_replay committed in git
# (a grid that will be logged refuses to start unless the method code is committed). Uses about 0.6 GB of
# GPU memory per simulator process (2 at a time); environment variables: XR2S_SMOKE_ROOT (default $TMPDIR or /tmp).
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
BENCH=/mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python
OUT=${XR2S_SMOKE_ROOT:-${TMPDIR:-/tmp}}/xr2s_smoke_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$OUT"
SUB=$REPO/methods/smoke_replay/submission.yaml; TASK=turn_on_the_stove; BOARD=$OUT/board
EXPECTED=$REPO/tests/smoke_expected.json; UPDATE=0; [ "${1:-}" = "--update-expected" ] && UPDATE=1
LOG=$OUT/smoke.log; T0=$(date +%s)
step() { echo "[$(( $(date +%s) - T0 ))s] $*" | tee -a "$LOG"; }
fail() { echo "FAIL: $*  (log: $LOG)" | tee -a "$LOG"; exit 1; }
run() { "$@" >> "$LOG" 2>&1 || fail "command failed: $*"; }
refused() { local what=$1; shift; if "$@" >> "$LOG" 2>&1; then fail "not refused: $what"; else step "  refused as it should: $what"; fi; }

step "smoke test in $OUT (repo $(git rev-parse --short HEAD))"
step "1. seal"
run $BENCH -I scripts/build_manifest.py --verify
grep -q '"ok": true' "$LOG" || fail "benchmark manifest check failed"

step "2. base checkpoints (K = 0) and practice: $TASK x ur5e, gr1_fixed, seed 0, episodes 0-9"
run $BENCH -I methods/smoke_replay/train.py --K 0 --out "$OUT/ckpts/panda/Knone_seed0.json"
for r in ur5e gr1_fixed; do
  run $BENCH -I methods/smoke_replay/train.py --K 0 --out "$OUT/ckpts/$r/K0_seed0.json"
done
for r in ur5e gr1_fixed; do
  run $BENCH -I scripts/adapt.py --run-dir "$OUT/runs/$TASK/$r/seed0" --budget 100 --submission "$SUB" --task $TASK \
      --robot $r --training-seed 0 --checkpoint "$OUT/ckpts/$r/K0_seed0.json" --starts 0-9 &
done; wait
for r in ur5e gr1_fixed; do
  n=$(python3 -c "import json;print(len(json.load(open('$OUT/runs/$TASK/$r/seed0/ledger.json'))['episodes']))")
  [ "$n" = 10 ] || fail "$r ledger has $n episodes, expected 10"
done

step "3. train K = 10 (must read exactly the first 10 ledger episodes)"
for r in ur5e gr1_fixed; do
  run $BENCH -I methods/smoke_replay/train.py --runs "$OUT/runs/*/$r/seed0" --K 10 --out "$OUT/ckpts/$r/K10_seed0.json"
  n=$(python3 -c "import json;print(len(json.load(open('$OUT/ckpts/$r/K10_seed0.json'))['episodes_read']))")
  [ "$n" = 10 ] || fail "$r K10 read $n episodes"
done

step "4. grid: $TASK x Panda, UR5e/GR1 at K 0 and 10, seed 0, all 50 starts (logs itself to the scratch board)"
run $BENCH -I scripts/evaluate_grid.py --submission "$SUB" --checkpoint-template "$OUT/ckpts/{robot}/K{K}_seed{seed}.json" \
    --tasks $TASK --budgets 0 10 --seeds 0 --jobs 2 --out "$OUT/grid" --board "$BOARD" --version smoke --note "smoke test"
grep -q "^scoreboard: logged as smoke (smoke)" "$LOG" || fail "the grid did not log itself: $(grep '^scoreboard:' "$LOG")"

step "5. summarize and compare"
run $BENCH -I scripts/summarize_grid.py "$OUT/grid"
run $BENCH -I scripts/compare_methods.py "$OUT/grid" --out "$OUT/final"
[ -f "$OUT/grid/table.json" ] && [ -f "$OUT/final/chart.png" ] || fail "summary or comparison missing"

step "6. refusals"
refused "practice budget 30" $BENCH -I scripts/adapt.py --run-dir "$OUT/runs/x/ur5e/seed0" --budget 30 --submission "$SUB" \
    --task $TASK --robot ur5e --checkpoint "$OUT/ckpts/ur5e/K0_seed0.json" --start 0
refused "out-of-order practice start" $BENCH -I scripts/adapt.py --run-dir "$OUT/runs/$TASK/ur5e/seed0" --budget 100 \
    --submission "$SUB" --task $TASK --robot ur5e --checkpoint "$OUT/ckpts/ur5e/K0_seed0.json" --start 12
refused "repeated practice start" $BENCH -I scripts/adapt.py --run-dir "$OUT/runs/$TASK/ur5e/seed0" --budget 100 \
    --submission "$SUB" --task $TASK --robot ur5e --checkpoint "$OUT/ckpts/ur5e/K0_seed0.json" --start 3
refused "grid budget 30" $BENCH -I scripts/evaluate_grid.py --submission "$SUB" --tasks $TASK --robots ur5e --budgets 30 \
    --seeds 0 --out "$OUT/grid_bad"
# a copy of the method in its own git repo, committed, then edited: uncommitted code
DIRTY=$OUT/dirty_method; cp -r methods/smoke_replay "$DIRTY"; rm -rf "$DIRTY/__pycache__"
run git -C "$DIRTY" init -q
run git -C "$DIRTY" add -A
run git -C "$DIRTY" -c user.name=smoke -c user.email=smoke@localhost commit -qm smoke
echo "# uncommitted edit" >> "$DIRTY/policy.py"
refused "logged grid with uncommitted method code" $BENCH -I scripts/evaluate_grid.py --submission "$DIRTY/submission.yaml" \
    --checkpoint-template "$OUT/ckpts/{robot}/K{K}_seed{seed}.json" --tasks $TASK --robots panda --seeds 0 \
    --out "$OUT/grid_dirty" --board "$BOARD"
grep -q "^refused: the method folder .* has uncommitted changes" "$LOG" || fail "refused for the wrong reason"
[ -e "$OUT/grid_dirty" ] && fail "the refused grid left a folder"
step "  a test run (--limit) with the uncommitted code runs and is not logged"
run $BENCH -I scripts/evaluate_grid.py --submission "$DIRTY/submission.yaml" --checkpoint-template "$OUT/ckpts/{robot}/K{K}_seed{seed}.json" \
    --tasks $TASK --robots panda --seeds 0 --limit 2 --out "$OUT/grid_partial" --board "$BOARD"
grep "^scoreboard:" "$LOG" | tail -1 | grep -q "^scoreboard: not logged (test run" || fail "a --limit grid was logged"

step "7. withdraw / restore / delete"
run $BENCH -I scripts/scoreboard.py --board "$BOARD" withdraw smoke --reason "smoke test"
$BENCH -I scripts/scoreboard.py --board "$BOARD" list | grep -q "^smoke .*withdrawn" || fail "withdraw"
run $BENCH -I scripts/scoreboard.py --board "$BOARD" restore smoke
$BENCH -I scripts/scoreboard.py --board "$BOARD" list | grep -q "^smoke .*active" || fail "restore"
run $BENCH -I scripts/scoreboard.py --board "$BOARD" note smoke "smoke test, note edited"
grep -q "smoke test, note edited" "$BOARD/README.md" || fail "note"
run $BENCH -I scripts/scoreboard.py --board "$BOARD" withdraw smoke --reason "smoke test" --delete
$BENCH -I scripts/scoreboard.py --board "$BOARD" list | grep -q "^smoke " && fail "delete"
[ "$(grep -c '"event"' "$BOARD/versions.jsonl")" = 5 ] || fail "the log should hold 5 events (append-only)"

step "8. exact results"
python3 - "$OUT" > "$OUT/smoke_result.json" <<'EOF'
import glob, json, os, sys
out = sys.argv[1]
KEYS = ("start", "held_success", "success_any", "success_final", "steps", "steps_to_held", "steps_to_success",
        "collision_steps", "joint_limit_steps", "clipped_steps")
res = dict(cells={}, ledgers={}, checkpoints={})
for d in sorted(glob.glob(f"{out}/grid/*/summary.json")):
    cell = os.path.basename(os.path.dirname(d))
    s = json.load(open(d))
    eps = [json.loads(l) for l in open(os.path.join(os.path.dirname(d), "episodes.jsonl"))]
    res["cells"][cell] = dict(held_success_rate=s["held_success_rate"], sealed=s["sealed"], episodes=[[e.get(k) for k in KEYS] for e in eps])
for l in sorted(glob.glob(f"{out}/runs/*/*/seed*/ledger.json")):
    led = json.load(open(l))
    res["ledgers"][os.path.relpath(os.path.dirname(l), f"{out}/runs")] = [
        [e["episode"], e["start"], e["finished"], e.get("held_success"), e.get("steps")] for e in led["episodes"]]
for c in sorted(glob.glob(f"{out}/ckpts/*/*.json")):
    k = json.load(open(c))
    res["checkpoints"][os.path.relpath(c, f"{out}/ckpts")] = [[os.path.basename(os.path.dirname(os.path.dirname(e["run"]))), e["file"]] for e in k["episodes_read"]]
print(json.dumps(res, indent=1, sort_keys=True))
EOF
if [ $UPDATE = 1 ]; then
  cp "$OUT/smoke_result.json" "$EXPECTED"; step "expected results rewritten: $EXPECTED"
elif [ ! -f "$EXPECTED" ]; then
  fail "no $EXPECTED yet (run with --update-expected once on a known-good commit)"
elif ! diff -u "$EXPECTED" "$OUT/smoke_result.json" > "$OUT/smoke_result.diff"; then
  head -40 "$OUT/smoke_result.diff"; fail "results differ from $EXPECTED (full diff: $OUT/smoke_result.diff)"
fi
step "PASS ($(( $(date +%s) - T0 ))s). Folder: $OUT"
