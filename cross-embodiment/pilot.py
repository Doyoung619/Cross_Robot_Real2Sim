"""First one-task comparison using fresh, paired real MuJoCo rollouts."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from statistics import mean, median
import time

PROJECT = Path(__file__).resolve().parent


def summarize(results, config):
    from cross_robot_real2sim.benchmark.core import wilson

    summaries = []
    for budget in reversed(config["budgets"]):
        for method in config["methods"]:
            rows = [row for row in results if row["method"] == method and row["allowed_k"] == budget]
            if not rows:
                continue
            successes = sum(row["success"] for row in rows)
            summaries.append(dict(
                method=method, allowed_k=budget, actual_adaptation_rollouts=rows[0]["actual_k"],
                n=len(rows), successes=successes, success_rate=successes / len(rows),
                wilson_95_low=wilson(successes, len(rows))[0], wilson_95_high=wilson(successes, len(rows))[1],
                mean_final_xy_cm=100 * mean(row["goal_error_m"] for row in rows),
                mean_plate_displacement_cm=100 * mean(row["plate_displacement_m"] for row in rows),
                mean_tcp_error_mm=1000 * mean(row["mean_eef_tracking_error_m"] for row in rows),
                mean_correction=mean(row["mean_action_correction"] for row in rows),
                mean_rtf=mean(row["episode_rtf"] for row in rows),
                median_wall_seconds=median(row["wall_seconds_reset_inclusive"] for row in rows),
            ))
    return summaries


def publish(root, rows, config):
    from cross_robot_real2sim.benchmark.core import dump

    table = summarize(rows, config)
    dump(root / "metrics.json", table)
    temporary = root / "metrics.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temporary.replace(root / "metrics.csv")
    return table


def event(role, result):
    compact = {key: result[key] for key in (
        "method", "state_id", "success", "steps", "goal_error_m",
        "wall_seconds_reset_inclusive", "episode_rtf", "error",
    )}
    print(json.dumps(dict(event=role, **compact), allow_nan=False), flush=True)


def main():
    total_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results", required=True, type=Path)
    parser.add_argument("--prior-run", required=True, type=Path, help="Staged STRAP-DINO reference run")
    args = parser.parse_args()
    output = Path.cwd()
    if not (output / "stdout.log").is_file():
        raise RuntimeError("Launch this program with the HDD run wrapper")
    source = json.loads(args.source_results.read_text())
    config = json.loads((PROJECT / "first-pilot.json").read_text())
    if (output / "protocol.json").exists():
        raise FileExistsError("A fresh run id is required")
    from cross_robot_real2sim.benchmark.core import Ledger, bootstrap, digest, dump, object_hash
    bootstrap()
    from cross_robot_real2sim.benchmark import environment
    from vla_pilot_common import DATASET, MATERIALS
    from vla_pilot_learning import InputContract, load_model
    from affine_response import AffineControl, fit_source
    import numpy as np
    import torch

    comparator = config["strap_dino_frozen"]
    strap_adapter = args.prior_run / comparator["relative_path"]
    hashes = {str(p.relative_to(PROJECT)): digest(p) for p in (
        PROJECT / "pilot.py", PROJECT / "first-pilot.json", PROJECT / "affine_response.py",
        PROJECT / "reference/response_models.py", PROJECT / "panda_profile.py",
        PROJECT / "vendor/scripts/vla_pilot_common.py",
        PROJECT / "vendor/scripts/vla_pilot_learning.py",
        PROJECT / "vendor/src/cross_robot_real2sim/benchmark/gr1.py",
        PROJECT / "vendor/src/cross_robot_real2sim/benchmark/environment.py",
    )}
    if digest(DATASET) != config["source_hdf5_sha256"]:
        raise RuntimeError("Source HDF5 does not match the pinned data")
    if digest(MATERIALS / "model/model.safetensors") != config["source_checkpoint_sha256"]:
        raise RuntimeError("Base VLA does not match the pinned source checkpoint")
    if digest(strap_adapter) != comparator["sha256"]:
        raise RuntimeError("STRAP-DINO adapter digest mismatch")
    if config["source_checkpoint_sha256"] != json.loads((args.prior_run / "protocol.json").read_text())["pretrained_weight_sha256"]:
        raise RuntimeError("STRAP-DINO was initialized from a different source")
    dump(output / "protocol.json", dict(
        config=config, code_sha256=hashes, source_screen=source,
        paired_policy_seed_base=918273, adaptation_seed_base=2918273, prior_target_evaluations_excluded=True,
        budget_semantics="allowed target adaptation rolls, with zero consumed by both fixed references",
    ))
    (output / "shared").mkdir()
    clock = time.monotonic()
    environment.make_banks(output, config)
    bank_seconds = time.monotonic() - clock
    old_eval = json.loads((args.prior_run / "states/evaluation.json").read_text())
    new_eval = json.loads((output / "states/evaluation.json").read_text())
    prior_signatures = {state["signature"] for state in old_eval["states"]}
    prior_seeds = {state["simulator_seed"] for state in old_eval["states"]}
    if any(state["signature"] in prior_signatures or state["simulator_seed"] in prior_seeds for state in new_eval["states"]):
        raise RuntimeError("Repeated prior STRAP-DINO evaluation condition")
    clock = time.monotonic()
    reference = fit_source(DATASET, excluded_demo_ids=("demo_45", "demo_46"))
    fit_seconds = time.monotonic() - clock
    gr1 = environment.configure(output)
    adaptation = environment.Bank(output, "adaptation")
    evaluation = environment.Bank(output, "evaluation")
    ledger = Ledger(output / "rollouts.jsonl")
    rows = []
    env = gr1.make_env()
    try:
        clock = time.monotonic()
        policy = load_model()
        contract = InputContract(policy)
        torch.cuda.synchronize()
        model_seconds = time.monotonic() - clock
        learner = AffineControl(reference, learning=True)
        zero = AffineControl(reference, learning=False)
        static = AffineControl(reference, learning=False, enabled=False)
        dump(output / "shared/affine_k0.json", zero.export())
        k0_tag = digest(output / "shared/affine_k0.json")
        outcome, _, _ = environment.rollout(
            env, adaptation, 0, policy, contract, ledger, "ours_affine", 0, k0_tag,
            config, "adaptation", output / "adaptation/ours_affine", budget_cap=1, control=learner,
        )
        event("adaptation_finished", outcome)
        if outcome["error"] is not None or not outcome["episode_id"]:
            raise RuntimeError(f"Incomplete target adaptation: {outcome['error']}")
        clock = time.monotonic()
        update = learner.commit(outcome["episode_id"])
        update_seconds = time.monotonic() - clock
        learner.learning = False
        dump(output / "shared/affine_k1.json", learner.export())
        dump(output / "shared/update_k1.json", update)
        k1_tag = digest(output / "shared/affine_k1.json")

        def evaluate(method, budget, chosen_policy, chosen_contract, checkpoint, control=None):
            for index in range(config["evaluation_states"]):
                root = output / "evaluations" / method / f"k{budget}" / f"episode-{index}"
                row, trace, _ = environment.rollout(
                    env, evaluation, index, chosen_policy, chosen_contract, ledger,
                    method, 0, checkpoint, config, "evaluation", root,
                    record=budget == 1 and index == config["record_k1_state_index"], control=control,
                )
                event("evaluation_finished", row)
                if row["error"] is not None or not row["episode_id"]:
                    raise RuntimeError(f"Failed actual evaluation for {method}: {row['error']}")
                row["allowed_k"] = budget
                row["actual_k"] = int(method == "ours_affine" and budget == 1)
                row["mean_action_correction"] = mean(
                    math.dist(step["action"][:6], step["nominal_action"][:6]) for step in trace
                )
                dump(root / "result.json", row)
                rows.append(row)
                publish(output, rows, config)

        for budget in (1, 0):
            evaluate("ours_affine", budget, policy, contract, k1_tag if budget else k0_tag,
                     learner if budget else zero)
            evaluate("static_ours", budget, policy, contract, config["source_checkpoint_sha256"], static)
        del policy, contract
        gc.collect()
        torch.cuda.empty_cache()
        clock = time.monotonic()
        comparison_policy = load_model(adapter=True, adapter_path=strap_adapter)
        comparison_contract = InputContract(comparison_policy)
        torch.cuda.synchronize()
        comparison_load_seconds = time.monotonic() - clock
        for budget in (1, 0):
            evaluate("strap_dino_frozen", budget, comparison_policy, comparison_contract,
                     comparator["sha256"])
    finally:
        env.close()

    expected = len(config["methods"]) * len(config["budgets"]) * config["evaluation_states"]
    if len(rows) != expected or ledger.count("evaluation") != expected or ledger.count("adaptation") != 1:
        raise RuntimeError("Physical interaction count mismatch")
    for index in range(config["evaluation_states"]):
        paired = [row for row in rows if row["state_id"] == f"evaluation_{index:04d}"]
        if len(paired) != len(config["methods"]) * len(config["budgets"]) or len({row["state_signature"] for row in paired}) != 1:
            raise RuntimeError("Paired evaluation state mismatch")
    evaluation_seconds = sum(row["wall_seconds_reset_inclusive"] for row in rows)
    simulated_seconds = sum(row["simulated_seconds"] for row in rows)
    total_seconds = time.monotonic() - total_started
    timing = dict(target_wall_seconds=total_seconds, evaluation_wall_seconds=evaluation_seconds,
                  target_evaluation_and_adaptation_rollouts=len(rows) + 1, evaluation_rollouts=len(rows),
                  adaptation_rollouts=ledger.count("adaptation"), evaluation_simulated_seconds=simulated_seconds,
                  evaluation_episodes_per_hour=len(rows) * 3600 / evaluation_seconds,
                  target_whole_schedule_episodes_per_hour=(len(rows) + 1) * 3600 / total_seconds,
                  evaluation_median_episode_wall_seconds=median(row["wall_seconds_reset_inclusive"] for row in rows),
                  bank_wall_seconds=bank_seconds, source_fit_wall_seconds=fit_seconds,
                  source_model_load_seconds=model_seconds, adaptation_update_wall_seconds=update_seconds,
                  strap_load_wall_seconds=comparison_load_seconds,
                  peak_torch_allocated_bytes=max(row["peak_torch_allocated_bytes"] for row in rows))
    dump(output / "timing.json", timing)
    dump(output / "completed.json", {"timing": timing, "metrics": summarize(rows, config)})
    print(json.dumps(timing), flush=True)


if __name__ == "__main__":
    main()
