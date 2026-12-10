"""Validate the DCC and ECC SmolVLA ports on each sealed random GR1 prefix."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from bowl_experiment import (Attempts, WEIGHT_SHA, evaluation_metrics, open_banks,
                             read_source, restore_run, spent_attempts)
from bowl_task import GR1, HORIZON, PANDA, TASK, make_contract, make_env


def random_source_transitions(root, frame):
    if (root / "exitcode").read_text().strip() != "0":
        raise RuntimeError("Panda random collection did not complete")
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["task"] != TASK or protocol["source"] != PANDA or protocol["horizon"] != HORIZON:
        raise RuntimeError("Unexpected Panda random-collection protocol")
    ledger = [json.loads(line) for line in (root / "source_random.jsonl").read_text().splitlines()]
    rows = [row for row in ledger if row["event"] == "finished"]
    ids = [row["episode_id"] for row in rows]
    if (len(rows) != protocol["episodes"] or len(set(ids)) != len(ids) or len(ledger) != 2 * len(ids)
            or [row["episode_id"] for row in ledger if row["event"] == "started"] != ids):
        raise RuntimeError("Panda random-collection ledger is incomplete")
    episodes = []
    for row in rows:
        if row["queries"] != 0:
            raise RuntimeError("Unexpected source policy use in random collection")
        with np.load(root / row["trajectory"], allow_pickle=False) as trace:
            episodes.append(frame.transitions(trace))
    return episodes, ids


def restore_target_traces(root, rows, records, frame, sealed_budget):
    """Keep prior control intervals before any simulator-time discontinuity."""
    from affine_response import INTERVAL_SECONDS
    from cross_robot_real2sim.benchmark.core import dump

    episodes = []
    excluded = []
    for index, row in enumerate(rows):
        if row["event"] == "failed":
            continue
        folder = root / "adaptation/cycles_random/collection" / f"episode-{index:03d}"
        path = folder / "trajectory.npz"
        with np.load(path, allow_pickle=False) as stored:
            trace = {key: stored[key] for key in stored.files}
        times = trace["sim_times"]
        wrong = np.flatnonzero(~np.isclose(np.diff(times), INTERVAL_SECONDS, rtol=0, atol=1e-7))
        if len(wrong):
            if index < sealed_budget:
                raise RuntimeError("Invalid dynamics in a prefix already used by a sealed model")
            valid = int(wrong[0])
            row.update(invalid_control={"reason": "legacy_simulator_control_time_discontinuity",
                                        "step_index": valid, "time_before": float(times[valid]),
                                        "time_after": float(times[valid + 1])},
                       attempted_control_steps=row["steps"], steps=valid, success=False,
                       simulated_seconds=float(times[valid] - times[0]))
            row.pop("final_bowl_xy_to_plate_m")
            for key in ("positions", "rotations", "sim_times"):
                trace[key] = trace[key][:valid + 1]
            for key in ("actions", "joint_postures"):
                if key in trace:
                    trace[key] = trace[key][:valid]
            np.savez_compressed(path, **trace)
            dump(folder / "result.json", row)
            excluded.append(row["episode_id"])
        episodes.append(frame.transitions(trace))
    if excluded:
        log = root / "rollouts.jsonl"
        temporary = log.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in records))
        temporary.replace(log)
        recovery = json.loads((root / "recovery.json").read_text())
        dump(root / "recovery.json", dict(recovery, sanitized_trajectory_ids=excluded))
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--source-random", type=Path, required=True)
    parser.add_argument("--state-bank", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(0, 101, 10)))
    parser.add_argument("--evaluation", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--auxiliary-steps", type=int, default=1000)
    parser.add_argument("--phases", type=int, default=4)
    parser.add_argument("--phase-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if (args.budgets != sorted(set(args.budgets)) or args.budgets[0] != 0 or max(args.budgets) < 1
            or args.seed < 0 or min(args.evaluation, args.auxiliary_steps, args.phases, args.phase_steps, args.batch_size) < 1):
        parser.error("Use increasing budgets starting at zero, with positive validation and training counts")
    root = Path.cwd()
    if not (root / "stdout.log").is_file():
        raise RuntimeError("Expected the verified HDD run directory")
    from vla_pilot_common import bootstrap

    bootstrap()
    import torch
    from safetensors.torch import load_file, save_file
    from bowl_cycles import METHODS, PoseFeatures, Transfer, CycleControl, dcc, ecc, replay
    from cross_robot_real2sim.benchmark.core import digest, dump
    from vla_pilot_common import MATERIALS
    from vla_pilot_learning import load_model

    started = time.monotonic()
    weight = digest(MATERIALS / "model/model.safetensors")
    if weight != WEIGHT_SHA:
        raise RuntimeError("Unexpected common SmolVLA task-trained checkpoint")
    source_gate, _ = read_source(args.source_run, weight)
    settings = {key: getattr(args, key) for key in ("auxiliary_steps", "phases", "phase_steps", "batch_size")}
    random_method = "cycles_random"
    config = dict(
        task=TASK, source=PANDA, target=GR1, seed=args.seed, horizon=HORIZON, control_hz=20,
        source_checkpoint_sha256=weight, source_gate=source_gate, methods=list(METHODS), allowed_budgets=args.budgets,
        evaluation_per_available_checkpoint=args.evaluation, state_bank=str(args.state_bank.resolve()),
        source_random=str(args.source_random.resolve()), target_collection=random_method,
        collection="independent uniform per-tick 7D OSC commands in [-1, 1]; both methods charged the full prefix",
        training=settings, fit="fresh per budget, fixed updates; validation never selects models",
        provenance={"dcc_smolvla": {"type": "paper reimplementation and VLA-adapted morphology variant",
                                   "official_morphology_reference_commit": "994eaeeaaf3d29e0da46b1ae4a6228158a2bdcf3"},
                    "ecc_smolvla": {"type": "paper reimplementation and VLA-adapted variant",
                                   "reference": "https://arxiv.org/html/2403.02018v1"}},
    )
    train_bank, eval_bank, _ = open_banks(root, args.state_bank, config)
    frame = PoseFeatures(np.asarray(train_bank.rows[0]["canonical_state"][:6]),
                         train_bank.calibration["state_rotation_offset"])
    source_episodes, source_ids = random_source_transitions(args.source_random, frame)
    source = replay(source_episodes)
    config["source_random_episodes"] = len(source_ids)
    config["source_random_steps"] = len(source[0])
    if args.resume_from:
        config["resume_from"] = str(args.resume_from.resolve())
    dump(root / "protocol.json", config)
    (root / "shared").mkdir()
    history = restore_run(root, args.resume_from, config) if args.resume_from else []
    (root / "validation").mkdir(exist_ok=True)
    prefixes, previous_evaluations, reservations = spent_attempts(history)
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else []
    reported = {(row["method"], row["budget"]): row for row in metrics}
    rows = prefixes[random_method]
    sealed_budget = max((row["budget"] for row in metrics), default=0)
    target_episodes = restore_target_traces(root, rows, history, frame, sealed_budget)
    policy = load_model()
    contract = make_contract(policy)
    attempts = Attempts(root, args.seed)
    attempts.used.update(reservations)
    train_env, eval_env = make_env(GR1, root), make_env(GR1, root)
    try:
        for budget in args.budgets:
            if all((method, budget) in reported for method in METHODS):
                continue
            if len(rows) > budget:
                raise RuntimeError(f"Random collection advanced beyond missing validation at K={budget}")
            for index in range(len(rows), budget):
                result, trace = attempts.run(train_env, None, None, train_bank, index,
                                             random_method, "collection", cap=budget)
                rows.append(result)
                target_episodes.append(frame.transitions(trace))
            stage = []
            if budget:
                target = replay(target_episodes)
            for method_index, (method, fit) in enumerate(zip(METHODS, (dcc, ecc))):
                if (method, budget) in reported:
                    stage.append(reported[method, budget])
                    continue
                evaluations = previous_evaluations[method, f"k{budget}"]
                if budget:
                    checkpoint = root / "shared" / f"{method}-k{budget}.safetensors"
                    manifest = checkpoint.with_suffix(".json")
                    target_ids = [row["episode_id"] for row in rows]
                    if manifest.is_file():
                        saved = json.loads(manifest.read_text())
                        if (saved["checkpoint_sha256"] != digest(checkpoint) or saved["source_episode_ids"] != source_ids
                                or saved["target_episode_ids"] != target_ids):
                            raise RuntimeError("Checkpoint provenance differs from the validation prefix")
                    else:
                        fit_start = time.monotonic()
                        seed = 481000 + 100 * args.seed + method_index
                        with torch.random.fork_rng(devices=[]):
                            torch.manual_seed(seed)
                            model, objectives = fit(source, target, torch.Generator().manual_seed(seed + 1), **settings)
                        temporary = checkpoint.with_suffix(".tmp")
                        save_file({name: value.detach().contiguous() for name, value in model.state_dict().items()}, str(temporary))
                        temporary.replace(checkpoint)
                        dump(manifest, {
                            "method": method, "budget": budget, "checkpoint_sha256": digest(checkpoint),
                            "source_episode_ids": source_ids, "target_episode_ids": target_ids,
                            "training": settings, "seed": seed, "objectives": objectives,
                            "fit_wall_seconds": time.monotonic() - fit_start,
                        })
                    with torch.random.fork_rng(devices=[]):
                        frozen = Transfer(method)
                    frozen.load_state_dict(load_file(str(checkpoint)))
                    controller = CycleControl(frozen, frame)
                    for index in range(len(evaluations), args.evaluation):
                        result, _ = attempts.run(eval_env, policy, contract, eval_bank, index,
                                                 method, f"k{budget}", cap=0, controller=controller,
                                                 video=index == 0 and budget == max(args.budgets))
                        evaluations.append(result)
                metric = evaluation_metrics(method, budget, budget, rows, evaluations)
                stage.append(metric)
                metrics.append(metric)
                dump(root / "metrics.json", metrics)
                print(json.dumps({"validation": metric}), flush=True)
            dump(root / "validation" / f"k{budget}.json", stage)
    finally:
        eval_env.close()
        train_env.close()
    dump(root / "completed.json", {
        "metrics": metrics, "runtime_seconds": time.monotonic() - started,
        "adaptation": len(rows), "evaluation": sum(metric["evaluations"] for metric in metrics),
        "shared_physical_collection": True,
    })


if __name__ == "__main__":
    main()
