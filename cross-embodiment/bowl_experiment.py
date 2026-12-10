"""Run matched Ours, fixed SmolVLA, and ECG bowl-on-plate comparisons."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from statistics import mean, median
import time
import uuid

import numpy as np

from bowl_task import CAMERAS, GR1, HORIZON, PANDA, TASK, make_contract, make_env, reset_seeded, rollout

VARIANTS = ("diag", "affine", "memory", "posture")
OURS = tuple(f"ours_{variant}" for variant in VARIANTS)
FIXED = "static_ours"
ECG = "ecg_smolvla"
WEIGHT_SHA = "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"


def read_source(source_run, expected_hash):
    if (source_run / "exitcode").read_text().strip() != "0":
        raise RuntimeError("The Panda source process did not complete")
    protocol = json.loads((source_run / "protocol.json").read_text())
    result = json.loads((source_run / "results.json").read_text())
    if protocol["task"] != TASK or protocol["source_checkpoint_sha256"] != expected_hash:
        raise RuntimeError("Panda source task or checkpoint differs")
    if (
        not result["source_gate_passed"]
        or result["validation_episodes"] != 20
        or result["validation_successes"] < 16
    ):
        raise RuntimeError("Panda source must pass the 16-of-20 validation gate before GR1 adaptation")
    rows = [json.loads(p.read_text()) for p in sorted((source_run / "calibration").glob("episode-*.json"))]
    if len(rows) != result["calibration_episodes"]:
        raise RuntimeError("Incomplete source calibration ledger")
    records = []
    for row in rows:
        if row["role"] != "calibration" or row["reset_seed"] not in protocol["calibration_seeds"]:
            raise RuntimeError("Source fit can only read the sealed calibration bank")
        with np.load(source_run / row["trajectory"], allow_pickle=False) as file:
            records.append((row, {name: file[name] for name in file.files}))
    return result, records


def source_response(records):
    from affine_response import INTERVAL_SECONDS, MOTION_SCALE, SourceReference, _response

    def features(trace):
        actions = trace["actions"]
        pos, rot, times = trace["positions"], trace["rotations"], trace["sim_times"]
        if len(pos) != len(actions) + 1 or not np.allclose(np.diff(times), INTERVAL_SECONDS, rtol=0, atol=1e-7):
            raise RuntimeError("Source response trace does not match its 20 Hz commands")
        response = _response(pos[:-1], rot[:-1], pos[1:], rot[1:])
        history = np.vstack((np.zeros(6), response[:-1]))
        return np.column_stack((actions[:, :6], history, np.ones(len(actions)))), response

    if len(records) < 2:
        raise ValueError("A source response fit requires distinct fit and validation traces")
    fit = [features(trace) for _, trace in records[:-1]]
    x, y = (np.concatenate(part, axis=0) for part in zip(*fit))
    xt, yt = features(records[-1][1])
    coeff = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y).T
    rmse = np.sqrt(np.mean((xt @ coeff.T - yt) ** 2, axis=0)) * MOTION_SCALE
    return SourceReference(coeff[:, :6], coeff[:, 6:12], coeff[:, 12], {
        "fit_source_reset_seeds": [row["reset_seed"] for row, _ in records[:-1]],
        "holdout_source_reset_seed": records[-1][0]["reset_seed"],
        "fit_source_steps": len(x), "held_out_source_steps": len(xt),
        "rmse_physical_units_by_axis": rmse.tolist(),
    })


class Attempts:
    """Charge each physical attempt before reset and retain failure records."""

    def __init__(self, root, seed):
        self.root = root
        self.seed = seed
        self.used = {}

    def run(self, env, policy, contract, bank, index, method, condition, cap, *,
            controller=None, video=False, guide=None):
        from cross_robot_real2sim.benchmark.core import dump
        from panda_profile import event

        role = bank.role
        key = (role, method)
        used = self.used.get(key, 0)
        if role == "adaptation" and used >= cap:
            raise RuntimeError("Unreserved adaptation attempt")
        row = bank.rows[index]
        episode = uuid.uuid4().hex
        directory = self.root / role / method / condition / f"episode-{index:03d}"
        directory.mkdir(parents=True)
        policy_seed = 941000 + self.seed * 100 + index + (10000 if role == "adaptation" else 0)
        data = {
            "episode_id": episode, "role": role, "method": method, "condition": condition,
            "state_id": row["id"], "state_sha256": row["state_sha256"],
            "policy_seed": policy_seed, "reserved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        path = self.root / "rollouts.jsonl"
        event(path, event="started", **data)
        self.used[key] = used + 1
        clock = time.monotonic()
        try:
            bank.restore(env, index)
            context = guide if guide is not None else nullcontext()
            with context as stats:
                details, trajectory = rollout(
                    env, GR1, policy, contract, policy_seed, episode, controller=controller,
                    video=directory / "rollout.mp4" if video else None,
                )
            data.update(details)
            if stats is not None:
                data["ecg_guidance"] = stats.summary()
            if role == "adaptation":
                np.savez_compressed(directory / "trajectory.npz", **trajectory)
        except Exception as error:
            event(path, event="failed", **data, error=repr(error))
            raise
        data["wall_seconds_reset_inclusive"] = time.monotonic() - clock
        dump(directory / "result.json", data)
        event(path, event="finished", **data)
        return data, trajectory


def check_guidance(policy, contract, root):
    """Check the real VLA sampler on one Panda observation without stepping physics."""
    import torch
    from cross_robot_real2sim.benchmark.core import dump
    from ecg import EmbodimentClassifier, guide_policy
    from vla_pilot_processing import canonical_state

    env = make_env(PANDA, root)
    try:
        reset_seeded(env, 822999)
        pair = np.stack([env.sim.render(width=256, height=256, camera_name=name) for name in CAMERAS])
        device = contract.mean["action"].device
        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(51)
            test_classifier = EmbodimentClassifier().to(device).eval().requires_grad_(False)
            noise = torch.randn((1, 50, 32), device=device)

        def predict():
            policy.reset()
            batch = contract.batch(pair[None], canonical_state(env)[None])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                return policy.predict_action_chunk(batch, noise=noise.clone())

        nominal = predict()
        with guide_policy(policy, test_classifier, weight=0.) as off:
            identity = predict()
        with guide_policy(policy, test_classifier, weight=1.) as on:
            guided = predict()
        delta = float((nominal.float() - guided.float()).norm().item())
        if not (torch.equal(nominal, identity) and delta > 0 and off.calls == on.calls == 10):
            raise RuntimeError("ECG sampler failed zero-weight identity or nonzero guidance")
        nonzero = on.summary()
        if nonzero["max_relative_nudge"] > .200001:
            raise RuntimeError("ECG exceeded the per-step velocity cap")
        dump(root / "ecg_sampler_check.json", {
            "purpose": "implementation test with untrained classifier; no task rollouts",
            "physics_steps": 0, "zero_weight_exact_identity": True,
            "guided_chunk_l2_delta": delta, **nonzero,
        })
    finally:
        env.close()


def open_banks(root, supplied, config):
    from bowl_bank import BowlBank, make_banks

    if supplied is None:
        geometry = make_banks(root, max(config["allowed_budgets"]),
                              config["evaluation_per_available_checkpoint"], 830000 + config["seed"] * 400)
    else:
        root = supplied.resolve(strict=True)
        bank_config = json.loads((root / "protocol.json").read_text())
        for key in ("task", "source", "target", "seed", "source_checkpoint_sha256", "horizon"):
            if bank_config[key] != config[key]:
                raise RuntimeError(f"Sealed state bank disagrees on {key}")
        if (root / "exitcode").read_text().strip() != "0":
            raise RuntimeError("Sealed state bank did not complete")
        geometry = json.loads((root / "shared/geometry.json").read_text())
    adaptation = BowlBank(root, "adaptation")
    evaluation = BowlBank(root, "evaluation")
    if (len(adaptation.rows) < max(config["allowed_budgets"])
            or len(evaluation.rows) != config["evaluation_per_available_checkpoint"]):
        raise RuntimeError("Sealed state bank has different adaptation or validation counts")
    return adaptation, evaluation, geometry


def evaluation_metrics(method, budget, actual_k, adaptation_rows, evaluated):
    result = dict(method=method, budget=budget, actual_adaptation=actual_k,
                  adaptation_steps=sum(row["steps"] or 0 for row in adaptation_rows),
                  adaptation_simulated_seconds=sum(row["simulated_seconds"] or 0 for row in adaptation_rows),
                  evaluations=len(evaluated))
    invalid = sum(bool(row.get("invalid_control")) for row in adaptation_rows)
    if invalid:
        result["invalid_adaptation_attempts"] = invalid
        result["unknown_adaptation_episode_steps"] = sum(row["steps"] is None for row in adaptation_rows)
    if not evaluated:
        return dict(result, status="insufficient_data")
    distances = [row["final_bowl_xy_to_plate_m"] for row in evaluated if "final_bowl_xy_to_plate_m" in row]
    times = [row["wall_seconds_reset_inclusive"] for row in evaluated if "wall_seconds_reset_inclusive" in row]
    invalid_evaluations = sum(bool(row.get("invalid_control")) for row in evaluated)
    if invalid_evaluations:
        result["invalid_evaluations"] = invalid_evaluations
    return dict(result, status="evaluated", successes=sum(row["success"] for row in evaluated),
                mean_goal_distance_cm=100 * mean(distances) if distances else None,
                median_episode_wall_seconds=median(times) if times else None)


def restore_run(root, previous, config):
    """Copy durable artifacts to a fresh run, preserving all physical reservations."""
    from cross_robot_real2sim.benchmark.core import dump

    source = previous.resolve(strict=True)
    if (source / "exitcode").read_text().strip() == "0":
        raise RuntimeError("Resume requires an incomplete run with a recorded exit code")
    protocol = json.loads((source / "protocol.json").read_text())
    for key in ("task", "seed", "source_checkpoint_sha256", "state_bank", "methods", "allowed_budgets",
                "evaluation_per_available_checkpoint", "ecg_classifier_updates", "training", "source_random"):
        if protocol.get(key) != config.get(key):
            raise RuntimeError(f"Cannot resume a run with different {key}")
    records = [json.loads(line) for line in (source / "rollouts.jsonl").read_text().splitlines()]
    reserved = {row["episode_id"]: row for row in records if row["event"] == "started"}
    terminal = {row["episode_id"]: row for row in records if row["event"] in ("finished", "failed")}
    for episode in reserved.keys() - terminal.keys():
        records.append({**reserved[episode], "event": "failed", "error": "Interrupted after reserving scene"})
    (root / "rollouts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    for directory in ("adaptation", "evaluation", "validation"):
        data = source / directory
        if data.exists():
            shutil.copytree(data, root / directory)
    for path in (source / "shared").iterdir():
        if path.suffix in (".json", ".safetensors"):
            shutil.copy2(path, root / "shared" / path.name)
    for name in ("metrics.json", "ecg_training.json", "ecg_sampler_check.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, root / name)
    dump(root / "recovery.json", {"resume_from": str(source), "prior_exitcode": int((source / "exitcode").read_text()),
                                 "prior_reserved_attempts": len(reserved)})
    return records


def spent_attempts(records):
    prefix = defaultdict(list)
    evaluated = defaultdict(list)
    counts = Counter()
    for row in records:
        role, method = row["role"], row["method"]
        if row["event"] == "started":
            counts[role, method] += 1
            continue
        if row["event"] == "failed":
            row = dict(row, success=False, steps=None, simulated_seconds=None, invalid_control={"reason": row["error"]})
        if role == "adaptation":
            prefix[method].append(row)
        else:
            evaluated[method, row["condition"]].append(row)
    return prefix, evaluated, counts


def restore_affine(control, root, method, prefix):
    from affine_response import _response
    from reference.response_models import ResponseModel

    paths = (root / "shared").glob(f"{method}-*.json")
    snapshots = [json.loads(path.read_text()) for path in paths]
    if snapshots:
        latest = max(snapshots, key=lambda item: len(item["updates"]))
        control.model = ResponseModel.from_state_dict(latest["residual_response"])
        control.updates = latest["updates"]
    assert [item["episode_id"] for item in control.updates] == [row["episode_id"] for row in prefix[:len(control.updates)]]
    for index, row in enumerate(prefix[len(control.updates):], start=len(control.updates)):
        control.episode_id = row["episode_id"]
        trace_path = root / "adaptation" / method / "learning" / f"episode-{index:03d}" / "trajectory.npz"
        reason = row.get("error", "trajectory not available after interruption")
        if trace_path.is_file():
            with np.load(trace_path, allow_pickle=False) as trace:
                if control.model.variant == "posture" and "joint_postures" not in trace:
                    reason = "uncheckpointed legacy trajectory lacked pre-action joint posture"
                elif len(trace["actions"]):
                    positions, rotations = trace["positions"], trace["rotations"]
                    response = _response(positions[:-1], rotations[:-1], positions[1:], rotations[1:])
                    previous = np.vstack((np.zeros(6), response[:-1]))
                    for step, (action, output, history) in enumerate(zip(trace["actions"], response, previous)):
                        posture = trace["joint_postures"][step] if control.model.variant == "posture" else None
                        control.model.observe(action[:6], output, A0=control.source.action,
                                              b0=control.source.offset(history), q=posture, y_prev=history,
                                              episode_id=control.episode_id)
                    reason = None
                else:
                    reason = "no valid control intervals before interruption"
        record = control.commit(control.episode_id)
        if reason:
            record["unavailable_update_reason"] = reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--budgets", nargs="+", type=int, default=[0, 5])
    parser.add_argument("--evaluation", type=int, default=2)
    parser.add_argument("--classifier-updates", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", choices=[*OURS, FIXED, ECG], default=[*OURS, FIXED, ECG])
    parser.add_argument("--state-bank", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if (not args.budgets or args.budgets[0] != 0 or max(args.budgets) < 1 or
            args.budgets != sorted(set(args.budgets)) or args.evaluation < 1 or args.seed < 0
            or args.classifier_updates < 1 or len(args.methods) != len(set(args.methods))):
        parser.error("Use increasing unique budgets starting at zero, and positive evaluation/update counts")
    if args.resume_from and (not args.state_bank or args.prepare_only):
        parser.error("Resume uses a completed external state bank and a fresh run directory")

    root = Path.cwd()
    if not (root / "stdout.log").is_file():
        raise RuntimeError("Expected the verified HDD run directory")
    clock = time.monotonic()
    from vla_pilot_common import bootstrap

    bootstrap()
    import torch
    from safetensors.torch import load_file, save_file
    from affine_response import AffineControl
    from cross_robot_real2sim.benchmark.core import digest, dump
    from ecg import EmbodimentClassifier, executed_chunks, fit_classifier, guide_policy
    from reference.response_models import ResponseModel
    from vla_pilot_common import MATERIALS
    from vla_pilot_learning import load_model

    weight = digest(MATERIALS / "model/model.safetensors")
    if weight != WEIGHT_SHA:
        raise RuntimeError("Unexpected common SmolVLA task-trained checkpoint")
    source, records = read_source(args.source_run, weight)
    config = {
        "task": TASK, "source": PANDA, "target": GR1, "direction": "Panda to GR1",
        "source_gate": source, "source_run": str(args.source_run.resolve()),
        "methods": args.methods, "allowed_budgets": args.budgets,
        "evaluation_per_available_checkpoint": args.evaluation, "seed": args.seed,
        "source_checkpoint_sha256": weight, "horizon": HORIZON, "control_hz": 20,
        "native_success_hold_steps": 20, "ecg_guidance_weight": 1.0,
        "ecg_classifier_updates": args.classifier_updates,
        "ecg_adaptation": "frozen SmolVLA; same task and distinct calibration/evaluation states",
        "ecg_data": "successful autonomous executions; full 50-executed-action windows at 5-step stride",
        "state_bank": str(args.state_bank.resolve() if args.state_bank else root),
        "schedule": "complete each budget's validation before advancing that method's adaptation",
    }
    if args.resume_from:
        config["resume_from"] = str(args.resume_from.resolve())
    dump(root / "protocol.json", config)
    adaptation, evaluation, geometry = open_banks(root, args.state_bank, config)
    print(json.dumps({"geometry": geometry}), flush=True)
    if args.prepare_only:
        return
    (root / "shared").mkdir(exist_ok=True)
    history = restore_run(root, args.resume_from, config) if args.resume_from else []
    prefixes, previous_evaluations, reservations = spent_attempts(history)
    reference = source_response(records)
    dump(root / "shared/source_response.json", reference.export())
    source_chunks = executed_chunks(trace["actions"] for row, trace in records if row["success"])
    policy = load_model()
    contract = make_contract(policy)
    if ECG in args.methods and not (root / "ecg_sampler_check.json").is_file():
        check_guidance(policy, contract, root)
    attempts = Attempts(root, args.seed)
    attempts.used.update(reservations)
    train_env = make_env(GR1, root)
    eval_env = make_env(GR1, root)
    summaries = json.loads((root / "metrics.json").read_text()) if (root / "metrics.json").is_file() else []
    metadata = json.loads((root / "ecg_training.json").read_text()) if (root / "ecg_training.json").is_file() else []
    reported = {(row["method"], row["budget"]) for row in summaries}
    trained = {row["budget"]: row for row in metadata}
    target_successes = []
    for index, row in enumerate(prefixes[ECG]):
        if row["success"]:
            path = root / "adaptation" / ECG / "collection" / f"episode-{index:03d}" / "trajectory.npz"
            with np.load(path, allow_pickle=False) as trace:
                target_successes.append((row["episode_id"], trace["actions"]))
    controls = {
        method: AffineControl(reference, variant=method.removeprefix("ours_"),
                              posture_dof=7 if method == "ours_posture" else None)
        for method in args.methods if method in OURS
    }
    try:
        for method, control in controls.items():
            restore_affine(control, root, method, prefixes[method])
        for budget in args.budgets:
            for method in args.methods:
                if (method, budget) in reported:
                    continue
                prefix = prefixes[method]
                actual_k = 0 if method == FIXED else budget
                if len(prefix) > actual_k:
                    raise RuntimeError(f"Adaptation advanced beyond the missing validation at {method} K={budget}")
                control = controls.get(method)
                for index in range(len(prefix), actual_k):
                    row, trace = attempts.run(
                        train_env, policy, contract, adaptation, index, method,
                        "collection" if method == ECG else "learning", budget,
                        controller=control, video=method == ECG and index == 0,
                    )
                    prefix.append(row)
                    if control is not None:
                        control.commit(row["episode_id"])
                        dump(root / "shared" / f"{method}-latest.json", control.export())
                    elif row["success"]:
                        target_successes.append((row["episode_id"], trace["actions"]))

                frozen = None
                classifier = None
                if method == ECG:
                    output = root / "shared" / f"ecg-k{budget}.safetensors"
                    info = trained.get(budget)
                    if info is None:
                        target_chunks = executed_chunks(actions for _, actions in target_successes)
                        info = dict(method=ECG, budget=budget, target_successes=len(target_successes),
                                    source_chunks=len(source_chunks), target_chunks=len(target_chunks),
                                    source_successes=source["calibration_successes"],
                                    target_success_episode_ids=[episode for episode, _ in target_successes])
                        if not len(source_chunks) or not len(target_chunks):
                            info["status"] = "insufficient_data"
                        else:
                            started = time.monotonic()
                            candidate, fit = fit_classifier(
                                source_chunks, target_chunks, contract,
                                updates=args.classifier_updates, seed=270000 + args.seed,
                            )
                            temporary = output.with_suffix(".tmp")
                            save_file({k: v.cpu().contiguous() for k, v in candidate.state_dict().items()}, str(temporary))
                            temporary.replace(output)
                            info.update(status="trained", training=fit, wall_seconds=time.monotonic()-started,
                                        sha256=digest(output))
                        metadata.append(info)
                        dump(root / "ecg_training.json", metadata)
                    if info["status"] == "trained":
                        if digest(output) != info["sha256"]:
                            raise RuntimeError("ECG checkpoint digest differs from recorded weights")
                        classifier = EmbodimentClassifier()
                        classifier.load_state_dict(load_file(str(output)))
                        classifier.to("cuda").eval().requires_grad_(False)
                elif control is not None:
                    path = root / "shared" / f"{method}-k{budget}.json"
                    dump(path, control.export())
                    saved = json.loads(path.read_text())
                    frozen = AffineControl(reference, learning=False, variant=control.model.variant,
                                           posture_dof=7 if method == "ours_posture" else None)
                    frozen.model = ResponseModel.from_state_dict(saved["residual_response"])
                rows = previous_evaluations[method, f"k{budget}"]
                if method != ECG or classifier is not None:
                    for index in range(len(rows), args.evaluation):
                        context = guide_policy(policy, classifier) if classifier is not None else None
                        row, _ = attempts.run(
                            eval_env, policy, contract, evaluation, index, method, f"k{budget}",
                            cap=0, controller=frozen, guide=context,
                            video=index == 0 and budget == max(args.budgets),
                        )
                        rows.append(row)
                metric = evaluation_metrics(method, budget, actual_k, prefix, rows)
                summaries.append(metric)
                dump(root / "metrics.json", summaries)
                print(json.dumps({"validation": metric}), flush=True)
    finally:
        eval_env.close()
        train_env.close()
    dump(root / "completed.json", {
        "metrics": summaries, "source": source, "runtime_seconds": time.monotonic() - clock,
        "adaptation": sum(count for (role, _), count in attempts.used.items() if role == "adaptation"),
        "evaluation": sum(count for (role, _), count in attempts.used.items() if role == "evaluation"),
    })


if __name__ == "__main__":
    main()
