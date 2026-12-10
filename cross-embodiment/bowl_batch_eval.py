"""Add paired GR1 validation scenes with batched frozen SmolVLA inference."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import shutil
from statistics import mean, median
import time
import traceback
import uuid

import numpy as np

from bowl_task import CHUNK_STEPS, GR1, HORIZON, PANDA, make_contract, make_env, rollout_steps


WORKERS = {"ours_affine": "affine", "ours_diag": "diag", "ours_memory": "memory", "ours_posture": "posture",
           "static_ours": "ecg", "ecg_smolvla": "ecg", "dcc_smolvla": "cycles", "ecc_smolvla": "cycles"}
FRAME_SHAPE = (2, 256, 256, 3)
BUDGETS = tuple(range(0, 101, 10))


def latest_worker(prefix, name):
    origin = prefix.with_name(f"{prefix.name}-{name}")
    recoveries = [path for path in prefix.parent.glob(f"{origin.name}-r*")
                  if path.name.removeprefix(f"{origin.name}-r").isdigit()]
    return max(recoveries, key=lambda path: int(path.name.rsplit("-r", 1)[-1]), default=origin)


def verify_banks(previous, expanded, scenes):
    for root in (previous, expanded):
        if (root / "exitcode").read_text().strip() != "0":
            raise RuntimeError("Validation requires two completed sealed state banks")
    for relative in ("states/adaptation.json", "shared/camera_calibration.npz"):
        if relative.endswith(".json") and (previous / relative).read_bytes() != (expanded / relative).read_bytes():
            raise RuntimeError("Expanded bank changed the adaptation states")
        if relative.endswith(".npz"):
            with np.load(previous / relative, allow_pickle=False) as a, np.load(expanded / relative, allow_pickle=False) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
    before = json.loads((previous / "states/evaluation.json").read_text())
    after = json.loads((expanded / "states/evaluation.json").read_text())
    if len(before) != 2 or len(after) != scenes or before != after[:2]:
        raise RuntimeError("Expanded validation bank changed the two existing evaluation scenes")
    if len({row["state_sha256"] for row in after}) != scenes:
        raise RuntimeError("Validation states must be distinct")
    return after


def controller_for(method, checkpoint, reference, frame):
    if method.startswith("ours_"):
        from affine_response import AffineControl
        from reference.response_models import ResponseModel

        variant = method.removeprefix("ours_")
        state = json.loads(Path(checkpoint).read_text())
        control = AffineControl(reference, learning=False, variant=variant,
                                posture_dof=7 if variant == "posture" else None)
        control.model = ResponseModel.from_state_dict(state["residual_response"])
        return control
    if method in ("dcc_smolvla", "ecc_smolvla"):
        from bowl_cycles import CycleControl, Transfer
        from safetensors.torch import load_file

        model = Transfer(method)
        model.load_state_dict(load_file(checkpoint))
        return CycleControl(model, frame)
    return None


def simulate(pipe, name, count, slot, sim_root, bank_root, reference):
    """Own one MuJoCo/EGL context throughout the frozen validation session."""
    memory = None
    env = None
    try:
        sim_root.mkdir(parents=True)
        os.chdir(sim_root)
        os.environ["LIBERO_CONFIG_PATH"] = str(sim_root / "libero-config")
        from vla_pilot_common import bootstrap

        bootstrap()
        import torch
        from bowl_bank import BowlBank
        from bowl_cycles import PoseFeatures

        torch.set_num_threads(1)
        memory = shared_memory.SharedMemory(name=name)
        pixels = np.ndarray((count, *FRAME_SHAPE), dtype=np.uint8, buffer=memory.buf)[slot]
        bank = BowlBank(bank_root, "evaluation")
        train = BowlBank(bank_root, "adaptation")
        frame = PoseFeatures(np.asarray(train.rows[0]["canonical_state"][:6]),
                             train.calibration["state_rotation_offset"])
        env = make_env(GR1, sim_root, eager_camera_obs=False)
        controller = None
        cached_model = None
        pipe.send(("ready", None))
        while (work := pipe.recv()) is not None:
            method, checkpoint, index, policy_seed, episode_id = work
            if (method, checkpoint) != cached_model:
                controller = controller_for(method, checkpoint, reference, frame)
                cached_model = method, checkpoint
            began = time.monotonic()
            bank.restore(env, index)
            episode = rollout_steps(env, GR1, policy_seed, episode_id, controller=controller)
            try:
                images, state = next(episode)
                while True:
                    pixels[:] = images
                    pipe.send(("query", state))
                    images, state = episode.send(pipe.recv())
            except StopIteration as finished:
                details, _ = finished.value
                details["wall_seconds_reset_inclusive"] = time.monotonic() - began
                pipe.send(("finished", details))
            finally:
                episode.close()
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        if memory is not None:
            memory.close()
        pipe.close()


def guidance_rows(stats, size):
    import torch

    ratios = torch.stack(stats.ratios).cpu().numpy()
    caps = torch.stack(stats.caps).cpu().numpy()
    if ratios.shape != (10, size) or stats.calls != 10:
        raise RuntimeError("Expected ten ECG denoising calls per batched request")
    return [(float(ratios[:, i].max()), float(ratios[:, i].sum()), int((caps[:, i] < 1).sum()))
            for i in range(size)]


def infer(policy, contract, images, states, noise, classifier):
    import torch
    from ecg import guide_policy

    began = time.monotonic()
    context = nullcontext() if classifier is None else guide_policy(policy, classifier)
    policy.reset()
    batch = contract.batch(images, states)
    with context as stats, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = policy.predict_action_chunk(batch, noise=noise)
    actions = contract.decode(predicted)[:, :CHUNK_STEPS]
    traces = [None] * len(actions) if stats is None else guidance_rows(stats, len(actions))
    delay = time.monotonic() - began
    if actions.shape != (len(images), CHUNK_STEPS, 7) or not np.isfinite(actions).all():
        raise RuntimeError("Batched SmolVLA returned invalid commands")
    return actions, delay, traces


def infer_with_memory_retry(policy, contract, images, states, noise, classifier):
    import torch

    try:
        return infer(policy, contract, images, states, noise, classifier)
    except torch.cuda.OutOfMemoryError:
        if len(images) == 1:
            raise
    torch.cuda.empty_cache()
    middle = len(images) // 2
    a, at, ag = infer_with_memory_retry(policy, contract, images[:middle], states[:middle], noise[:middle], classifier)
    b, bt, bg = infer_with_memory_retry(policy, contract, images[middle:], states[middle:], noise[middle:], classifier)
    return np.concatenate((a, b)), at+bt, ag+bg


def samples(policy, generators):
    import torch

    shape = (1, policy.model.config.chunk_size, policy.model.config.max_action_dim)
    return torch.cat([torch.normal(0., 1., size=shape, dtype=torch.float32, device="cuda", generator=g)
                      for g in generators])


def verify_speed_contract(root, bank_root, policy, contract, group_size):
    """Check identical observations/physics and defined BF16 batch tolerances on a development scene."""
    import torch
    from bowl_bank import BowlBank
    from cross_robot_real2sim.benchmark.core import dump

    if policy.config.n_obs_steps != 1 or policy.model._rtc_enabled():
        raise RuntimeError("Batched evaluation requires single-observation SmolVLA with RTC disabled")
    bank = BowlBank(bank_root, "adaptation")
    recorded = []
    for eager in (True, False):
        env = make_env(GR1, root, eager_camera_obs=eager)
        try:
            bank.restore(env, 0)
            inputs = []
            episode = rollout_steps(env, GR1, 952811, "runtime-verification", horizon=20)
            generator = np.random.default_rng(97285)
            began = time.monotonic()
            try:
                images, state = next(episode)
                while True:
                    inputs.append((images.copy(), state.copy()))
                    images, state = episode.send((generator.uniform(-.2, .2, (CHUNK_STEPS, 7)), 0.))
            except StopIteration as end:
                details, trajectory = end.value
                if details["steps"] != 20 or details["invalid_control"]:
                    raise RuntimeError("Physics-equivalence check was interrupted")
                recorded.append((inputs, trajectory, time.monotonic() - began))
            finally:
                episode.close()
        finally:
            env.close()
    eager, lazy = recorded
    for a, b in zip(eager[0], lazy[0]):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    for key in eager[1]:
        np.testing.assert_array_equal(eager[1][key], lazy[1][key])
    inputs = [lazy[0][index % len(lazy[0])] for index in range(group_size)]
    images, states = [np.stack(x) for x in zip(*inputs)]
    seeds = [982044 + index for index in range(group_size)]
    generator = lambda seed: torch.Generator(device="cuda").manual_seed(seed)
    noise = samples(policy, [generator(seed) for seed in seeds])
    torch.manual_seed(seeds[0])
    torch.testing.assert_close(policy.model.sample_noise(noise[:1].shape, noise.device), noise[:1], rtol=0, atol=0)
    single = np.concatenate([infer(policy, contract, images[i:i+1], states[i:i+1], noise[i:i+1], None)[0]
                             for i in range(group_size)])
    profile = []
    selected = 1
    best = float("inf")
    for size in sorted({1, min(2, group_size), min(4, group_size), min(8, group_size),
                        min(12, group_size), group_size}):
        try:
            action, _, _ = infer(policy, contract, images[:size], states[:size], noise[:size], None)
        except torch.cuda.OutOfMemoryError:
            profile.append(dict(size=size, status="gpu_memory_limit"))
            continue
        error = float(np.max(np.abs(action - single[:size])))
        jaw_equal = bool(np.array_equal(np.sign(action[..., 6]), np.sign(single[:size, ..., 6])))
        times = [infer(policy, contract, images[:size], states[:size], noise[:size], None)[1] for _ in range(3)]
        per_request = median(times) / size
        profile.append(dict(size=size, max_absolute_action_delta=error, jaw_sign_equal=jaw_equal,
                            median_batch_wall_seconds=median(times), per_request_seconds=per_request))
        if jaw_equal and error <= .05 and per_request < best:
            selected, best = size, per_request
    result = dict(eager_wall_seconds=eager[2], lazy_wall_seconds=lazy[2], executed_steps_per_probe=20,
                  exact_camera_and_physics=True, action_delta_tolerance=.05, selected_batch_size=selected, profiles=profile)
    dump(root / "runtime_verification.json", result)
    print(json.dumps({"runtime_verification": result}), flush=True)
    torch.cuda.empty_cache()
    return selected


def supplemental(root, pool, pixels, policy, contract, scenes, method, budget, checkpoint, classifier, finished):
    import torch
    from cross_robot_real2sim.benchmark.core import dump
    from panda_profile import event

    journal = root / "rollouts.jsonl"
    active = {}
    spent = {row["state_id"] for row in finished}
    next_scene = iter(index for index, row in enumerate(scenes) if index >= 2 and row["id"] not in spent)

    def schedule(slot):
        index = next(next_scene, None)
        if index is None:
            return False
        scene = scenes[index]
        row = dict(episode_id=uuid.uuid4().hex, role="evaluation", method=method, condition=f"k{budget}",
                   state_id=scene["id"], state_sha256=scene["state_sha256"], policy_seed=941200+index,
                   reserved_at_utc=datetime.now(timezone.utc).isoformat())
        path = root / "evaluation" / method / f"k{budget}" / f"episode-{index:03d}"
        path.mkdir(parents=True)
        event(journal, event="started", **row)
        active[slot] = (row, path, torch.Generator(device="cuda").manual_seed(row["policy_seed"]), [])
        pool[slot].send((method, checkpoint, index, row["policy_seed"], row["episode_id"]))
        return True

    for slot in range(len(pool)):
        if not schedule(slot):
            break
    while active:
        requests = {}
        for slot in tuple(active):
            event_type, content = pool[slot].recv()
            if event_type == "query":
                requests[slot] = content
                continue
            row, path, _, traces = active.pop(slot)
            if event_type == "error":
                event(journal, event="failed", **row, error=content)
                raise RuntimeError(content)
            if event_type != "finished":
                raise RuntimeError(f"Unexpected simulator message {event_type}")
            row.update(content)
            row["batch_inference"] = True
            if traces:
                row["ecg_guidance"] = dict(denoising_calls=10*len(traces), max_relative_nudge=max(t[0] for t in traces),
                                           mean_relative_nudge=sum(t[1] for t in traces)/(10*len(traces)),
                                           cap_fraction=sum(t[2] for t in traces)/(10*len(traces)))
            dump(path / "result.json", row)
            event(journal, event="finished", **row)
            finished.append(row)
            schedule(slot)
        if requests:
            indexes = list(requests)
            noise = samples(policy, [active[slot][2] for slot in indexes])
            actions, delay, traces = infer_with_memory_retry(policy, contract, pixels[indexes],
                                                             np.stack(list(requests.values())), noise, classifier)
            for slot, chunk, trace in zip(indexes, actions, traces):
                if trace is not None:
                    active[slot][3].append(trace)
                pool[slot].send((chunk, delay))
    return finished


def ready_snapshot(prefix, method, budget):
    run = latest_worker(prefix, WORKERS[method])
    path = run / "metrics.json"
    if not path.is_file():
        return None
    metric = next((row for row in json.loads(path.read_text()) if row["method"] == method and row["budget"] == budget), None)
    return (run, metric) if metric is not None else None


def restore_validation(root, previous, scenes):
    from cross_robot_real2sim.benchmark.core import dump

    evaluations = defaultdict(list)
    metrics = []
    if previous is None:
        return evaluations, metrics
    if (previous / "exitcode").read_text().strip() == "0":
        raise RuntimeError("Resume requires an interrupted validation run")
    log = previous / "rollouts.jsonl"
    records = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    starts = {row["episode_id"]: row for row in records if row["event"] == "started"}
    finished = {row["episode_id"]: row for row in records if row["event"] in ("finished", "failed")}
    states = {row["id"]: row["state_sha256"] for row in scenes[2:]}
    for episode, row in starts.items():
        if row["state_sha256"] != states.get(row["state_id"]) or row["method"] not in WORKERS:
            raise RuntimeError("Cannot resume validation with a different set of sealed scenes")
        if episode not in finished:
            finished[episode] = dict(row, event="failed", error="Interrupted after reserving scene")
            records.append(finished[episode])
        outcome = finished[episode]
        if outcome["event"] == "failed":
            outcome = dict(outcome, success=False, simulated_seconds=0., invalid_control={"reason": outcome["error"]})
        evaluations[row["method"], row["condition"]].append(outcome)
    (root / "rollouts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    if (previous / "evaluation").exists():
        shutil.copytree(previous / "evaluation", root / "evaluation")
    if (previous / "metrics.json").is_file():
        metrics = json.loads((previous / "metrics.json").read_text())
        dump(root / "metrics.json", metrics)
    dump(root / "recovery.json", {"resume_from": str(previous), "reservations": len(starts)})
    return evaluations, metrics


def evaluate(root, prefix, pool, pixels, policy, contract, scenes, previous, metrics):
    from cross_robot_real2sim.benchmark.core import digest, dump
    from ecg import EmbodimentClassifier
    from safetensors.torch import load_file

    complete = {(row["method"], row["budget"]) for row in metrics}
    pending = [(method, budget) for budget in BUDGETS for method in WORKERS if (method, budget) not in complete]
    while pending:
        completed_stage = False
        for method, budget in tuple(pending):
            ready = ready_snapshot(prefix, method, budget)
            if ready is None:
                continue
            run, metric = ready
            combined = dict(metric, initial_run=run.name, supplemental_evaluations=0)
            if metric["status"] == "evaluated":
                before = [json.loads(p.read_text()) for p in sorted((run / "evaluation" / method / f"k{budget}").glob("episode-*/result.json"))]
                for row in before:
                    if row["state_sha256"] not in {scene["state_sha256"] for scene in scenes[:2]}:
                        raise RuntimeError("Existing validation trials disagreed with the paired state bank")
                checkpoint = None
                classifier = None
                if method.startswith("ours_"):
                    checkpoint = str(run / "shared" / f"{method}-k{budget}.json")
                elif method != "static_ours":
                    checkpoint_name = "ecg" if method == "ecg_smolvla" else method
                    checkpoint = str(run / "shared" / f"{checkpoint_name}-k{budget}.safetensors")
                    if method == "ecg_smolvla":
                        info = next(item for item in json.loads((run / "ecg_training.json").read_text()) if item["budget"] == budget)
                        if digest(checkpoint) != info["sha256"]:
                            raise RuntimeError("Original ECG checkpoint changed")
                        classifier = EmbodimentClassifier().to("cuda").eval().requires_grad_(False)
                        classifier.load_state_dict(load_file(checkpoint))
                began = time.monotonic()
                extra = supplemental(root, pool, pixels, policy, contract, scenes, method, budget, checkpoint,
                                     classifier, previous[method, f"k{budget}"])
                wall = time.monotonic() - began
                all_rows = before + extra
                distance = [row["final_bowl_xy_to_plate_m"] for row in all_rows if "final_bowl_xy_to_plate_m" in row]
                inclusive = [row["wall_seconds_reset_inclusive"] for row in all_rows if "wall_seconds_reset_inclusive" in row]
                combined.update(evaluations=metric["evaluations"] + len(extra),
                                successes=metric["successes"] + sum(row["success"] for row in extra),
                                supplemental_evaluations=len(extra), supplemental_wall_seconds=wall,
                                supplemental_sim_seconds=sum(row["simulated_seconds"] for row in extra),
                                invalid_evaluations=metric.get("invalid_evaluations",0)+sum(bool(row.get("invalid_control")) for row in extra),
                                mean_goal_distance_cm=100*mean(distance) if distance else None,
                                median_episode_wall_seconds=median(inclusive) if inclusive else None)
                if combined["evaluations"] != len(scenes):
                    raise RuntimeError("Validation did not cover every requested scene")
            metrics.append(combined)
            pending.remove((method, budget))
            dump(root / "metrics.json", metrics)
            print(json.dumps({"validation": combined}), flush=True)
            completed_stage = True
        if not completed_stage:
            time.sleep(3)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--old-bank", type=Path, required=True)
    parser.add_argument("--expanded-bank", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.scenes < 20 or args.workers < 1:
        parser.error("Use at least 20 scenes and a positive simulator worker count")
    root = Path.cwd()
    if not (root / "stdout.log").is_file():
        raise RuntimeError("Expected the verified HDD run directory")
    from vla_pilot_common import bootstrap

    started = time.monotonic()
    bootstrap()
    from bowl_experiment import WEIGHT_SHA, read_source, source_response
    from cross_robot_real2sim.benchmark.core import digest, dump
    from vla_pilot_common import MATERIALS
    from vla_pilot_learning import load_model

    if digest(MATERIALS / "model/model.safetensors") != WEIGHT_SHA:
        raise RuntimeError("Unexpected common SmolVLA task-trained checkpoint")
    _, records = read_source(args.source_run, WEIGHT_SHA)
    reference = source_response(records)
    scenes = verify_banks(args.old_bank, args.expanded_bank, args.scenes)
    previous, completed = restore_validation(root, args.resume_from, scenes)
    policy = load_model()
    contract = make_contract(policy)
    count = verify_speed_contract(root, args.expanded_bank, policy, contract, args.workers)
    memory = shared_memory.SharedMemory(create=True, size=int(count*np.prod(FRAME_SHAPE)))
    pixels = np.ndarray((count, *FRAME_SHAPE), dtype=np.uint8, buffer=memory.buf)
    context = mp.get_context("spawn")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    pool, processes = [], []
    try:
        for slot in range(count):
            parent, child = context.Pipe()
            process = context.Process(target=simulate, args=(child, memory.name, count, slot,
                                      root / "simulators" / f"{slot:02d}", args.expanded_bank, reference))
            process.start()
            child.close()
            pool.append(parent)
            processes.append(process)
        for pipe in pool:
            status, detail = pipe.recv()
            if status != "ready":
                raise RuntimeError(detail)
        metrics = evaluate(root, args.campaign, pool, pixels, policy, contract, scenes, previous, completed)
        dump(root / "completed.json", dict(metrics=metrics, runtime_seconds=time.monotonic()-started,
                                          total_supplemental=sum(row["supplemental_evaluations"] for row in metrics),
                                          simulator_workers=count))
    finally:
        for pipe in pool:
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        for process in processes:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for pipe in pool:
            pipe.close()
        memory.close()
        memory.unlink()


if __name__ == "__main__":
    main()
