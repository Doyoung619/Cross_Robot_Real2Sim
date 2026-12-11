"""Runtime setup for the standardized benchmark environment.

Call bootstrap() before anything imports LIBERO. It

- writes this checkout's own LIBERO config and points LIBERO_CONFIG_PATH at it, so the
  shared ~/.libero/config.yaml (used by other projects on this account) is never read;
- points LIBERO's scene assets at the pinned copy on the shared data disk;
- checks that the pinned simulator versions and paths are the ones actually loaded.

Run with the shared environment, e.g.
    PYTHONPATH=src /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I ...
(-I keeps user site-packages out; PYTHONPATH is ignored under -I, so scripts add src/ themselves).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("XR2S_DATA_ROOT", "/mnt/data-hdd/cross_robot_real2sim_data"))
DATASET_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
ASSETS_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
DATASET_DIR = DATA_ROOT / "libero" / DATASET_REVISION[:12]
ASSETS_DIR = DATA_ROOT / "libero_assets" / ASSETS_REVISION[:12]
VERSIONS = {"robosuite": "1.4.0", "mujoco": "3.3.7"}
CONTROL_FREQ = 20

# All 10 LIBERO-Goal tasks (the benchmark's first task set, start-state banks v1).
LIBERO_GOAL_TASKS = (
    "open_the_middle_drawer_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_bowl_on_the_stove",
    "put_the_bowl_on_top_of_the_cabinet",
    "put_the_cream_cheese_in_the_bowl",
    "put_the_wine_bottle_on_the_rack",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "turn_on_the_stove",
)

# The benchmark's tasks (spec §3, T1..T10): the highest-GR1-reach task for each of 10 different skills
# (results/gr1_reach_survey_20261211T040307Z). LIBERO-Goal tasks are plain stems, others `suite/stem`.
TASKS = (
    "put_the_bowl_on_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "libero_90/KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl",
    "libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate",
    "libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet",
    "libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it",  # replaced KITCHEN_SCENE6_close_the_microwave (GR1 failed achievability, spec §9.3)
    "libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
)

_BOOTSTRAPPED = False


def _libero_package_dir() -> Path:
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("LIBERO (hf-libero) is not installed in this interpreter")
    return Path(list(spec.submodule_search_locations)[0]) / "libero"


def bootstrap() -> dict:
    """Configure LIBERO and rendering for this checkout. Safe to call more than once."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return paths()
    if "libero.libero" in sys.modules:
        raise RuntimeError("libero.libero was imported before bootstrap(); its config path is already fixed")
    for name, path in (("dataset", DATASET_DIR), ("assets", ASSETS_DIR)):
        if not path.is_dir():
            raise FileNotFoundError(f"Pinned {name} folder missing: {path} (see scripts/fetch_libero_*.py)")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

    package = _libero_package_dir()
    config_dir = REPO_ROOT / ".cache" / "libero_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = (
        f"benchmark_root: {package}\n"
        f"bddl_files: {package / 'bddl_files'}\n"
        f"init_states: {package / 'init_files'}\n"
        f"datasets: {DATASET_DIR}\n"
        f"assets: {ASSETS_DIR}\n"
    )
    config_file = config_dir / "config.yaml"
    if not config_file.exists() or config_file.read_text() != config:
        # Atomic replace: parallel workers may read the file while another one writes it.
        temporary = config_dir / f"config.yaml.{os.getpid()}.tmp"
        temporary.write_text(config)
        temporary.replace(config_file)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)

    import mujoco
    import robosuite
    import libero.libero as libero_paths

    libero_paths._assets_path_cache = str(ASSETS_DIR)
    loaded = {"robosuite": robosuite.__version__, "mujoco": mujoco.__version__}
    if loaded != VERSIONS:
        raise RuntimeError(f"Simulator versions {loaded} differ from the pinned {VERSIONS}")
    if Path(libero_paths.get_assets_path()) != ASSETS_DIR:
        raise RuntimeError(f"LIBERO assets resolve to {libero_paths.get_assets_path()}, expected {ASSETS_DIR}")
    if Path(libero_paths.get_libero_path("bddl_files")) != package / "bddl_files":
        raise RuntimeError("LIBERO did not load this checkout's config (check LIBERO_CONFIG_PATH)")
    _BOOTSTRAPPED = True
    return paths()


def paths() -> dict:
    package = _libero_package_dir()
    return dict(dataset=str(DATASET_DIR), assets=str(ASSETS_DIR), bddl_files=str(package / "bddl_files"),
                init_files=str(package / "init_files"), libero_config=os.environ.get("LIBERO_CONFIG_PATH"))


SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90")


def split_task(task: str) -> tuple[str, str]:
    """`stem` means a LIBERO-Goal task (the benchmark's own); other suites are named `suite/stem`."""
    suite, _, stem = task.rpartition("/")
    suite = suite or "libero_goal"
    if suite not in SUITES:
        raise KeyError(f"Unknown LIBERO suite {suite!r} in task {task!r}")
    if suite == "libero_goal" and stem not in LIBERO_GOAL_TASKS:
        raise KeyError(f"Unknown task {task!r}")
    return suite, stem


def suite_tasks(suite: str) -> list[str]:
    """All tasks of a LIBERO suite, as `suite/stem` (plain stems for libero_goal)."""
    if suite == "libero_goal":
        return list(LIBERO_GOAL_TASKS)
    if suite not in SUITES:
        raise KeyError(f"Unknown LIBERO suite {suite!r}")
    return [f"{suite}/{p.stem}" for p in sorted((_libero_package_dir() / "bddl_files" / suite).glob("*.bddl"))]


def room_type(task: str) -> str:
    """LIBERO problem class from the task's BDDL, e.g. LIBERO_Kitchen_Tabletop_Manipulation."""
    text = bddl_path(task).read_text()
    return text.split("(problem", 1)[1].split(")", 1)[0].strip()


def bddl_path(task: str) -> Path:
    suite, stem = split_task(task)
    path = _libero_package_dir() / "bddl_files" / suite / f"{stem}.bddl"
    if not path.is_file():
        raise KeyError(f"Unknown task {task!r}")
    return path


def demo_path(task: str) -> Path:
    suite, stem = split_task(task)
    return DATASET_DIR / suite / f"{stem}_demo.hdf5"


def resolve_model_xml(xml: str) -> str:
    """Point every mesh/texture path in a recorded scene model (demo `model_file`) at the pinned copies.

    Recorded paths look like .../robosuite/models/assets/<x> (robot and gripper models, taken from
    the installed robosuite) or .../chiliocosm/assets/<x> (LIBERO scene assets, from ASSETS_DIR).
    """
    import xml.etree.ElementTree as ET

    import robosuite

    robosuite_assets = Path(robosuite.__file__).parent / "models" / "assets"
    root = ET.fromstring(xml)
    for node in root.iter():
        old = node.get("file")
        if old is None:
            continue
        if "/robosuite/models/assets/" in old:
            new = robosuite_assets / old.split("/robosuite/models/assets/", 1)[1]
        elif "/assets/" in old:
            new = ASSETS_DIR / old.split("/assets/", 1)[1]
        else:
            raise ValueError(f"Unrecognized asset path in recorded model: {old}")
        if not new.is_file():
            raise FileNotFoundError(new)
        node.set("file", str(new))
    return ET.tostring(root, encoding="unicode")


def restore_recorded_scene(env, model_xml: str, state) -> None:
    """Rebuild the exact recorded scene (including fixture placement) and set its state.

    env.reset() samples fixture positions (stove, cabinet, rack) at random; they live in the
    model, not in the state vector, so a recorded state alone cannot reproduce a scene.
    """
    env.reset()
    env.reset_from_xml_string(resolve_model_xml(model_xml))
    env.sim.reset()
    env.set_init_state(state)


def make_task_env(task: str, robot: str = "panda", camera_size: int | None = None):
    """Open one LIBERO task (`stem` for LIBERO-Goal, `suite/stem` otherwise) with robot `panda`,
    `ur5e` or `gr1_fixed`.

    Cameras are off unless camera_size is given.
    """
    bootstrap()
    from libero.libero.envs.env_wrapper import ControlEnv
    from . import robots

    if robot not in robots.ROBOT_NAMES:
        raise KeyError(f"Unknown robot {robot!r}; expected one of {sorted(robots.ROBOT_NAMES)}")
    robots.register()
    render = camera_size is not None
    scene = scene_of(task)
    robots.set_active_scene(scene)
    env = ControlEnv(
        bddl_file_name=str(bddl_path(task)),
        robots=[robots.ROBOT_NAMES[robot]],
        has_renderer=False,
        has_offscreen_renderer=render,
        use_camera_obs=render,
        camera_heights=camera_size or 128,
        camera_widths=camera_size or 128,
        control_freq=CONTROL_FREQ,
        ignore_done=True,
    )
    _bind_scene(env.env, scene)
    apply_controller_gains(env, robot)
    return env


def scene_of(task: str) -> str:
    """Scene layout of a task: KITCHEN_SCENE<n> / LIVING_ROOM_SCENE<n> / STUDY_SCENE<n> for LIBERO-90/10
    tasks, otherwise the suite (all LIBERO-Goal tasks share one layout). Robots are placed per scene."""
    import re

    suite, stem = split_task(task)
    found = re.match(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", stem)
    return found.group(1) if found else suite


def _bind_scene(inner, scene: str) -> None:
    """Make every model rebuild and robot reset of this env use its own scene's robot placement, even
    when the same process has envs of other scenes (placement is read during those two calls)."""
    from . import robots

    for name in ("_load_model", "_reset_internal"):
        original = getattr(inner, name)

        def bound(*args, _original=original, **kwargs):
            robots.set_active_scene(scene)
            return _original(*args, **kwargs)

        setattr(inner, name, bound)


def controller_gains(robot: str) -> dict | None:
    """Per-robot OSC gains (spec §6, §9.1), or None for robosuite's default (kp 150, damping ratio 1).

    From the robot's settings file (`controller` entry). XR2S_CONTROLLER_KP="<position>,<rotation>"
    overrides it; only scripts/tune_controllers.py sets it, to try candidates.
    """
    from . import robots

    override = os.environ.get("XR2S_CONTROLLER_KP")
    if override:
        pos, ori = (float(v) for v in override.split(","))
        return {"kp": [pos] * 3 + [ori] * 3, "damping_ratio": 1.0}
    cal = robots.calibration(robot)
    return cal.get("controller") if cal else None


def apply_controller_gains(env, robot: str) -> None:
    """Set the gains for the life of the env. A hard reset rebuilds the robot from the env's
    robot_configs, so they are set there, and in the current robot's controller."""
    gains = controller_gains(robot)
    if gains is None:
        return
    import copy

    config = copy.deepcopy(env.env.robot_configs[0]["controller_config"])
    config["kp"] = list(gains["kp"])
    config["damping_ratio"] = gains.get("damping_ratio", 1.0)
    env.env.robot_configs[0]["controller_config"] = config
    arm = env.robots[0]
    arm.controller_config = copy.deepcopy(config)
    arm._load_controller()
